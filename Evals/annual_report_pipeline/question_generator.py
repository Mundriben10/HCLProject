import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from typing import Any, Iterable


def batch_chunks(
    chunks: Iterable[dict[str, Any]], batch_size: int
) -> Iterable[list[dict[str, Any]]]:
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero")

    company_queues: dict[str, deque[dict[str, Any]]] = {}
    for chunk in chunks:
        company_queues.setdefault(chunk["company"], deque()).append(chunk)

    while company_queues:
        batch: list[dict[str, Any]] = []
        for company in list(company_queues):
            batch.append(company_queues[company].popleft())
            if not company_queues[company]:
                del company_queues[company]
            if len(batch) == batch_size:
                break
        yield batch


def build_prompt(chunks: list[dict[str, Any]]) -> str:
    evidence = [
        {
            "evidence_id": chunk["evidence_id"],
            "company": chunk["company"],
            "source_file": chunk["source_file"],
            "page": chunk["page"],
            "text": chunk["text"],
        }
        for chunk in chunks
    ]
    companies = {chunk["company"] for chunk in chunks}
    cross_company_instruction = (
        "Include at least one cross_company comparison that cites evidence from "
        "at least two companies."
        if len(companies) > 1
        else "Do not create a cross-company question for this batch."
    )
    return (
        "Create answerable questions using only the supplied annual-report evidence. "
        "Generate a mix of single_hop and multi_hop questions; a multi_hop question "
        "must require at least two distinct evidence chunks. "
        f"{cross_company_instruction} "
        "For every answer, split it into atomic claims. Each claim must cite one or "
        "more evidence_id values from this batch. Do not invent facts or numbers. "
        "Return only a JSON object with a 'questions' array. Every item must have "
        "'question', 'expected_answer', 'question_type' (single_hop, multi_hop, or "
        "cross_company), and 'claims' (array of {'text': string, 'citations': "
        "array of evidence_id strings}).\n\n"
        f"EVIDENCE:\n{json.dumps(evidence, ensure_ascii=False)}"
    )


def _parse_response_text(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I)
    try:
        response = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise ValueError("Gemini response was not valid JSON") from error
    if not isinstance(response, dict) or not isinstance(response.get("questions"), list):
        raise ValueError("Gemini response must contain a 'questions' array")
    return response


def normalize_questions(
    response_text: str, batch: list[dict[str, Any]], batch_index: int
) -> list[dict[str, Any]]:
    response = _parse_response_text(response_text)
    allowed_chunks = {chunk["evidence_id"]: chunk for chunk in batch}
    normalized: list[dict[str, Any]] = []

    for question_index, item in enumerate(response["questions"], start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Question {question_index} must be a JSON object")
        question_text = item.get("question")
        answer = item.get("expected_answer")
        question_type = item.get("question_type")
        claims = item.get("claims")
        if not isinstance(question_text, str) or not question_text.strip():
            raise ValueError(f"Question {question_index} has no question text")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Question {question_index} has no expected answer")
        if question_type not in {"single_hop", "multi_hop", "cross_company"}:
            raise ValueError(f"Question {question_index} has an invalid question_type")
        if not isinstance(claims, list) or not claims:
            raise ValueError(f"Question {question_index} must contain claims")

        normalized_claims: list[dict[str, Any]] = []
        cited_ids: set[str] = set()
        cited_companies: set[str] = set()
        for claim_index, claim in enumerate(claims, start=1):
            if not isinstance(claim, dict):
                raise ValueError(f"Question {question_index}, claim {claim_index} is invalid")
            claim_text = claim.get("text")
            citation_ids = claim.get("citations")
            if not isinstance(claim_text, str) or not claim_text.strip():
                raise ValueError(
                    f"Question {question_index}, claim {claim_index} has no text"
                )
            if not isinstance(citation_ids, list) or not citation_ids:
                raise ValueError(
                    f"Question {question_index}, claim {claim_index} has no citations"
                )

            citations = []
            for evidence_id in citation_ids:
                chunk = allowed_chunks.get(evidence_id)
                if chunk is None:
                    raise ValueError(
                        f"Question {question_index} cites evidence outside its batch: "
                        f"{evidence_id}"
                    )
                cited_ids.add(evidence_id)
                cited_companies.add(chunk["company"])
                citations.append({"evidence_id": evidence_id, "page": chunk["page"]})
            normalized_claims.append(
                {"text": claim_text.strip(), "citations": citations}
            )

        if question_type == "multi_hop" and len(cited_ids) < 2:
            raise ValueError(
                f"Question {question_index} is multi_hop but cites fewer than "
                "two evidence chunks"
            )
        if question_type == "cross_company" and len(cited_companies) < 2:
            raise ValueError(
                f"Question {question_index} is cross_company but cites fewer than "
                "two companies"
            )
        normalized.append(
            {
                "question": question_text.strip(),
                "expected_answer": answer.strip(),
                "question_type": question_type,
                "claims": normalized_claims,
                "batch_index": batch_index,
            }
        )
    if len(batch) > 1 and not any(
        item["question_type"] == "multi_hop" for item in normalized
    ):
        raise ValueError("Gemini did not generate a multi_hop question for this batch")
    if len({chunk["company"] for chunk in batch}) > 1 and not any(
        item["question_type"] == "cross_company" for item in normalized
    ):
        raise ValueError(
            "Gemini did not generate a cross_company question for this batch"
        )
    return normalized


class GeminiClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-2.5-flash",
        timeout_seconds: int = 120,
    ) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("Set the GEMINI_API_KEY environment variable")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str) -> str:
        model = urllib.parse.quote(self.model, safe="")
        query = urllib.parse.urlencode({"key": self.api_key})
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?{query}"
        )
        body = json.dumps(
            {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json"},
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self.timeout_seconds
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            details = error.read().decode("utf-8", errors="replace")[:2000]
            raise RuntimeError(
                f"Gemini API returned HTTP {error.code}: {details}"
            ) from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"Gemini API request failed: {error.reason}") from error

        candidates = payload.get("candidates", [])
        if not candidates:
            raise RuntimeError("Gemini API returned no candidates")
        parts = candidates[0].get("content", {}).get("parts", [])
        response_text = "".join(
            part["text"] for part in parts if isinstance(part.get("text"), str)
        )
        if not response_text:
            raise RuntimeError("Gemini API returned an empty response")
        return response_text
