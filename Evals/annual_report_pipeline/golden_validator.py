import hashlib
import re
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

import pdfplumber

from .evidence_extractor import render_page_content, sha256_file
from .io_utils import write_jsonl

NUMBER_PATTERN = re.compile(
    r"(?<![\w])(?:₹|Rs\.?|INR|USD|\$)?\s*"
    r"\(?-?\d[\d,]*(?:\.\d+)?\)?\s*"
    r"(?:%|percent|crore|lakh|million|billion|mn|bn)?",
    re.IGNORECASE,
)


def numeric_values(text: str) -> set[Decimal]:
    values: set[Decimal] = set()
    for match in NUMBER_PATTERN.finditer(text):
        raw_value = match.group().strip()
        if not raw_value or not re.search(r"\d", raw_value):
            continue
        numeric = re.sub(
            r"(?i)\b(?:rs\.?|inr|usd)\b|[₹$,%]|\b"
            r"(?:percent|crore|lakh|million|billion|mn|bn)\b",
            "",
            raw_value,
        )
        numeric = numeric.replace(",", "").strip()
        negative = numeric.startswith("(") and numeric.endswith(")")
        numeric = numeric.strip("()")
        value = Decimal(numeric)
        values.add(-value if negative else value)
    return values


def normalized_question(question: str) -> str:
    return re.sub(r"\W+", " ", question.casefold()).strip()


class GoldenDatasetValidator:
    def __init__(
        self, chunks: Iterable[dict[str, Any]], source_dir: Path
    ) -> None:
        self.chunks = {chunk["evidence_id"]: chunk for chunk in chunks}
        self.source_dir = source_dir
        self._verified_pages: dict[tuple[str, int], str] = {}
        self._file_hashes: dict[str, str] = {}

    def _verify_original_page(self, chunk: dict[str, Any]) -> str | None:
        source_file = chunk.get("source_file")
        page_number = chunk.get("page")
        if not isinstance(source_file, str) or Path(source_file).name != source_file:
            return "invalid source filename in evidence metadata"
        if not isinstance(page_number, int) or page_number < 1:
            return "invalid page number in evidence metadata"
        key = (source_file, page_number)
        if key in self._verified_pages:
            return self._verified_pages[key]

        pdf_path = self.source_dir / source_file
        if not pdf_path.is_file():
            return f"original PDF is missing: {source_file}"
        current_hash = self._file_hashes.get(source_file)
        if current_hash is None:
            current_hash = sha256_file(pdf_path)
            self._file_hashes[source_file] = current_hash
        if current_hash != chunk.get("source_sha256"):
            return f"original PDF changed since extraction: {source_file}"

        with pdfplumber.open(pdf_path) as pdf:
            if page_number > len(pdf.pages):
                return f"page {page_number} does not exist in {source_file}"
            page_content = render_page_content(pdf.pages[page_number - 1])
        page_hash = hashlib.sha256(page_content.encode("utf-8")).hexdigest()
        if page_hash != chunk.get("page_content_sha256"):
            return f"page {page_number} content differs from extracted evidence"
        self._verified_pages[key] = ""
        return None

    def validate_question(self, question: dict[str, Any]) -> list[str]:
        errors: list[str] = []
        claims = question.get("claims")
        expected_answer = question.get("expected_answer")
        if not isinstance(question.get("question"), str) or not question["question"].strip():
            errors.append("question text is missing")
        if not isinstance(expected_answer, str) or not expected_answer.strip():
            errors.append("expected answer is missing")
        if not isinstance(claims, list) or not claims:
            return errors + ["claim-level citations are missing"]

        answer_cited_text: list[str] = []
        for claim_index, claim in enumerate(claims, start=1):
            if not isinstance(claim, dict) or not isinstance(claim.get("text"), str):
                errors.append(f"claim {claim_index} has invalid text")
                continue
            citation_list = claim.get("citations")
            if not isinstance(citation_list, list) or not citation_list:
                errors.append(f"claim {claim_index} has no citations")
                continue

            cited_text: list[str] = []
            for citation in citation_list:
                if not isinstance(citation, dict):
                    errors.append(f"claim {claim_index} has an invalid citation")
                    continue
                evidence_id = citation.get("evidence_id")
                chunk = self.chunks.get(evidence_id)
                if chunk is None:
                    errors.append(
                        f"claim {claim_index} cites unknown evidence: {evidence_id}"
                    )
                    continue
                if citation.get("page") != chunk.get("page"):
                    errors.append(
                        f"claim {claim_index} page does not match evidence {evidence_id}"
                    )
                    continue
                origin_error = self._verify_original_page(chunk)
                if origin_error:
                    errors.append(f"claim {claim_index}: {origin_error}")
                    continue
                cited_text.append(chunk["text"])
            answer_cited_text.extend(cited_text)
            unsupported = numeric_values(claim["text"]) - numeric_values(
                "\n".join(cited_text)
            )
            if unsupported:
                values = ", ".join(str(value) for value in sorted(unsupported))
                errors.append(
                    f"claim {claim_index} contains unsupported numeric value(s): {values}"
                )

        if isinstance(expected_answer, str):
            unsupported_answer = numeric_values(expected_answer) - numeric_values(
                "\n".join(answer_cited_text)
            )
            if unsupported_answer:
                values = ", ".join(str(value) for value in sorted(unsupported_answer))
                errors.append(
                    f"expected answer contains unsupported numeric value(s): {values}"
                )
        return errors

    def validate_all(
        self, questions: Iterable[dict[str, Any]]
    ) -> list[tuple[dict[str, Any], list[str]]]:
        seen: set[str] = set()
        results: list[tuple[dict[str, Any], list[str]]] = []
        for question in questions:
            errors = self.validate_question(question)
            text = question.get("question")
            if isinstance(text, str):
                normalized = normalized_question(text)
                if normalized in seen:
                    errors.append("duplicate question")
                else:
                    seen.add(normalized)
            results.append((question, errors))
        return results


def approve_and_export(
    results: Iterable[tuple[dict[str, Any], list[str]]],
    output_path: Path,
    input_fn=input,
    output_fn=print,
) -> int:
    approved: list[dict[str, Any]] = []
    for index, (question, errors) in enumerate(results, start=1):
        if errors:
            output_fn(f"Skipping question {index}:")
            for error in errors:
                output_fn(f"  - {error}")
            continue
        output_fn(f"\nQuestion {index}: {question['question']}")
        output_fn(f"Expected answer: {question['expected_answer']}")
        for claim in question["claims"]:
            citations = ", ".join(
                f"{item['evidence_id']} (p. {item['page']})"
                for item in claim["citations"]
            )
            output_fn(f"  Claim: {claim['text']} [{citations}]")
        decision = input_fn("Approve for the golden dataset? [y/N] ").strip().casefold()
        if decision == "y":
            approved.append({**question, "human_approved": True})

    write_jsonl(output_path, approved)
    return len(approved)
