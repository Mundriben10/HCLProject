"""Retrieve annual-report passages and generate cited answers."""

from __future__ import annotations

import os
import re
import csv
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding
from groq import Groq
from qdrant_client import models

from .settings import ROOT, get_groq_api_key
from .vector_store import COLLECTION_NAME, EMBEDDING_MODEL, get_qdrant_client

NOT_FOUND = "Not found in the reports."
MIN_RELEVANCE = 0.22
CHUNK_FILE = ROOT / "data" / "index" / "report_chunks.jsonl"
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "the", "their", "them", "this", "to", "was",
    "what", "when", "where", "which", "who", "with", "would", "company", "companies", "report",
    "reports", "annual", "compare", "comparison", "each", "every", "three", "all", "tell", "me",
    "hcl", "hcltech", "technologies", "tcs", "tata", "consultancy", "infosys",
}


def answer_from_verified_metrics(question: str) -> dict[str, Any] | None:
    """Answer supported numeric questions from curated, page-cited report values."""
    normalized = question.casefold().replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'")
    if any(term in normalized for term in ("growth", "margin", "trend", "change", "increase", "decrease", "year over year", "year-on-year")):
        return None
    requested_years = re.findall(r"\b(20\d{2})\s*[-/]\s*(?:20)?(\d{2})\b", normalized)
    if requested_years and any(start != "2025" or end != "26" for start, end in requested_years):
        return {"answer": NOT_FOUND, "sources": []}
    if re.search(r"\bfy\s*'?2[0-5]\b", normalized) and not re.search(r"\bfy\s*'?25\s*[-/]\s*26\b", normalized):
        return {"answer": NOT_FOUND, "sources": []}

    if any(term in normalized for term in ("revenue", "sales")) or (
        "turnover" in normalized and not any(term in normalized for term in ("employee", "workforce", "attrition", "staff"))
    ):
        metric_file = ROOT / "data" / "metrics.csv"
        metric_name = "consolidated revenue from operations"
    elif any(term in normalized for term in ("profit", "net income", "earnings")):
        if any(term in normalized for term in ("operating profit", "profit before tax", "gross profit", "ebitda", "ebit")):
            return None
        metric_file = ROOT / "data" / "profit_metrics.csv"
        metric_name = "consolidated profit for the year (net profit)"
    elif any(term in normalized for term in ("headcount", "employee count", "number of employees", "total employees", "workforce size")):
        metric_file = ROOT / "data" / "headcount_metrics.csv"
        metric_name = "company-reported employee count"
    else:
        return None

    with metric_file.open(encoding="utf-8-sig", newline="") as stream:
        values = [
            {**row, "value": int(row["value"]), "pdf_page": int(row["pdf_page"])}
            for row in csv.DictReader(stream)
        ]

    company_terms = {
        "hcltech": ("hcltech", "hcl technologies", "hcl tech"),
        "tcs": ("tcs", "tata consultancy"),
        "infosys": ("infosys",),
    }
    matched = [
        row for row in values
        if any(term in normalized for term in company_terms.get(row["company"].casefold(), ()))
    ]
    all_company_phrases = (
        "each company", "each companies", "every company",
        "every companies", "all companies", "all three", "three companies", "each of the companies",
        "for companies", "for the companies", "across companies", "across the companies",
    )
    if any(term in normalized for term in all_company_phrases) or not matched:
        matched = values

    sources = []
    lines = []
    for index, row in enumerate(matched, start=1):
        ref = f"S{index}"
        unit = row["unit"]
        amount = f"INR {row['value']:,} crore" if unit == "INR crore" else f"{row['value']:,} {unit}"
        lines.append(f"{row['company']} reported {metric_name} of {amount} in FY {row['fiscal_year']} [{ref}].")
        sources.append({
            "ref": ref,
            "company": row["company"],
            "report_title": row["report_title"],
            "fiscal_year": row["fiscal_year"],
            "pdf_page": row["pdf_page"],
            "excerpt": f"{metric_name}: {amount} in FY {row['fiscal_year']}.",
        })
    return {"answer": " ".join(lines), "sources": sources}


@lru_cache(maxsize=1)
def get_embedder() -> TextEmbedding:
    return TextEmbedding(model_name=EMBEDDING_MODEL)


def _tokens(text: str) -> list[str]:
    return [token for token in re.findall(r"[a-z][a-z0-9]*", text.casefold()) if token not in STOP_WORDS]


@lru_cache(maxsize=1)
def load_lexical_chunks() -> tuple[list[dict[str, Any]], list[Counter[str]], float]:
    """Load page-aware chunks once for exact-term retrieval alongside embeddings."""
    chunks: list[dict[str, Any]] = []
    frequencies: list[Counter[str]] = []
    if not CHUNK_FILE.is_file():
        return chunks, frequencies, 0.0
    with CHUNK_FILE.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(chunk, dict) or not chunk.get("text"):
                continue
            chunks.append(chunk)
            frequencies.append(Counter(_tokens(chunk["text"])))
    average_length = sum(sum(freq.values()) for freq in frequencies) / max(len(frequencies), 1)
    return chunks, frequencies, average_length


def retrieve_lexical(question: str, top_k: int = 6, company: str | None = None) -> list[dict[str, Any]]:
    """BM25 rank exact report terms; page metadata stays attached to every result."""
    query_terms = set(_tokens(question))
    chunks, frequencies, average_length = load_lexical_chunks()
    if not query_terms or not chunks or average_length == 0:
        return []
    document_count = len(chunks)
    document_frequency = Counter(
        term for freq in frequencies for term in query_terms if freq.get(term, 0)
    )
    scored: list[tuple[float, int]] = []
    for index, (chunk, frequencies_for_doc) in enumerate(zip(chunks, frequencies, strict=True)):
        if company and chunk.get("company", "").casefold() != company.casefold():
            continue
        length = sum(frequencies_for_doc.values())
        score = 0.0
        for term in query_terms:
            term_frequency = frequencies_for_doc.get(term, 0)
            if not term_frequency:
                continue
            inverse_frequency = math.log(1 + (document_count - document_frequency[term] + 0.5) / (document_frequency[term] + 0.5))
            denominator = term_frequency + 1.5 * (1 - 0.75 + 0.75 * length / average_length)
            score += inverse_frequency * term_frequency * 2.5 / denominator
        if score:
            scored.append((score, index))
    scored.sort(reverse=True)
    results = []
    for score, index in scored[:top_k]:
        result = dict(chunks[index])
        result["score"] = score / (score + 2.0)
        result["lexical_score"] = score
        results.append(result)
    return results


def retrieve(question: str, top_k: int = 6, company: str | None = None) -> list[dict[str, Any]]:
    if company is None:
        aliases = {
            "HCLTech": ("hcltech", "hcl tech", "hcl technologies"),
            "TCS": ("tcs", "tata consultancy", "tata consultancy services"),
            "Infosys": ("infosys",),
        }
        explicit = [
            name for name, terms in aliases.items()
            if any(re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", question.casefold()) for term in terms)
        ]
        if len(explicit) == 1:
            company = explicit[0]
    client = get_qdrant_client()
    vector_matches: list[dict[str, Any]] = []
    if client.collection_exists(COLLECTION_NAME):
        query_vector = next(get_embedder().query_embed(question)).tolist()
        query_args: dict[str, Any] = {}
        if company:
            query_args["query_filter"] = models.Filter(
                must=[models.FieldCondition(key="company", match=models.MatchValue(value=company))]
            )
        result = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=max(top_k, top_k * 2),
            with_payload=True,
            **query_args,
        )
        vector_matches = [
            {**(point.payload or {}), "score": float(point.score), "vector_score": float(point.score)}
            for point in result.points if point.payload
        ]
    lexical_matches = retrieve_lexical(question, top_k=max(top_k, top_k * 2), company=company)

    # Reciprocal-rank fusion combines semantic matches with exact report wording.
    fused: dict[str, dict[str, Any]] = {}
    for rank_weight, ranked in ((1.0, vector_matches), (2.0, lexical_matches)):
        for rank, item in enumerate(ranked, start=1):
            key = str(item.get("id") or f"{item.get('company')}:{item.get('page')}:{item.get('text')}")
            current = fused.setdefault(key, dict(item))
            current["fusion_score"] = current.get("fusion_score", 0.0) + rank_weight / (60 + rank)
            current["score"] = max(float(current.get("score", 0.0)), float(item.get("score", 0.0)))
            if "vector_score" in item:
                current["vector_score"] = item["vector_score"]
            if "lexical_score" in item:
                current["lexical_score"] = item["lexical_score"]
    return sorted(
        fused.values(),
        key=lambda item: item["fusion_score"] + 0.5 * float(item.get("lexical_score", 0.0)) / (float(item.get("lexical_score", 0.0)) + 2.0),
        reverse=True,
    )[:top_k]


def retrieve_comparison(question: str, top_k: int = 9) -> list[dict[str, Any]]:
    """Retrieve evidence per company so one report cannot crowd out the others."""
    per_company = max(1, top_k // 3)
    matches: list[dict[str, Any]] = []
    for company in ("HCLTech", "TCS", "Infosys"):
        matches.extend(retrieve(question, per_company, company=company))
    matches.sort(key=lambda item: item["score"], reverse=True)
    return matches


def answer_with_sources(
    question: str,
    top_k: int = 6,
    compare_all: bool = False,
    retrieved_docs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    metric_answer = answer_from_verified_metrics(question)
    if metric_answer is not None:
        return metric_answer

    if retrieved_docs is not None:
        matches = retrieved_docs
    elif compare_all or any(term in question.casefold() for term in ("each company", "each companies", "all three", "every company", "across companies")):
        matches = retrieve_comparison(question, top_k)
    else:
        matches = retrieve(question, top_k)
    if not matches or matches[0]["score"] < MIN_RELEVANCE:
        return {"answer": NOT_FOUND, "sources": []}

    api_key = get_groq_api_key()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to the project .env file.")

    sources = [
        {
            "ref": f"S{index}",
            "company": item["company"],
            "report_title": item["report_title"],
            "fiscal_year": item["fiscal_year"],
            "pdf_page": item["page"],
            "excerpt": item["text"],
        }
        for index, item in enumerate(matches, start=1)
    ]
    context = "\n\n".join(
        f"[S{index}] {item['company']} — {item['report_title']} ({item['fiscal_year']}), PDF page {item['page']}\n"
        f"{item['text']}"
        for index, item in enumerate(matches, start=1)
    )

    response = Groq(api_key=api_key).chat.completions.create(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer using only the provided annual-report passages. Cite each factual claim with the exact source marker, "
                    "for example [S1]. Do not use outside knowledge or infer missing facts. If the passages do not directly support "
                    "an answer, respond exactly: Not found in the reports. Keep the answer concise."
                ),
            },
            {"role": "user", "content": f"Report passages:\n{context}\n\nQuestion: {question}"},
        ],
    )
    answer = (response.choices[0].message.content or "").strip()
    if not answer:
        answer = NOT_FOUND
    elif answer != NOT_FOUND and not re.search(r"\[S\d+\]", answer):
        answer = NOT_FOUND

    used_refs = set(re.findall(r"\[(S\d+)\]", answer))
    if used_refs:
        sources = [source for source in sources if source["ref"] in used_refs]
    else:
        sources = []
    return {"answer": answer, "sources": sources}
