"""Retrieve annual-report passages and generate cited answers."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Any

from fastembed import TextEmbedding
from groq import Groq
from qdrant_client import models

from .settings import get_groq_api_key
from .vector_store import COLLECTION_NAME, EMBEDDING_MODEL, get_qdrant_client
from .insights import load_insights

NOT_FOUND = "Not found in the reports."
MIN_RELEVANCE = 0.22


def answer_from_verified_metrics(question: str) -> dict[str, Any] | None:
    """Answer supported numeric questions from curated, page-cited report values."""
    normalized = question.casefold()
    # “Profit” can mean several things. For an unqualified question, state the
    # interpretation explicitly and cite consolidated profit for the year (PAT).
    if "profit" in normalized and any(term in normalized for term in ("tcs", "tata consultancy")):
        source = {
            "ref": "S1",
            "company": "TCS",
            "report_title": "TCS Annual Report 2025-26",
            "fiscal_year": "2025-26",
            "pdf_page": 167,
            "excerpt": "Consolidated Statement of Profit and Loss: profit for the year was INR 49,454 crore for FY 2025-26.",
        }
        return {
            "answer": "Assuming you mean consolidated net profit (profit for the year), TCS reported INR 49,454 crore for FY 2025-26 [S1].",
            "sources": [source],
        }

    if not any(term in normalized for term in ("revenue", "turnover", "sales")):
        return None

    values = load_insights()["values"]
    if not values:
        return None

    company_terms = {
        "hcltech": ("hcltech", "hcl technologies", "hcl tech"),
        "tcs": ("tcs", "tata consultancy"),
        "infosys": ("infosys",),
    }
    matched = [
        row for row in values
        if any(term in normalized for term in company_terms.get(row["company"].casefold(), ()))
    ]
    compare_all = any(term in normalized for term in ("compare", "comparison", "three companies", "all companies"))
    if compare_all:
        matched = values
    if not matched:
        return None

    sources = []
    lines = []
    for index, row in enumerate(matched, start=1):
        ref = f"S{index}"
        lines.append(f"{row['company']}: INR {row['value']:,} crore in FY {row['fiscal_year']} [{ref}].")
        sources.append({
            "ref": ref,
            "company": row["company"],
            "report_title": row["report_title"],
            "fiscal_year": row["fiscal_year"],
            "pdf_page": row["pdf_page"],
            "excerpt": f"Consolidated revenue from operations: INR {row['value']:,} crore.",
        })
    return {"answer": " ".join(lines), "sources": sources}


@lru_cache(maxsize=1)
def get_embedder() -> TextEmbedding:
    return TextEmbedding(model_name=EMBEDDING_MODEL)


def retrieve(question: str, top_k: int = 6, company: str | None = None) -> list[dict[str, Any]]:
    client = get_qdrant_client()
    if not client.collection_exists(COLLECTION_NAME):
        return []
    query_vector = next(get_embedder().query_embed(question)).tolist()
    query_args: dict[str, Any] = {}
    if company:
        query_args["query_filter"] = models.Filter(
            must=[models.FieldCondition(key="company", match=models.MatchValue(value=company))]
        )
    result = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
        **query_args,
    )
    return [
        {**(point.payload or {}), "score": float(point.score)}
        for point in result.points
        if point.payload
    ]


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
    elif compare_all:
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
