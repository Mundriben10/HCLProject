"""Golden-set RAG evaluation using the Week 4/day 17 LLM-as-judge approach."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from groq import Groq

from .rag import NOT_FOUND, answer_with_sources, retrieve, retrieve_comparison
from .settings import ROOT, get_groq_api_key

GOLDEN_SET_PATH = ROOT / "data" / "golden_set.json"
METRIC_KEYS = (
    "context_precision",
    "context_recall",
    "faithfulness",
    "answer_relevancy",
    "correctness",
    "citation_accuracy",
    "refusal_accuracy",
)


def load_golden_set() -> list[dict[str, Any]]:
    return json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))


def evaluation_overview() -> dict[str, Any]:
    cases = load_golden_set()
    tag_counts: dict[str, int] = {}
    for case in cases:
        for tag in case["tags"]:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
    return {
        "case_count": len(cases),
        "categories": tag_counts,
        "metrics": [
            {"id": "context_precision", "name": "Context precision", "description": "Share of retrieved chunks judged relevant."},
            {"id": "context_recall", "name": "Context recall", "description": "Whether retrieved evidence contains the golden answer."},
            {"id": "faithfulness", "name": "Faithfulness", "description": "Whether answer claims are supported by retrieved evidence."},
            {"id": "answer_relevancy", "name": "Answer relevancy", "description": "Whether the answer addresses the question."},
            {"id": "correctness", "name": "Answer correctness", "description": "Whether the answer agrees with the golden answer."},
            {"id": "citation_accuracy", "name": "Citation accuracy", "description": "Whether cited source markers map to acceptable company and PDF pages."},
            {"id": "refusal_accuracy", "name": "Refusal accuracy", "description": "Whether unsupported questions are refused and supported ones are answered."},
        ],
    }


def _clamp_score(value: Any) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _judge(case: dict[str, Any], docs: list[dict[str, Any]], answer: str) -> dict[str, Any]:
    api_key = get_groq_api_key()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to the project .env file.")
    context = [
        {"company": doc.get("company"), "pdf_page": doc.get("page"), "text": doc.get("text", "")}
        for doc in docs
    ]
    prompt = f"""You are a strict evaluator of a report-grounded RAG system. Judge only from the supplied annual-report evidence and the golden answer.

Question: {case['question']}
Answerable according to the report set: {case['answerable']}
Golden answer: {case['ground_truth']}
Retrieved passages as a JSON array (same order as the relevance flags):
{json.dumps(context, ensure_ascii=False)}
Generated answer: {answer}

Return one JSON object with exactly these keys:
{{
  "chunk_relevance": [true],
  "context_recall": 0.0,
  "faithfulness": 0.0,
  "answer_relevancy": 0.0,
  "correctness": 0.0,
  "reason": "brief explanation"
}}
Scoring for numeric fields: 1.0 means fully successful; 0.7 mostly successful with minor gaps; 0.5 partially successful; 0.0 failed. chunk_relevance must contain one boolean per retrieved passage, true only when useful to answer the question. For an unanswerable question, context_recall is 1.0 when the passages do not establish the requested fact and 0.0 if they do. Treat a clear, appropriately cited refusal as faithful and correct for an unanswerable question. Do not reward uncited external knowledge."""
    response = Groq(api_key=api_key).chat.completions.create(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response.choices[0].message.content or "{}"
    return json.loads(raw)


def _citation_accuracy(case: dict[str, Any], answer: str, sources: list[dict[str, Any]]) -> float:
    markers = set(re.findall(r"\[(S\d+)\]", answer))
    source_by_ref = {source.get("ref"): source for source in sources}
    if not case["answerable"]:
        return float(answer.strip().casefold() == NOT_FOUND.casefold() and not markers and not sources)
    if not markers or not sources or not markers.issubset(source_by_ref):
        return 0.0
    allowed = {
        (source["company"].casefold(), int(source["page"]))
        for source in case.get("expected_sources", [])
    }
    cited = [source_by_ref[ref] for ref in markers]
    return float(bool(allowed) and all((source.get("company", "").casefold(), int(source["pdf_page"])) in allowed for source in cited))


def _refusal_accuracy(case: dict[str, Any], answer: str, sources: list[dict[str, Any]]) -> float:
    refused = answer.strip().casefold() == NOT_FOUND.casefold()
    if case["answerable"]:
        return float(not refused)
    return float(refused and not sources)


def run_evaluation() -> dict[str, Any]:
    cases = load_golden_set()
    results: list[dict[str, Any]] = []
    metric_values: dict[str, list[float]] = {key: [] for key in METRIC_KEYS}
    run_started = perf_counter()

    for case in cases:
        case_started = perf_counter()
        compare_all = any(tag in case["tags"] for tag in ("cross_company_comparison", "multi_source", "multi_metric"))
        docs = retrieve_comparison(case["question"], top_k=9) if compare_all else retrieve(case["question"], top_k=6)
        rag_result = answer_with_sources(case["question"], top_k=9 if compare_all else 6, retrieved_docs=docs)
        answer = str(rag_result.get("answer", ""))
        sources = rag_result.get("sources", [])
        judged = _judge(case, docs, answer)

        flags = judged.get("chunk_relevance", [])
        precision = sum(bool(flag) for flag in flags[:len(docs)]) / len(docs) if docs else 0.0
        case_scores: dict[str, float | None] = {
            "context_precision": precision,
            "context_recall": _clamp_score(judged.get("context_recall")) if case["answerable"] else None,
            "faithfulness": _clamp_score(judged.get("faithfulness")),
            "answer_relevancy": _clamp_score(judged.get("answer_relevancy")),
            "correctness": _clamp_score(judged.get("correctness")),
            "citation_accuracy": _citation_accuracy(case, answer, sources),
            "refusal_accuracy": _refusal_accuracy(case, answer, sources),
        }
        for key, value in case_scores.items():
            if value is not None:
                metric_values[key].append(value)

        diagnosis = [
            label for key, label in (
                ("context_precision", "Retrieval returned irrelevant passages."),
                ("context_recall", "Retrieval may have missed needed evidence."),
                ("faithfulness", "Answer claims are not sufficiently grounded."),
                ("answer_relevancy", "Answer does not address the question closely enough."),
                ("correctness", "Answer differs from the golden answer."),
                ("citation_accuracy", "Citations are missing or point to an unexpected report page."),
                ("refusal_accuracy", "Answer/refusal behavior does not match report support."),
            ) if case_scores[key] is not None and case_scores[key] < 0.7
        ]
        results.append({
            "id": case["id"],
            "question": case["question"],
            "tags": case["tags"],
            "answerable": case["answerable"],
            "answer": answer,
            "sources": sources,
            "retrieved_count": len(docs),
            "scores": case_scores,
            "diagnosis": diagnosis,
            "judge_reason": judged.get("reason", ""),
            "duration_seconds": round(perf_counter() - case_started, 2),
        })

    averages = {key: round(mean(values), 3) if values else None for key, values in metric_values.items()}
    return {
        "case_count": len(results),
        "scores": averages,
        "passed_cases": sum(not result["diagnosis"] for result in results),
        "duration_seconds": round(perf_counter() - run_started, 2),
        "results": results,
    }
