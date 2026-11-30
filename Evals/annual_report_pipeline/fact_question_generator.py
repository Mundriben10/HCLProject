"""Generate evaluation questions from extracted financial facts.

Each financial fact already carries citation metadata (company, source_file,
page, evidence_id).  Facts are batched and sent to Gemini, which returns
questions that reference facts by their ``fact_id``.  Because one question can
reference several facts, each output question carries *multiple* citations –
one per referenced fact.

Usage from CLI (see cli.py ``generate-from-facts`` subcommand) or directly::

    from annual_report_pipeline.fact_question_generator import (
        generate_questions_from_facts,
    )
    questions = generate_questions_from_facts(
        facts_path=Path("data/financial_facts.jsonl"),
        output_path=Path("data/fact_questions.jsonl"),
        batch_size=15,
        model="gemini-2.5-flash",
    )
"""

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from .io_utils import read_jsonl, write_jsonl


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------

def filter_high_value_facts(
    facts: list[dict[str, Any]],
    max_per_company: int = 80,
) -> list[dict[str, Any]]:
    """Keep the most useful facts per company for question generation.

    Priority metrics are the ones most useful for comparison questions.
    Facts with a fiscal period are preferred over those without.
    """
    PRIORITY_METRICS = [
        "revenue", "profit", "income", "margin", "eps",
        "expenses", "assets", "equity", "dividend",
        "tax", "debt", "loss", "expenditure", "liabilities",
        "cash flow", "capex", "capital expenditure", "net worth", "sales",
    ]
    priority_set = set(PRIORITY_METRICS)

    company_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in facts:
        company_buckets[f["company"]].append(f)

    selected: list[dict[str, Any]] = []
    for company, bucket in company_buckets.items():
        # Sort: priority metrics first, then those with period, then by page
        def sort_key(f: dict[str, Any]) -> tuple:
            is_priority = f["metric"] in priority_set
            has_period = f.get("period") is not None
            return (not is_priority, not has_period, f["page"])

        bucket.sort(key=sort_key)
        selected.extend(bucket[:max_per_company])

    return selected


def batch_facts(
    facts: list[dict[str, Any]],
    batch_size: int = 15,
) -> Iterable[list[dict[str, Any]]]:
    """Yield batches of facts, round-robin across companies.

    Each batch fills up to ``batch_size`` facts, pulling equally from each
    company so that cross-company comparison questions are possible.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    company_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fact in facts:
        company_buckets[fact["company"]].append(fact)

    # Round-robin drain — fill each batch to batch_size
    companies = list(company_buckets.keys())
    while any(company_buckets[c] for c in companies):
        batch: list[dict[str, Any]] = []
        # Keep cycling through companies until batch is full
        added_this_round = True
        while len(batch) < batch_size and added_this_round:
            added_this_round = False
            for company in list(companies):
                bucket = company_buckets[company]
                if not bucket:
                    continue
                batch.append(bucket.pop(0))
                added_this_round = True
                if len(batch) >= batch_size:
                    break
        # Remove empty companies
        companies = [c for c in companies if company_buckets[c]]
        if batch:
            yield batch


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are an expert financial analyst who creates evaluation questions from
structured financial facts extracted from Indian IT company annual reports.

RULES:
1. Use ONLY the facts provided – never invent numbers or information.
2. Every question must be answerable from the given facts alone.
3. Reference facts by their fact_id.  One question can reference multiple
   fact_ids (= multiple citations from different pages / companies).
4. Generate a mix of question types:
   - numeric: asks for a specific number (revenue, margin, headcount, etc.)
   - comparison: compares a metric across two or more companies
   - trend: asks about change over periods for the same company
   - narrative: asks about context around a fact (uses the 'context' field)
5. For each question, provide:
   - question: the natural-language question
   - expected_answer: the correct answer, using exact values from the facts
   - question_type: one of numeric, comparison, trend, narrative
   - answerable: true (all these should be answerable)
   - fact_ids: array of fact_id strings that ground the answer
6. Keep units explicit (₹ crore, %, count, etc.) in answers.
7. Include the fiscal period in answers when available.
8. For comparison questions, cite facts from ALL companies being compared.
9. NEVER mention internal fact_id strings inside the 'question' or
   'expected_answer' text; write natural human-readable questions and answers.

Return ONLY a JSON object: {"questions": [...]}
"""


def build_fact_prompt(facts_batch: list[dict[str, Any]]) -> str:
    """Build the user prompt containing the fact batch."""
    # Prepare a compact representation for Gemini
    compact_facts = []
    for f in facts_batch:
        compact_facts.append({
            "fact_id": f["fact_id"],
            "company": f["company"],
            "source_file": f["source_file"],
            "page": f["page"],
            "metric": f["metric"],
            "period": f.get("period"),
            "value_text": f["value_text"],
            "numeric_value": f["numeric_value"],
            "unit": f.get("unit"),
            "context": f["context"],
        })

    companies = sorted({f["company"] for f in facts_batch})
    metrics = sorted({f["metric"] for f in facts_batch})

    return (
        f"Companies in this batch: {', '.join(companies)}\n"
        f"Metrics in this batch: {', '.join(metrics)}\n\n"
        f"FACTS:\n{json.dumps(compact_facts, ensure_ascii=False, indent=2)}\n\n"
        "Generate 3-6 diverse questions from these facts.  Every answer must "
        "cite fact_ids.  For comparison questions, cite facts from each company."
    )


# ---------------------------------------------------------------------------
# Gemini client (reused from question_generator, but with system prompt)
# ---------------------------------------------------------------------------

def _load_env_key(key_name: str) -> str | None:
    """Read key_name from os.environ, falling back to a local .env file."""
    value = os.environ.get(key_name)
    if value:
        return value
    env_path = Path(".env")
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            k, v = stripped.split("=", 1)
            if k.strip() == key_name:
                return v.strip().strip('"').strip("'")
    return None


class GeminiFactClient:
    """Minimal Gemini API client that sends system + user prompts."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-2.5-flash",
        timeout_seconds: int = 120,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key or _load_env_key("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("Set the GEMINI_API_KEY environment variable or add it to .env")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        model = urllib.parse.quote(self.model, safe="")
        query = urllib.parse.urlencode({"key": self.api_key})
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?{query}"
        )
        gen_config: dict[str, Any] = {"responseMimeType": "application/json"}
        if "2.5" in self.model:
            gen_config["thinkingConfig"] = {"thinkingBudget": 0}
        body = json.dumps({
            "system_instruction": {
                "parts": [{"text": system_prompt}],
            },
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_config,
        }).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                with urllib.request.urlopen(
                    request, timeout=self.timeout_seconds
                ) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as error:
                details = error.read().decode("utf-8", errors="replace")[:2000]
                last_error = RuntimeError(
                    f"Gemini API HTTP {error.code}: {details}"
                )
                if error.code in (429, 500, 503):
                    wait = 2 ** attempt
                    print(f"  Retry {attempt}/{self.max_retries} in {wait}s ...")
                    time.sleep(wait)
                    continue
                raise last_error from error
            except urllib.error.URLError as error:
                last_error = RuntimeError(
                    f"Gemini API request failed: {error.reason}"
                )
                if attempt < self.max_retries:
                    time.sleep(2 ** attempt)
                    continue
                raise last_error from error
        else:
            raise last_error  # type: ignore[misc]

        candidates = payload.get("candidates", [])
        if not candidates:
            raise RuntimeError("Gemini API returned no candidates")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(
            part["text"] for part in parts if isinstance(part.get("text"), str)
        )
        if not text:
            raise RuntimeError("Gemini API returned an empty response")
        return text


# ---------------------------------------------------------------------------
# Response parsing & normalization
# ---------------------------------------------------------------------------

def _parse_response(text: str) -> list[dict[str, Any]]:
    """Parse Gemini JSON response into a list of question dicts."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Gemini response is not valid JSON: {cleaned[:200]}") from exc

    if isinstance(data, dict) and isinstance(data.get("questions"), list):
        return data["questions"]
    if isinstance(data, list):
        return data
    raise ValueError("Gemini response must contain a 'questions' array")


def normalize_fact_questions(
    response_text: str,
    facts_batch: list[dict[str, Any]],
    batch_index: int,
) -> list[dict[str, Any]]:
    """Validate and enrich questions with full citation metadata from facts.

    Each output question gets a ``citations`` list where every entry has:
    ``{fact_id, company, source_file, page, metric, period, value_text}``.
    """
    raw_questions = _parse_response(response_text)
    fact_lookup = {f["fact_id"]: f for f in facts_batch}
    normalized: list[dict[str, Any]] = []

    for qi, item in enumerate(raw_questions, start=1):
        if not isinstance(item, dict):
            print(f"  Warning: batch {batch_index} question {qi} is not a dict, skipping")
            continue

        question_text = item.get("question", "")
        answer = item.get("expected_answer", "")
        qtype = item.get("question_type", "numeric")
        fact_ids = item.get("fact_ids", [])

        if not question_text or not answer:
            print(f"  Warning: batch {batch_index} question {qi} missing text/answer, skipping")
            continue

        # Resolve fact_ids to full citations
        citations: list[dict[str, Any]] = []
        unknown_ids: list[str] = []
        for fid in fact_ids:
            fact = fact_lookup.get(fid)
            if fact is None:
                unknown_ids.append(fid)
                continue
            citations.append({
                "fact_id": fid,
                "company": fact["company"],
                "source_file": fact["source_file"],
                "page": fact["page"],
                "evidence_id": fact.get("evidence_id", ""),
                "metric": fact["metric"],
                "period": fact.get("period"),
                "value_text": fact["value_text"],
            })

        if unknown_ids:
            print(
                f"  Warning: batch {batch_index} question {qi} references "
                f"unknown fact_ids: {unknown_ids}"
            )

        if not citations:
            print(
                f"  Warning: batch {batch_index} question {qi} has no valid citations, skipping"
            )
            continue

        normalized.append({
            "id": f"FQ-B{batch_index}-Q{qi}",
            "question": question_text.strip(),
            "expected_answer": answer.strip(),
            "question_type": qtype,
            "answerable": True,
            "citations": citations,
            "batch_index": batch_index,
            "company": (
                citations[0]["company"]
                if len({c["company"] for c in citations}) == 1
                else "ALL"
            ),
        })

    return normalized


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------

def generate_questions_from_facts(
    facts_path: Path,
    output_path: Path,
    batch_size: int = 15,
    model: str = "gemini-2.5-flash",
    api_key: str | None = None,
) -> list[dict[str, Any]]:
    """End-to-end: read facts, batch, call Gemini, write questions JSONL.

    Returns the full list of generated questions.
    """
    # 1. Load facts
    all_facts = read_jsonl(facts_path)
    print(f"Loaded {len(all_facts)} facts from {facts_path}")

    # Deduplicate facts by (company, metric, period, numeric_value)
    seen: set[tuple] = set()
    unique_facts: list[dict[str, Any]] = []
    for f in all_facts:
        key = (f["company"], f["metric"], f.get("period"), f["numeric_value"])
        if key not in seen:
            seen.add(key)
            unique_facts.append(f)
    print(f"After dedup: {len(unique_facts)} unique facts")

    # Filter to high-value facts (top N per company)
    filtered = filter_high_value_facts(unique_facts, max_per_company=80)
    print(f"After filtering: {len(filtered)} high-value facts")

    # Print per-company breakdown
    from collections import Counter
    for company, count in Counter(f["company"] for f in filtered).items():
        metrics = Counter(f["metric"] for f in filtered if f["company"] == company)
        top3 = ", ".join(f"{m}({c})" for m, c in metrics.most_common(3))
        print(f"  {company}: {count} facts — top metrics: {top3}")

    # 2. Batch
    batches = list(batch_facts(filtered, batch_size))
    print(f"Created {len(batches)} batches (batch_size={batch_size})")

    # 3. Call Gemini per batch (concurrently with ThreadPoolExecutor)
    from concurrent.futures import ThreadPoolExecutor, as_completed

    client = GeminiFactClient(api_key=api_key, model=model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    all_questions: list[dict[str, Any]] = []
    batch_results: dict[int, list[dict[str, Any]]] = {}

    def _run_batch(bi: int, batch: list[dict[str, Any]]) -> tuple[int, list[dict[str, Any]]]:
        companies_in_batch = sorted({f["company"] for f in batch})
        metrics_in_batch = sorted({f["metric"] for f in batch})
        print(
            f"Starting Batch {bi}/{len(batches)}: "
            f"{len(batch)} facts, companies={companies_in_batch}, "
            f"metrics={metrics_in_batch}",
            flush=True,
        )
        prompt = build_fact_prompt(batch)
        response_text = client.generate(_SYSTEM_PROMPT, prompt)
        questions = normalize_fact_questions(response_text, batch, bi)
        print(f"  Batch {bi}/{len(batches)} -> {len(questions)} questions generated", flush=True)
        return bi, questions

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(_run_batch, bi, batch): bi
            for bi, batch in enumerate(batches, start=1)
        }
        for future in as_completed(futures):
            bi = futures[future]
            try:
                _, questions = future.result()
                batch_results[bi] = questions
            except Exception as exc:
                print(f"  ERROR in batch {bi}: {exc}", flush=True)

    with output_path.open("w", encoding="utf-8", newline="\n") as out:
        for bi in sorted(batch_results):
            for q in batch_results[bi]:
                out.write(json.dumps(q, ensure_ascii=False) + "\n")
                all_questions.append(q)

    print(f"\nTotal: {len(all_questions)} questions written to {output_path}")

    # Print summary
    by_type: dict[str, int] = defaultdict(int)
    by_company: dict[str, int] = defaultdict(int)
    for q in all_questions:
        by_type[q["question_type"]] += 1
        by_company[q["company"]] += 1
    print("\nBy type:", dict(by_type))
    print("By company:", dict(by_company))

    return all_questions
