import hashlib
import re
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Iterable

import pdfplumber

from .io_utils import write_jsonl

FINANCIAL_TERMS = (
    "revenue",
    "sales",
    "income",
    "profit",
    "loss",
    "assets",
    "liabilities",
    "equity",
    "cash flow",
    "debt",
    "expenditure",
    "expenses",
    "margin",
    "eps",
    "dividend",
    "tax",
    "capital expenditure",
    "capex",
    "net worth",
)
METRIC_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(term) for term in FINANCIAL_TERMS) + r")\b",
    re.IGNORECASE,
)
NUMBER_PATTERN = re.compile(
    r"(?<![\w])(?:₹|Rs\.?|INR|USD|\$)?\s*"
    r"\(?-?\d[\d,]*(?:\.\d+)?\)?\s*"
    r"(?:%|percent|crore|lakh|million|billion|mn|bn)?",
    re.IGNORECASE,
)
UNIT_PATTERN = re.compile(
    r"(percent|crore|lakh|million|billion|mn|bn|%)\s*$", re.IGNORECASE
)
PERIOD_PATTERN = re.compile(
    r"\b(?:FY\s*)?(?:19|20)\d{2}(?:\s*[-/]\s*(?:\d{2}|\d{4}))?\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EvidenceChunk:
    evidence_id: str
    company: str
    source_file: str
    source_sha256: str
    page: int
    chunk_index: int
    page_content_sha256: str
    text: str


@dataclass(frozen=True)
class FinancialFact:
    fact_id: str
    evidence_id: str
    company: str
    source_file: str
    page: int
    metric: str
    period: str | None
    value_text: str
    numeric_value: str
    unit: str | None
    context: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def render_page_content(page: pdfplumber.page.Page) -> str:
    sections: list[str] = []
    text = page.extract_text() or ""
    if text.strip():
        sections.append(text.strip())

    for table in page.extract_tables() or []:
        rows = [
            " | ".join((cell or "").strip() for cell in row)
            for row in table
            if any(cell and cell.strip() for cell in row)
        ]
        if rows:
            sections.append("[TABLE]\n" + "\n".join(rows))
    return "\n\n".join(sections)


def split_text(text: str, max_chars: int) -> list[str]:
    if max_chars < 1:
        raise ValueError("max_chars must be greater than zero")

    pieces: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        remaining = paragraph.strip()
        while len(remaining) > max_chars:
            split_at = remaining.rfind(" ", 0, max_chars + 1)
            if split_at <= 0:
                split_at = max_chars
            pieces.append(remaining[:split_at].strip())
            remaining = remaining[split_at:].strip()
        if remaining:
            pieces.append(remaining)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n\n{piece}" if current else piece
        if len(candidate) > max_chars and current:
            chunks.append(current)
            current = piece
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def company_from_filename(path: Path) -> str:
    filename = path.stem.casefold()
    if "infosys" in filename:
        return "Infosys"
    if re.search(r"\bhcl\b", filename):
        return "HCL"
    if re.search(r"\btcs\b", filename):
        return "TCS"
    return path.stem.replace("-", " ").replace("_", " ").title()


def _parse_number(raw_value: str) -> tuple[str, str | None]:
    value = raw_value.strip()
    unit_match = UNIT_PATTERN.search(value)
    unit = unit_match.group(1).casefold() if unit_match else None
    numeric = value
    if unit_match:
        numeric = numeric[: unit_match.start()]
    numeric = re.sub(r"(?i)\b(?:rs\.?|inr|usd)\b|[₹$,%]", "", numeric)
    numeric = numeric.replace(",", "").strip()
    negative = numeric.startswith("(") and numeric.endswith(")")
    numeric = numeric.strip("()")
    parsed = Decimal(numeric)
    if negative:
        parsed = -parsed
    return format(parsed.normalize(), "f"), unit


def extract_facts(chunk: EvidenceChunk) -> list[FinancialFact]:
    facts: list[FinancialFact] = []
    for line in chunk.text.splitlines():
        metric_match = METRIC_PATTERN.search(line)
        if not metric_match:
            continue
        period_match = PERIOD_PATTERN.search(line)
        for number_match in NUMBER_PATTERN.finditer(line):
            value_text = number_match.group().strip()
            if not value_text or not re.search(r"\d", value_text):
                continue
            numeric_value, unit = _parse_number(value_text)
            facts.append(
                FinancialFact(
                    fact_id=f"{chunk.evidence_id}:f{len(facts) + 1}",
                    evidence_id=chunk.evidence_id,
                    company=chunk.company,
                    source_file=chunk.source_file,
                    page=chunk.page,
                    metric=metric_match.group(1).casefold(),
                    period=period_match.group().strip() if period_match else None,
                    value_text=value_text,
                    numeric_value=numeric_value,
                    unit=unit,
                    context=line.strip(),
                )
            )
    return facts


def extract_reports(
    input_dir: Path, chunk_chars: int = 4000
) -> tuple[list[EvidenceChunk], list[FinancialFact]]:
    if chunk_chars < 1:
        raise ValueError("chunk_chars must be greater than zero")
    pdf_paths = sorted(path for path in input_dir.glob("*.pdf") if path.is_file())
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF reports found in {input_dir}")

    all_chunks: list[EvidenceChunk] = []
    all_facts: list[FinancialFact] = []
    for pdf_path in pdf_paths:
        source_hash = sha256_file(pdf_path)
        company = company_from_filename(pdf_path)
        with pdfplumber.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf.pages, start=1):
                page_content = render_page_content(page)
                if not page_content:
                    continue
                page_hash = hashlib.sha256(page_content.encode("utf-8")).hexdigest()
                for chunk_index, text in enumerate(
                    split_text(page_content, chunk_chars), start=1
                ):
                    chunk = EvidenceChunk(
                        evidence_id=(
                            f"{pdf_path.stem}:p{page_number}:c{chunk_index}"
                        ),
                        company=company,
                        source_file=pdf_path.name,
                        source_sha256=source_hash,
                        page=page_number,
                        chunk_index=chunk_index,
                        page_content_sha256=page_hash,
                        text=text,
                    )
                    all_chunks.append(chunk)
                    all_facts.extend(extract_facts(chunk))
    return all_chunks, all_facts


def save_extraction(
    chunks: Iterable[EvidenceChunk],
    facts: Iterable[FinancialFact],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "evidence_chunks.jsonl", (asdict(item) for item in chunks))
    write_jsonl(output_dir / "financial_facts.jsonl", (asdict(item) for item in facts))
