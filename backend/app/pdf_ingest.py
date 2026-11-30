"""Extract page-aware text chunks from the configured annual reports."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "data" / "reports.json"
DEFAULT_OUTPUT = ROOT / "data" / "index" / "report_chunks.jsonl"


def split_page_text(text: str, max_chars: int = 1400, overlap: int = 180) -> Iterator[str]:
    """Split one page into readable chunks without crossing page boundaries."""
    normalized = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not normalized:
        return

    start = 0
    while start < len(normalized):
        end = min(start + max_chars, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start, end)
            if boundary > start + max_chars // 2:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            yield chunk
        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)


def extract_report_chunks(report: dict[str, Any], root: Path = ROOT) -> list[dict[str, Any]]:
    """Read a report and return chunks carrying report and physical PDF page metadata."""
    pdf_path = (root / report["path"]).resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Report PDF not found: {pdf_path}")

    chunks: list[dict[str, Any]] = []
    with fitz.open(pdf_path) as document:
        for page_index, page in enumerate(document):
            page_number = page_index + 1
            page_text = page.get_text("text", sort=True)
            for chunk_index, text in enumerate(split_page_text(page_text)):
                identity = f"{report['company']}:{page_number}:{chunk_index}:{text}"
                chunks.append(
                    {
                        "id": hashlib.sha256(identity.encode("utf-8")).hexdigest(),
                        "company": report["company"],
                        "report_title": report["report_title"],
                        "fiscal_year": report["fiscal_year"],
                        "source_file": pdf_path.name,
                        "page": page_number,
                        "text": text,
                    }
                )
    return chunks


def load_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    reports = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(reports, list) or not reports:
        raise ValueError("The report manifest must contain a non-empty list.")
    for report in reports:
        for key in ("company", "report_title", "fiscal_year", "path"):
            if not report.get(key):
                raise ValueError(f"A report entry is missing required field: {key}")
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    reports = load_manifest(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with args.output.open("w", encoding="utf-8") as output_file:
        for report in reports:
            chunks = extract_report_chunks(report)
            for chunk in chunks:
                output_file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
            total += len(chunks)
            print(f"{report['company']}: extracted {len(chunks)} chunks")
    print(f"Wrote {total} page-aware chunks to {args.output}")


if __name__ == "__main__":
    main()
