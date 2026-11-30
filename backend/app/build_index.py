"""Extract all configured reports and build their local Qdrant index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .pdf_ingest import DEFAULT_MANIFEST, DEFAULT_OUTPUT, extract_report_chunks, load_manifest
from .vector_store import replace_report_index


def build(manifest_path: Path, output_path: Path) -> int:
    reports = load_manifest(manifest_path)
    all_chunks: list[dict[str, Any]] = []
    for report in reports:
        chunks = extract_report_chunks(report)
        print(f"{report['company']}: extracted {len(chunks)} page-aware text chunks")
        if not chunks:
            print(f"Warning: no selectable text found in {report['path']}")
        all_chunks.extend(chunks)

    if not all_chunks:
        raise RuntimeError("No selectable PDF text was found. These reports may require OCR.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        for chunk in all_chunks:
            stream.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    count = replace_report_index(all_chunks)
    print(f"Created embeddings for {count} chunks in the local Qdrant collection.")
    print(f"Page-aware chunk manifest: {output_path}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.manifest, args.output)


if __name__ == "__main__":
    main()
