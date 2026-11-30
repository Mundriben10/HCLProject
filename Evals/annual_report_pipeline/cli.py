import argparse
import json
from pathlib import Path
from typing import Any

from .evidence_extractor import extract_reports, save_extraction
from .fact_question_generator import generate_questions_from_facts
from .golden_validator import GoldenDatasetValidator, approve_and_export
from .io_utils import read_jsonl, write_jsonl
from .question_generator import (
    GeminiClient,
    batch_chunks,
    build_prompt,
    normalize_questions,
)


def _extract(args: argparse.Namespace) -> None:
    chunks, facts = extract_reports(args.input_dir, args.chunk_chars)
    save_extraction(chunks, facts, args.output_dir)
    print(
        f"Extracted {len(chunks)} evidence chunks and {len(facts)} financial facts "
        f"to {args.output_dir}"
    )


def _generate(args: argparse.Namespace) -> None:
    chunks = read_jsonl(args.chunks)
    batches = list(batch_chunks(chunks, args.batch_size))
    client = GeminiClient(model=args.model)
    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as output_file:
        for batch_index, batch in enumerate(batches, start=1):
            print(
                f"Sending batch {batch_index}/{len(batches)} "
                f"({len(batch)} chunks, {len({item['company'] for item in batch})} "
                "companies)"
            )
            response_text = client.generate(build_prompt(batch))
            questions = normalize_questions(response_text, batch, batch_index)
            for question in questions:
                output_file.write(json.dumps(question, ensure_ascii=False) + "\n")
                count += 1
            output_file.flush()
    print(f"Generated {count} questions in {output_path}")


def _generate_from_facts(args: argparse.Namespace) -> None:
    questions = generate_questions_from_facts(
        facts_path=args.facts,
        output_path=args.output,
        batch_size=args.batch_size,
        model=args.model,
    )
    print(f"Done — {len(questions)} fact-based questions written to {args.output}")


def _validate(args: argparse.Namespace) -> None:
    chunks = read_jsonl(args.chunks)
    questions = read_jsonl(args.questions)
    validator = GoldenDatasetValidator(chunks, args.source_dir)
    results = validator.validate_all(questions)
    approved = approve_and_export(results, args.output)
    print(f"Exported {approved} human-approved questions to {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="annual-report-pipeline",
        description="Extract annual-report evidence and build a reviewed QA dataset.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    extract = commands.add_parser("extract", help="Extract text, tables, chunks, and facts")
    extract.add_argument("--input-dir", type=Path, default=Path("docs"))
    extract.add_argument("--output-dir", type=Path, default=Path("data"))
    extract.add_argument("--chunk-chars", type=int, default=4000)
    extract.set_defaults(handler=_extract)

    generate = commands.add_parser("generate", help="Generate questions in Gemini batches")
    generate.add_argument(
        "--chunks", type=Path, default=Path("data/evidence_chunks.jsonl")
    )
    generate.add_argument(
        "--output", type=Path, default=Path("data/generated_questions.jsonl")
    )
    generate.add_argument("--batch-size", type=int, default=6)
    generate.add_argument("--model", default="gemini-2.5-flash")
    generate.set_defaults(handler=_generate)

    gen_facts = commands.add_parser(
        "generate-from-facts",
        help="Generate questions from extracted financial facts via Gemini batches",
    )
    gen_facts.add_argument(
        "--facts", type=Path, default=Path("data/financial_facts.jsonl"),
        help="Path to financial_facts.jsonl from the extract step",
    )
    gen_facts.add_argument(
        "--output", type=Path, default=Path("data/fact_questions.jsonl"),
    )
    gen_facts.add_argument("--batch-size", type=int, default=15)
    gen_facts.add_argument("--model", default="gemini-2.5-flash")
    gen_facts.set_defaults(handler=_generate_from_facts)

    validate = commands.add_parser(
        "validate", help="Validate citations and numbers, review, and export JSONL"
    )
    validate.add_argument(
        "--chunks", type=Path, default=Path("data/evidence_chunks.jsonl")
    )
    validate.add_argument(
        "--questions", type=Path, default=Path("data/generated_questions.jsonl")
    )
    validate.add_argument("--source-dir", type=Path, default=Path("docs"))
    validate.add_argument("--output", type=Path, default=Path("data/golden.jsonl"))
    validate.set_defaults(handler=_validate)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    handler: Any = args.handler
    handler(args)
