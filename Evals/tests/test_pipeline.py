import unittest
from decimal import Decimal

from annual_report_pipeline.evidence_extractor import (
    EvidenceChunk,
    extract_facts,
    split_text,
)
from annual_report_pipeline.golden_validator import (
    GoldenDatasetValidator,
    normalized_question,
    numeric_values,
)
from annual_report_pipeline.question_generator import batch_chunks, normalize_questions


def make_chunk(evidence_id: str, company: str, page: int, text: str) -> dict:
    return {
        "evidence_id": evidence_id,
        "company": company,
        "source_file": f"{company}.pdf",
        "source_sha256": "source-hash",
        "page": page,
        "chunk_index": 1,
        "page_content_sha256": "page-hash",
        "text": text,
    }


class PipelineTests(unittest.TestCase):
    def test_split_text_respects_limit_and_preserves_content(self) -> None:
        chunks = split_text("Alpha beta gamma delta", 10)
        self.assertTrue(all(len(chunk) <= 10 for chunk in chunks))
        self.assertEqual(" ".join(chunks), "Alpha beta gamma delta")

    def test_batch_chunks_spreads_companies_across_each_batch(self) -> None:
        chunks = [
            make_chunk(f"a{index}", "A", index, "A") for index in range(3)
        ] + [make_chunk(f"b{index}", "B", index, "B") for index in range(3)]
        batches = list(batch_chunks(chunks, 2))
        self.assertTrue(all(len(batch) <= 2 for batch in batches))
        self.assertEqual(
            [{chunk["company"] for chunk in batch} for batch in batches],
            [{"A", "B"}, {"A", "B"}, {"A", "B"}],
        )

    def test_normalize_questions_rejects_out_of_batch_citations(self) -> None:
        batch = [make_chunk("allowed", "A", 1, "Revenue was 12 crore.")]
        response = (
            '{"questions":[{"question":"Q?","expected_answer":"12 crore",'
            '"question_type":"single_hop","claims":[{"text":"12 crore",'
            '"citations":["not-allowed"]}]}]}'
        )
        with self.assertRaisesRegex(ValueError, "outside its batch"):
            normalize_questions(response, batch, 1)

    def test_numeric_values_normalize_commas_currency_and_units(self) -> None:
        self.assertEqual(
            numeric_values("Revenue was ₹1,250.50 crore and margin was 10%."),
            {Decimal("1250.50"), Decimal("10")},
        )

    def test_validator_detects_unsupported_numbers_and_duplicates(self) -> None:
        chunk = make_chunk("e1", "A", 1, "Revenue was ₹1,250 crore.")
        validator = GoldenDatasetValidator([chunk], source_dir=None)
        # Replace PDF verification so this unit test only checks evidence logic.
        validator._verify_original_page = lambda item: None
        question = {
            "question": "What was revenue?",
            "expected_answer": "Revenue was ₹1,250 crore.",
            "claims": [
                {
                    "text": "Revenue was ₹1,250 crore.",
                    "citations": [{"evidence_id": "e1", "page": 1}],
                }
            ],
        }
        unsupported = {
            **question,
            "question": "What was revenue in the next year?",
            "expected_answer": "Revenue was ₹1,300 crore.",
            "claims": [
                {
                    "text": "Revenue was ₹1,300 crore.",
                    "citations": [{"evidence_id": "e1", "page": 1}],
                }
            ],
        }
        results = validator.validate_all([question, question, unsupported])
        self.assertEqual(results[0][1], [])
        self.assertIn("duplicate question", results[1][1])
        self.assertTrue(
            any("unsupported numeric value" in error for error in results[2][1])
        )

    def test_extract_facts_keeps_citation_metadata(self) -> None:
        chunk = EvidenceChunk(
            evidence_id="hcl:p1:c1",
            company="HCL",
            source_file="hcl.pdf",
            source_sha256="hash",
            page=1,
            chunk_index=1,
            page_content_sha256="page-hash",
            text="Revenue: ₹1,250 crore",
        )
        facts = extract_facts(chunk)
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0].numeric_value, "1250")
        self.assertEqual(facts[0].unit, "crore")
        self.assertEqual(facts[0].page, 1)
        self.assertIsNone(facts[0].period)

    def test_question_normalization_ignores_punctuation_and_case(self) -> None:
        self.assertEqual(
            normalized_question("What was Revenue?"),
            normalized_question(" what WAS revenue "),
        )


if __name__ == "__main__":
    unittest.main()
