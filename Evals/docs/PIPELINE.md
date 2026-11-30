# Annual report evidence pipeline

The pipeline extracts searchable evidence from PDFs, sends evidence chunks to
Gemini in bounded batches, and exports only questions that pass validation and
receive human approval.

## Install

From the repository root in PowerShell:

```powershell
uv pip install -r requirements.txt
```

Set `GEMINI_API_KEY` in the environment before running question generation:

```powershell
$env:GEMINI_API_KEY = "your-key"
```

## Run

Extract page text and tables, then write evidence chunks and structured
financial facts as JSONL:

```powershell
.\.venv\Scripts\python.exe -m annual_report_pipeline extract --input-dir docs --output-dir data
```

Generate evidence-grounded questions. Chunks are distributed across companies
so batches can support cross-company comparisons:

```powershell
.\.venv\Scripts\python.exe -m annual_report_pipeline generate --chunks data\evidence_chunks.jsonl --output data\generated_questions.jsonl --batch-size 6
```

Validate citations against the original PDFs, check numeric claims against
cited evidence, remove duplicate questions, and review each valid question:

```powershell
.\.venv\Scripts\python.exe -m annual_report_pipeline validate --chunks data\evidence_chunks.jsonl --questions data\generated_questions.jsonl --source-dir docs --output data\golden.jsonl
```

The validator verifies source-file hashes, page numbers, and extracted page
content. Numeric validation checks that numeric values in each claim and answer
occur in their cited evidence; it does not infer unit conversions. Only
questions explicitly approved at the interactive prompt are written to the
final JSONL file.

Run the unit tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```
