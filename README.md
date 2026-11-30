# Annual Report Insights

A small RAG and comparison dashboard for the FY 2025–26 annual reports of HCLTech, TCS, and Infosys. Answers are retrieved from report passages and cite the company, report, and PDF page. The Insights tab compares consolidated revenue, net profit, and company-reported employee counts.

## Requirements

- Python 3.11 or newer
- Node.js and npm
- Internet access on first run to download the embedding model and install packages
- A Groq API key for generated answers

## Setup

From the repository root in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Put your `GROQ_API_KEY` in `.env`. `.env` is ignored by Git. For this workspace, the app can also read the existing workspace-level `.env` without copying its secret into this repository.

Build the PDF text chunks and local vector index:

```powershell
python -m backend.app.build_index
```

Start the backend in one terminal:

```powershell
uvicorn backend.app.main:app --reload
```

Start the frontend in a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. The API runs at <http://localhost:8000>; its health endpoint is `/health`.

The first indexing run downloads `sentence-transformers/all-MiniLM-L6-v2`. The script extracts overlapping, page-bounded text chunks and stores embeddings with report metadata in local Qdrant at `data/index/qdrant/`. The generated `data/index/report_chunks.jsonl` is also searched with BM25 keyword ranking; reciprocal-rank fusion combines exact-term matches with semantic matches, which helps with table labels and long-report terminology. Both index outputs are ignored by Git. Rebuild the index after changing reports or the manifest.

## Project structure

- `backend/app/pdf_ingest.py` — page-preserving PDF extraction and chunking.
- `backend/app/vector_store.py` — local embeddings and Qdrant storage.
- `backend/app/build_index.py` — rebuilds the report index.
- `backend/app/rag.py` — hybrid semantic and BM25 retrieval, verified numeric answers, grounded generation, and source references.
- `backend/app/insights.py` — metrics loading and Matplotlib chart rendering.
- `backend/app/evaluation.py` — golden-set evaluation for retrieval, answers, citations, and refusals.
- `frontend/` — the Ask Reports and Insights tabs.
- `data/reports.json` — report identity and local file paths.
- `data/metrics.csv` — chart values and source pages.
- `data/profit_metrics.csv` — consolidated net-profit values and source pages.
- `data/headcount_metrics.csv` — company-reported employee counts and source pages for the Insights chart.
- `data/golden_set.json` — report-grounded evaluation questions, expected answers, pages, and edge-case tags.
- `data/reports/` — local source PDFs; excluded from Git due to file size.

## Evaluation tab

The Evaluation tab runs all 20 golden cases against the current retrieval and answer pipeline. The set covers revenue, profit, margin trends, headcount, attrition, AI investment, customer and geographic mix, stated risks, multi-company and multi-metric questions, aliases, unsupported facts, out-of-scope questions, and prompt injection. It reports context precision, context recall, faithfulness, answer relevancy, answer correctness, citation accuracy, and refusal accuracy. LLM-judge scores are approximate; the tab also shows per-case evidence, citations, and issues below the 0.70 threshold. A full run can make up to two Groq requests per case.

## Source register

| Company | Report | Fiscal year | Source URL | Date received |
|---|---|---:|---|---|
| HCLTech | HCLTech Annual Report 2025–26 | 2025–26 | [Official report page](https://www.hcltech.com/investor-relations/annual-report) | 2026-11-30 |
| TCS | TCS Annual Report 2025–26 | 2025–26 | [Official PDF](https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2025-26/ar/annual-report-2025-2026.pdf) | 2026-11-30 |
| Infosys | Infosys Annual Report 2025–26 | 2025–26 | [Official PDF](https://www.infosys.com/investors/reports-filings/annual-report/annual/documents/infosys-ar-26.pdf) | 2026-11-30 |

The reports were provided to the project on this date; the original download dates were not supplied.

## Dashboard metric and sources

The Insights tab accepts natural-language comparison questions. Verified revenue, net profit, and company-reported employee counts produce a chart and table; other topics such as customer and geographic mix, AI investments, margins, and risks are answered from retrieved report passages with page citations. If the reports do not support an answer, the app returns “Not found in the reports.” Employee-count definitions may differ between companies, as noted below the chart.

The revenue figures for the year ended 31 March 2026, all in INR crore:

| Company | Value | Annual report PDF page |
|---|---:|---:|
| HCLTech | 130,144 | 375 |
| TCS | 267,021 | 167 |
| Infosys | 178,650 | 287 |

Values were transcribed from the consolidated statements of profit and loss in the supplied annual reports. The report link, page, fiscal year, and units are included in `data/metrics.csv` and in the dashboard table.

Net profit values are in `data/profit_metrics.csv`: HCLTech INR 16,652 crore (PDF p. 375), TCS INR 49,454 crore (PDF p. 167), and Infosys INR 29,474 crore (PDF p. 287). These are consolidated “profit for the year” values.

Company-reported employee counts are in `data/headcount_metrics.csv`: HCLTech 227,181 (PDF p. 94), TCS 584,519 (PDF p. 23), and Infosys 328,594 (PDF p. 25). These are the headline figures disclosed in each report; workforce definitions can differ.

## Failed attempts and constraints

- The first configured FastEmbed model name was not supported by the installed library. It was replaced with the supported `sentence-transformers/all-MiniLM-L6-v2`; the local index now contains 6,359 page-tagged chunks.
- The parser extracts selectable PDF text and does not run OCR. The supplied reports produced text on extraction.
- The Q&A uses the report passages only. It returns “Not found in the reports” when retrieval is empty/weak or the generated answer has no source marker. Review citations during the demo.

## Team contributions

Suggested ownership areas; replace the member labels with names and revise these sentences to reflect actual work before submission:

- Member 1 owns report source registration and PDF preparation. This member reviews extracted text and page-number mapping across the three reports. They record any extraction issues and report-source details.
- Member 2 owns chunking, embeddings, and local Qdrant indexing. This member maintains retrieval and cited answer generation. They review refusal behavior and prepare unsupported-question examples.
- Member 3 owns the dashboard metric and its source verification. This member maintains `metrics.csv` with values, units, fiscal years, and report pages. They maintain the Matplotlib chart and document comparability limits.
- Member 4 owns the React interface and API integration. This member keeps source citations visible in both tabs. They maintain run instructions and prepare the demo flow and submission report.

## AI assistance and prior work

An AI coding assistant helped plan the architecture, implement the extraction, retrieval, API, and interface code, and inspect the reported revenue values against the supplied PDFs. The team should review generated code and verify live answer citations. The retrieval design was informed by the team member’s earlier Week 3 RAG project; this application was built for the supplied annual-report use case.
