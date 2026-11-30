# Project description

## 1. Approach
The project compares FY 2025–26 annual reports from HCLTech, TCS, and Infosys. It extracts page-tagged passages, retrieves them for natural-language questions, and generates concise answers with report citations. A separate dashboard charts consolidated revenue from operations using values transcribed from the consolidated statements.

## 2. Tools, models, and libraries
The backend uses Python, FastAPI, PyMuPDF, FastEmbed, local Qdrant, Groq, and Matplotlib. FastEmbed uses `sentence-transformers/all-MiniLM-L6-v2`. The frontend uses React and Vite. CSV and JSON files store metric values and report metadata.

## 3. Constraints
PDF extraction does not include OCR. Answer generation requires a Groq API key and internet access. Each teammate needs the supplied PDFs and must build the local vector index. The initial dashboard covers one metric and one fiscal year.

## 4. Assumptions
The supplied PDFs are official, machine-readable reports for the same fiscal year. Consolidated revenue from operations is reported in INR crore and is comparable across the three companies. Answers should be refused when report passages do not support them.

## 5. Five design decisions
1. Keep company, report, and PDF page metadata attached to each passage.
2. Use local embeddings and Qdrant instead of a hosted vector database.
3. Store chart values in a reviewable CSV, not runtime extraction.
4. Show the source report and PDF page beside each chart value.
5. Keep the interface focused on Ask Reports and Insights.

## 6. AI-assistant support
An AI coding assistant helped plan and implement extraction, retrieval, API, and interface code. It also inspected the supplied reports and drafted the revenue entries. The team should check generated answers and citations before the demo.

## 7. Prior work
The retrieval approach was informed by a team member’s Week 3 RAG project. This version adds annual-report extraction, page citations, financial metrics, and a comparison dashboard.

## 8. Failed attempts
The first FastEmbed model name was unsupported by the installed library. It was replaced with supported `sentence-transformers/all-MiniLM-L6-v2`. The final local Qdrant index contains 6,359 page-tagged chunks.
