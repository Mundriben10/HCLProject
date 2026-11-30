from __future__ import annotations

import json
import hashlib
import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from src.answering import answer_question
from src.ingest import extract_report
from src.metrics import extract_metric_candidates, normalize_metric_frame
from src.retrieval import build_index


st.set_page_config(page_title="Annual Report Comparison Assistant", page_icon="📊", layout="wide")
st.title("Annual Report Comparison Assistant")
st.caption("Compare three NSE-listed IT companies using evidence from their annual reports only.")


class LocalPdf:
    def __init__(self, path: Path):
        self.name = path.name
        self._data = path.read_bytes()

    def getvalue(self) -> bytes:
        return self._data


def official_report_url(company: str) -> str:
    name = company.lower()
    if "tcs" in name:
        return "https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2025-26/ar/annual-report-2025-2026.pdf"
    if "infosys" in name:
        return "https://www.infosys.com/investors/reports-filings/annual-report/annual-reports/ar-2025-26.html"
    if "hcl" in name:
        return "https://www.hcltech.com/investor-relations/annual-report"
    return "Not provided"

if "reports" not in st.session_state:
    st.session_state.reports = []
if "metric_rows" not in st.session_state:
    st.session_state.metric_rows = []
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "last_processed_signature" not in st.session_state:
    st.session_state.last_processed_signature = ""

with st.sidebar:
    st.header("1 · Add annual reports")
    st.write("Add three machine-readable PDFs. Processing starts automatically when all three are selected.")
    uploads = st.file_uploader("Annual report PDFs", type=["pdf"], accept_multiple_files=True)
    if not uploads:
        bundled_reports = sorted((APP_DIR / "data" / "reports").glob("*.pdf"))
        if len(bundled_reports) == 3:
            uploads = [LocalPdf(path) for path in bundled_reports]
            st.success("Loaded the three annual reports included with this project; processing starts automatically.")
    company_names = st.text_input("Company names, in upload order (optional; inferred from filenames)", placeholder="TCS, Infosys, HCLTech")
    fiscal_years = st.text_input("Fiscal years, in the same order (optional; inferred from report text)", placeholder="FY2025, FY2025, FY2025")
    source_urls = st.text_area("Official report URLs, one per line (optional)")
    downloaded = st.date_input("Download date", value=date.today())

    if uploads and len(uploads) != 3:
        st.info(f"{len(uploads)} of 3 reports selected. Add {3 - len(uploads)} more to start extraction.")
    elif uploads and len(uploads) == 3:
        names = [x.strip() for x in company_names.split(",") if x.strip()]
        years = [x.strip() for x in fiscal_years.split(",") if x.strip()]
        urls = [x.strip() for x in source_urls.splitlines()]
        signature_data = "|".join(f"{u.name}:{hashlib.sha1(u.getvalue()).hexdigest()}" for u in uploads)
        signature = hashlib.sha1(f"{signature_data}|{company_names}|{fiscal_years}|{source_urls}".encode()).hexdigest()
        if signature != st.session_state.last_processed_signature:
            reports, chunks, rows = [], [], []
            progress = st.progress(0)
            status = st.empty()
            for i, upload in enumerate(uploads):
                inferred_name = upload.name.rsplit(".", 1)[0]
                inferred_name = re.sub(r"(?i)(annual.?report|integrated.?report|ar)[-_ ]*(?:20)?\d{2,4}.*$", "", inferred_name).strip(" _-") or upload.name
                company = names[i] if i < len(names) else inferred_name
                year = years[i] if i < len(years) else (years[0] if len(years) == 1 else "")
                if not year:
                    year_match = re.search(r"(20\d{2})[-_](20\d{2}|\d{2})", upload.name)
                    if year_match:
                        year = f"FY{year_match.group(1)}-{year_match.group(2)[-2:]}"
                    elif re.search(r"(?i)\bar[-_]?26\b", upload.name):
                        year = "FY2025-26"
                try:
                    status.info(f"Extracting report {i + 1} of 3: {upload.name}")
                    result = extract_report(upload.getvalue(), upload.name, company, year,
                                            urls[i] if i < len(urls) and urls[i] else official_report_url(company), downloaded.isoformat())
                    reports.append(result["source"])
                    chunks.extend(result["chunks"])
                    rows.extend(extract_metric_candidates(result["pages"], result["source"]))
                except Exception as exc:
                    st.error(f"Could not process {upload.name}: {exc}")
                progress.progress((i + 1) / 3)
            if len(reports) == 3:
                metric_names = list(dict.fromkeys(row["metric"] for row in rows)) or ["Revenue (₹ crore)"]
                for metric in metric_names:
                    present = {row["company"] for row in rows if row["metric"] == metric}
                    for report in reports:
                        if report["company"] not in present:
                            rows.append({"company": report["company"], "fiscal_year": report["fiscal_year"],
                                         "metric": metric, "value": None, "unit": "verify and enter",
                                         "page": "", "report_title": report["report_title"],
                                         "notes": "No candidate detected. Enter a verified value and PDF page."})
                st.session_state.reports = reports
                st.session_state.chunks = chunks
                st.session_state.metric_rows = rows
                with st.spinner("Preparing report search…"):
                    st.session_state.search_index = build_index(chunks)
                st.session_state.last_processed_signature = signature
                status.success(f"Done: extracted {len(reports)} reports and prepared {len(chunks)} page-aware chunks.")

st.divider()
left, right = st.columns([1.2, 1])
with left:
    st.header("2 · Comparison chart")
    if st.session_state.reports:
        st.caption("Metric values are candidates extracted from report text. Verify them against the cited PDF page before presenting.")
        if st.session_state.metric_rows:
            frame = pd.DataFrame(st.session_state.metric_rows)
            metrics = sorted(frame["metric"].dropna().unique().tolist())
            selected = st.selectbox("Metric", metrics)
            chart_data = frame[frame.metric == selected].copy()
            # The editable grid lets teams correct extraction and record a verified source value.
            edited = st.data_editor(
                chart_data[["company", "fiscal_year", "value", "unit", "page", "report_title", "notes"]],
                hide_index=True, use_container_width=True, num_rows="dynamic",
                column_config={"value": st.column_config.NumberColumn("Value", format="%.3f")},
                key=f"metric_edit_{selected}",
            )
            normalized = normalize_metric_frame(edited, selected)
            if not normalized.empty:
                fig = px.bar(normalized, x="company", y="display_value", color="fiscal_year",
                             hover_data={"unit": True, "page": True, "report_title": True, "display_value": False},
                             labels={"company": "Company", "display_value": selected, "fiscal_year": "Fiscal year"},
                             title=f"{selected} comparison · verify periods and definitions")
                fig.update_layout(legend_title_text="Fiscal year")
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Hover over a bar for its report title, page, unit, and fiscal year. Differences in definitions or periods must be stated.")
            st.session_state.metric_rows = edited.assign(metric=selected).to_dict("records")
        else:
            st.warning("No common metric candidates were detected. Review the PDF text and add verified rows in the chart data CSV template.")
    else:
        st.info("Upload three reports to extract candidate metrics and generate the comparison chart.")

with right:
    st.header("3 · Ask the reports")
    question = st.text_input("Question", placeholder="What revenue did each company report?")
    if st.button("Find evidence", type="primary", disabled=not bool(st.session_state.chunks)):
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            response = answer_question(question, st.session_state.chunks, st.session_state.search_index, st.session_state.metric_rows)
            if response["found"]:
                st.markdown(response["answer"])
                st.subheader("Report evidence")
                for hit in response["evidence"]:
                    meta = hit["metadata"]
                    st.markdown(f"**{meta['company']} · {meta['report_title']} · {meta['fiscal_year']} · PDF page {meta['page']}**")
                    st.write(hit["text"])
            else:
                st.warning("Not found in the reports")
                st.caption("No sufficiently relevant report passage was retrieved. The system does not answer from outside sources.")

st.divider()
st.header("Source register")
if st.session_state.reports:
    st.dataframe(pd.DataFrame(st.session_state.reports), hide_index=True, use_container_width=True)
    register = {
        "sources": st.session_state.reports,
        "metric_candidates": st.session_state.metric_rows,
    }
    st.download_button("Download source register and metric records (JSON)", json.dumps(register, indent=2),
                       file_name="annual_report_source_register.json", mime="application/json")
else:
    st.caption("Company, report title, fiscal year, official URL, download date, and extraction status will appear here.")

st.caption("This application is a hackathon prototype. It does not use news, broker notes, or other external sources as answer evidence.")
