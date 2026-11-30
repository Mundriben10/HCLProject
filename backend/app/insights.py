"""Load verified comparison values and render the dashboard chart."""

from __future__ import annotations

import csv
import re
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .settings import ROOT

METRICS_FILE = ROOT / "data" / "metrics.csv"
PROFITS_FILE = ROOT / "data" / "profit_metrics.csv"
HEADCOUNT_FILE = ROOT / "data" / "headcount_metrics.csv"

COMPANY_NAMES = {
    "hcltech": ("hcltech", "hcl tech", "hcl technologies"),
    "tcs": ("tcs", "tata consultancy"),
    "infosys": ("infosys",),
}


def load_insights() -> dict[str, Any]:
    with METRICS_FILE.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return {"metric": None, "values": [], "chart_url": "/api/insights/chart.png"}
    values = [
        {
            "company": row["company"],
            "value": int(row["value"]),
            "unit": row["unit"],
            "fiscal_year": row["fiscal_year"],
            "report_title": row["report_title"],
            "source_url": row["source_url"],
            "download_date": row["download_date"],
            "pdf_page": int(row["pdf_page"]),
        }
        for row in rows
    ]
    return {
        "metric": rows[0]["metric"],
        "fiscal_year": rows[0]["fiscal_year"],
        "unit": rows[0]["unit"],
        "values": values,
        "chart_url": "/api/insights/chart.png",
    }


def query_insights(question: str) -> dict[str, Any]:
    """Select an available report metric and companies from a user's question."""
    query = question.casefold()
    mentioned_years = set(re.findall(r"\b20\d{2}\b", query))
    if mentioned_years and not mentioned_years.issubset({"2025", "2026"}):
        return {
            "metric": None,
            "values": [],
            "message": "The dashboard data currently covers FY 2025–26 only. I can’t show a comparison for the year you requested.",
        }

    if any(word in query for word in ("margin", "growth", "change", "increase", "decrease")):
        return {
            "metric": None,
            "values": [],
            "message": "That metric is not in the current comparison data. Try consolidated revenue, net profit, or employee headcount for FY 2025–26.",
        }

    if any(word in query for word in ("profit", "net income", "earnings")):
        metric_id = "profit"
        file_path = PROFITS_FILE
        metric_name = "Consolidated profit for the year (net profit)"
    elif any(word in query for word in ("headcount", "employee count", "number of employees", "total employees", "workforce size", "people count")) or (
        "how many employees" in query and not any(word in query for word in ("train", "trained", "skill", "ai/", "genai"))
    ):
        metric_id = "headcount"
        file_path = HEADCOUNT_FILE
        metric_name = "Company-reported employee count"
    elif any(word in query for word in ("revenue", "sales")) or (
        "turnover" in query and not any(word in query for word in ("employee", "workforce", "attrition"))
    ):
        metric_id = "revenue"
        file_path = METRICS_FILE
        metric_name = "Consolidated revenue from operations"
    else:
        return {
            "metric": None,
            "values": [],
            "message": "I can currently compare consolidated revenue, net profit, or employee headcount for FY 2025–26.",
        }

    with file_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected_companies = [
        company for company, terms in COMPANY_NAMES.items()
        if any(term in query for term in terms)
    ]
    compare_all = any(term in query for term in ("compare", "comparison", "three companies", "all companies"))
    if selected_companies and not compare_all:
        rows = [row for row in rows if row["company"].casefold() in selected_companies]

    values = [
        {
            "company": row["company"],
            "value": int(row["value"]),
            "unit": row["unit"],
            "fiscal_year": row["fiscal_year"],
            "report_title": row["report_title"],
            "source_url": row["source_url"],
            "download_date": row["download_date"],
            "pdf_page": int(row["pdf_page"]),
        }
        for row in rows
    ]
    for index, item in enumerate(values, start=1):
        item["ref"] = f"S{index}"
    return {
        "metric": metric_name,
        "metric_id": metric_id,
        "fiscal_year": "2025-26",
        "unit": rows[0]["unit"],
        "values": values,
        "message": None,
        "chart_url": f"/api/insights/chart.png?metric={metric_id}" + (f"&company={values[0]['company']}" if len(values) == 1 else ""),
    }


def chart_png(metric: str = "revenue", company: str | None = None) -> bytes:
    metric_files = {"profit": PROFITS_FILE, "headcount": HEADCOUNT_FILE}
    if metric in metric_files:
        with metric_files[metric].open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        data = {
            "metric": rows[0]["metric"] if rows else "Profit",
            "fiscal_year": rows[0]["fiscal_year"] if rows else "",
            "unit": rows[0]["unit"] if rows else "",
            "values": [
                {"company": row["company"], "value": int(row["value"])}
                for row in rows if not company or row["company"].casefold() == company.casefold()
            ],
        }
    else:
        data = load_insights()
        if company:
            data["values"] = [item for item in data["values"] if item["company"].casefold() == company.casefold()]
    values = data["values"]
    fig, ax = plt.subplots(figsize=(8.4, 3.5), dpi=160)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    if values:
        companies = [item["company"] for item in values]
        amounts = [item["value"] for item in values]
        bars = ax.bar(companies, amounts, color=["#3479cc", "#3c9b82", "#8268c8"], width=0.52)
        ax.bar_label(bars, labels=[f"{value:,.0f}" for value in amounts], padding=5, fontsize=9, color="#35465b")
        ax.set_ylim(0, max(amounts) * 1.18)
    ax.set_title(f"{data.get('metric', 'Revenue')} · FY {data.get('fiscal_year', '')}", loc="left", pad=16, fontsize=13, fontweight="bold", color="#172435")
    ax.set_ylabel(data.get("unit", ""), color="#697789", fontsize=9)
    ax.grid(axis="y", color="#e9edf2", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#dce3eb")
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.tick_params(axis="x", colors="#455468", labelsize=9, length=0, pad=8)
    fig.tight_layout(pad=1.4)
    output = BytesIO()
    fig.savefig(output, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output.getvalue()
