"""FastAPI entry point for the annual report insights application."""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import os

from .rag import answer_with_sources
from .insights import chart_png, load_insights, query_insights
from .evaluation import evaluation_overview, run_evaluation

app = FastAPI(
    title="Annual Report Insights",
    description="Compare and ask questions about IT company annual reports.",
    version="0.1.0",
)
allowed_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv("FRONTEND_ORIGINS", "").split(",")
    if origin.strip()
]
allowed_origins.extend(["http://localhost:5173", "http://127.0.0.1:5173"])

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=10)


class InsightsRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/ask")
def ask(request: AskRequest) -> dict[str, object]:
    try:
        return answer_with_sources(request.question, request.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Report search failed. Check the backend logs.") from exc


@app.get("/api/insights")
def insights() -> dict[str, object]:
    return load_insights()


@app.post("/api/insights/query")
def insights_query(request: InsightsRequest) -> dict[str, object]:
    result = query_insights(request.query)
    if result.get("values"):
        return result
    try:
        answer = answer_with_sources(
            f"Compare HCLTech, TCS, and Infosys on this annual-report disclosure: {request.query}",
            top_k=9,
            compare_all=True,
        )
        return {
            "metric": None,
            "values": [],
            "answer": answer["answer"],
            "sources": answer["sources"],
            "message": None,
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Report comparison failed. Check the backend logs.") from exc


@app.get("/api/insights/chart.png")
def insights_chart(metric: str = "revenue", company: str | None = None):
    from fastapi.responses import Response

    return Response(content=chart_png(metric=metric, company=company), media_type="image/png")


@app.get("/api/evaluation/overview")
def evaluation_info() -> dict[str, object]:
    return evaluation_overview()


@app.post("/api/evaluation/run")
def evaluate_rag() -> dict[str, object]:
    try:
        return run_evaluation()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Evaluation failed: {exc}") from exc
