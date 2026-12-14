"""FastAPI HTTP server exposing /health, /ingest, /query, and /feedback endpoints."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.responses import HTMLResponse

from rag_pipeline.config import get_settings
from rag_pipeline.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from rag_pipeline.service import EnterpriseRAGService

app = FastAPI(
    title="Enterprise Agentic RAG API",
    description=(
        "Multi-architecture RAG platform supporting Standard, Hybrid RRF, Corrective RAG (CRAG), "
        "and Self-Reflective Agentic RAG across PgVector and Pinecone Serverless with LangSmith."
    ),
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_rag_service() -> EnterpriseRAGService:
    """FastAPI dependency returning singleton EnterpriseRAGService."""
    return EnterpriseRAGService(settings=get_settings())


STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def ui_home() -> HTMLResponse:
    """Serve the single-page interactive RAG chat, steps, and citations UI."""
    return HTMLResponse(content=STATIC_INDEX.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
def health_check(
    service: EnterpriseRAGService = Depends(get_rag_service),
) -> HealthResponse:
    """Return service readiness, active vector backend, and supported RAG modes."""
    return HealthResponse(
        environment=service.settings.app_env,
        default_backend=service.settings.vector_store,
        supported_modes=["standard", "hybrid", "crag", "agentic"],
        langsmith_tracing=service.settings.langchain_tracing_v2,
    )


@app.post("/ingest", response_model=IngestResponse, tags=["Knowledge Base"])
def ingest_documents(
    request: IngestRequest,
    service: EnterpriseRAGService = Depends(get_rag_service),
) -> IngestResponse:
    """Ingest Markdown, TXT, or PDF files into PgVector or Pinecone with tenant isolation."""
    try:
        return service.ingest(request)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@app.post("/query", response_model=QueryResponse, tags=["RAG"])
def query_rag(
    request: QueryRequest,
    service: EnterpriseRAGService = Depends(get_rag_service),
) -> QueryResponse:
    """Run a grounded RAG query selecting any architecture mode and vector backend."""
    try:
        return service.query(request)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@app.post("/feedback", response_model=FeedbackResponse, tags=["Observability"])
def submit_feedback(
    request: FeedbackRequest,
    service: EnterpriseRAGService = Depends(get_rag_service),
) -> FeedbackResponse:
    """Forward user thumbs-up/down scores directly to LangSmith traces."""
    try:
        return service.record_feedback(request)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to submit feedback to LangSmith: {exc}",
        ) from exc
