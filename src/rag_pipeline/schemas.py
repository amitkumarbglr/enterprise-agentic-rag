"""Pydantic v2 models for API contracts, structured LLM graders, and responses."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RAGMode = Literal["standard", "hybrid", "crag", "agentic"]
VectorBackend = Literal["pgvector", "pinecone"]
RouteTarget = Literal["vectorstore_retrieval", "direct_answer", "decompose_subqueries"]


# ---------------------------------------------------------------------------
# Structured LLM Output Schemas (used with .with_structured_output())
# ---------------------------------------------------------------------------


class DocumentGrade(BaseModel):
    """Binary relevance verdict for a retrieved document chunk."""

    binary_score: Literal["yes", "no"] = Field(
        description="Whether the retrieved chunk is relevant to answering the user question."
    )
    rationale: str = Field(
        default="",
        description="Concise justification for the relevance decision.",
    )


class QueryRewrite(BaseModel):
    """Rewritten search query optimized for enterprise vector and lexical recall."""

    rewritten_query: str = Field(
        description="Improved search query preserving domain terms and entities."
    )
    rationale: str = Field(
        default="",
        description="Brief reason explaining what ambiguity or recall gap was fixed.",
    )


class RouteDecision(BaseModel):
    """Agentic router decision selecting execution path for incoming queries."""

    route: RouteTarget = Field(
        description=(
            "Choose 'vectorstore_retrieval' for single-hop knowledge queries, "
            "'decompose_subqueries' for complex multi-hop comparisons, or "
            "'direct_answer' for greetings or meta questions."
        )
    )
    rationale: str = Field(
        default="",
        description="Why this routing strategy was selected.",
    )


class SubQueryPlan(BaseModel):
    """Decomposed sub-queries for multi-hop enterprise questions."""

    subqueries: list[str] = Field(
        min_length=1,
        max_length=4,
        description="Focused, self-contained sub-questions to retrieve in parallel.",
    )


class ReflectionGrade(BaseModel):
    """Self-RAG verification checking groundedness and answer usefulness."""

    is_grounded: Literal["yes", "no"] = Field(
        description="Is every factual claim in the draft answer supported by retrieved context?"
    )
    is_useful: Literal["yes", "no"] = Field(
        description="Does the draft answer directly and completely address the user question?"
    )
    critique: str = Field(
        default="",
        description="Actionable feedback if ungrounded or incomplete.",
    )


# ---------------------------------------------------------------------------
# FastAPI & Service Request/Response Schemas
# ---------------------------------------------------------------------------


class Citation(BaseModel):
    """Grounded source reference attached to an answer."""

    source: str = Field(description="Filename of the cited enterprise document.")
    chunk_id: str = Field(description="Deterministic chunk identifier.")
    chunk_index: int = Field(default=0, ge=0)
    tenant_id: str = Field(description="Tenant scope that owns this document.")
    snippet: str = Field(description="Short excerpt supporting the generated claim.")
    score: float | None = Field(default=None, description="Retrieval or RRF fusion score.")


class IngestRequest(BaseModel):
    """Payload for ingesting local markdown, text, or PDF documents."""

    source_path: str = Field(
        default="data/sample_docs",
        description="Path to a document file or directory to ingest.",
    )
    tenant_id: str = Field(
        default="acme-corp",
        min_length=1,
        max_length=128,
        description="Tenant identifier used for strict isolation.",
    )
    backend: VectorBackend | None = Field(
        default=None,
        description="Override default vector backend ('pgvector' or 'pinecone').",
    )


class IngestResponse(BaseModel):
    """Result summary returned after document ingestion."""

    backend: VectorBackend
    tenant_id: str
    documents_loaded: int
    chunks_indexed: int
    sources: list[str]


class QueryRequest(BaseModel):
    """Unified RAG query payload across all four architectures and both backends."""

    query: str = Field(..., min_length=1, max_length=4000)
    rag_mode: RAGMode = Field(default="agentic")
    backend: VectorBackend | None = Field(
        default=None,
        description="Runtime vector backend override ('pgvector' or 'pinecone').",
    )
    tenant_id: str = Field(default="acme-corp", min_length=1, max_length=128)
    thread_id: str | None = Field(
        default=None,
        description="Conversation thread ID for Agentic MemorySaver checkpointing.",
    )
    top_k: int = Field(default=4, ge=1, le=20)


class QueryResponse(BaseModel):
    """Structured answer with citations, LangSmith run_id, and execution trace metadata."""

    answer: str
    rag_mode: RAGMode
    backend: VectorBackend
    tenant_id: str
    thread_id: str | None = None
    run_id: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    trace_metadata: dict[str, Any] = Field(default_factory=dict)


class FeedbackRequest(BaseModel):
    """User feedback payload forwarded to LangSmith."""

    run_id: str = Field(..., min_length=1, description="LangSmith trace run UUID.")
    score: float = Field(..., ge=0.0, le=1.0, description="1.0 for thumbs-up, 0.0 for thumbs-down.")
    key: str = Field(default="user_score", min_length=1, max_length=64)
    comment: str | None = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    """Confirmation returned after logging feedback to LangSmith."""

    status: Literal["recorded"] = "recorded"
    run_id: str
    key: str
    score: float


class HealthResponse(BaseModel):
    """Service liveness and configuration summary."""

    status: Literal["ok"] = "ok"
    environment: str
    default_backend: VectorBackend
    supported_modes: list[RAGMode]
    langsmith_tracing: bool
