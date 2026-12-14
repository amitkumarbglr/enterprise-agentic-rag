"""TypedDict state contracts for CRAG and Self-Reflective Agentic LangGraph workflows."""

from __future__ import annotations

from typing import TypedDict

from langchain_core.documents import Document

from rag_pipeline.schemas import RouteTarget


class CRAGState(TypedDict, total=False):
    """State passed between nodes in the Corrective RAG (CRAG) StateGraph."""

    question: str
    active_query: str
    tenant_id: str
    top_k: int
    documents: list[Document]
    filtered_documents: list[Document]
    generation: str
    retry_count: int
    rewritten_queries: list[str]
    execution_steps: list[str]


class AgenticState(TypedDict, total=False):
    """State passed between nodes in the Self-Reflective Agentic RAG StateGraph."""

    question: str
    active_query: str
    tenant_id: str
    top_k: int
    route: RouteTarget
    subqueries: list[str]
    documents: list[Document]
    generation: str
    reflection_count: int
    is_grounded: bool
    is_useful: bool
    critique: str
    conversation_history: list[dict[str, str]]
    execution_steps: list[str]
