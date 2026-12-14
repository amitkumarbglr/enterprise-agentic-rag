"""Unified RAG service dispatcher with LangSmith @traceable observability and feedback."""

from __future__ import annotations

import uuid
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langsmith import Client, traceable
from langsmith.run_helpers import get_current_run_tree

from rag_pipeline.chains.standard_rag import StandardRAGChain, documents_to_citations
from rag_pipeline.config import Settings, get_settings
from rag_pipeline.graphs.agentic_graph import build_agentic_graph
from rag_pipeline.graphs.crag_graph import build_crag_graph
from rag_pipeline.ingestion import DocumentIngestor
from rag_pipeline.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    RAGMode,
    VectorBackend,
)
from rag_pipeline.vectorstores import VectorStoreFactory


def build_runnable_config(
    *,
    settings: Settings,
    backend: VectorBackend,
    rag_mode: RAGMode,
    tenant_id: str,
    thread_id: str | None,
    top_k: int,
) -> RunnableConfig:
    """Create standardized LangSmith tags and metadata for every LangChain/LangGraph call."""
    config: RunnableConfig = {
        "tags": [
            f"backend:{backend}",
            f"mode:{rag_mode}",
            f"env:{settings.app_env}",
        ],
        "metadata": {
            "tenant_id": tenant_id,
            "thread_id": thread_id or "stateless",
            "top_k": top_k,
            "backend": backend,
            "rag_mode": rag_mode,
        },
        "configurable": {
            "thread_id": thread_id or f"{tenant_id}-{uuid.uuid4().hex[:8]}",
        },
    }
    return config


class EnterpriseRAGService:
    """Facade orchestrating ingestion, all four RAG modes, LangSmith tracing, and feedback."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm: BaseChatModel | None = None,
        store_factory: VectorStoreFactory | None = None,
        langsmith_client: Client | None = None,
        checkpointer: MemorySaver | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.configure_langsmith_env()
        self._llm = llm
        self._store_factory = store_factory or VectorStoreFactory(settings=self.settings)
        self._langsmith_client = langsmith_client
        self._checkpointer = checkpointer or MemorySaver()
        self._ingestor = DocumentIngestor(
            settings=self.settings,
            store_factory=self._store_factory,
        )
        self._crag_graphs: dict[VectorBackend, Any] = {}
        self._agentic_graphs: dict[VectorBackend, Any] = {}

    def _get_llm(self) -> BaseChatModel:
        if self._llm is None:
            self._llm = ChatOpenAI(
                model=self.settings.openai_chat_model,
                temperature=self.settings.llm_temperature,
                api_key=self.settings.resolved_llm_api_key or None,
                base_url=self.settings.openai_base_url or None,
            )
        return self._llm

    def _get_langsmith_client(self) -> Client:
        if self._langsmith_client is None:
            self._langsmith_client = Client()
        return self._langsmith_client

    def _get_crag_graph(self, backend: VectorBackend) -> Any:
        if backend not in self._crag_graphs:
            self._crag_graphs[backend] = build_crag_graph(
                llm=self._get_llm(),
                store=self._store_factory.get_store(backend),
                min_relevant_docs=self.settings.crag_min_relevant_docs,
                max_retries=self.settings.crag_max_retries,
                rrf_k=self.settings.rrf_k,
            )
        return self._crag_graphs[backend]

    def _get_agentic_graph(self, backend: VectorBackend) -> Any:
        if backend not in self._agentic_graphs:
            self._agentic_graphs[backend] = build_agentic_graph(
                llm=self._get_llm(),
                store=self._store_factory.get_store(backend),
                checkpointer=self._checkpointer,
                max_reflections=self.settings.agentic_max_reflections,
                rrf_k=self.settings.rrf_k,
            )
        return self._agentic_graphs[backend]

    def ingest(self, request: IngestRequest) -> IngestResponse:
        """Ingest local enterprise documents into the chosen vector store backend."""
        return self._ingestor.ingest_path(
            source_path=request.source_path,
            tenant_id=request.tenant_id,
            backend=request.backend,
        )

    def render_mermaid(self, mode: RAGMode, backend: VectorBackend | None = None) -> str:
        """Return Mermaid state transition diagram for CRAG or Agentic LangGraphs."""
        selected_backend: VectorBackend = backend or self.settings.vector_store
        if mode == "crag":
            return str(self._get_crag_graph(selected_backend).get_graph().draw_mermaid())
        if mode == "agentic":
            return str(self._get_agentic_graph(selected_backend).get_graph().draw_mermaid())
        raise ValueError("Mermaid graph rendering is supported for 'crag' and 'agentic' modes.")

    @traceable(name="enterprise_rag_run")
    def _execute_traced_query(
        self,
        *,
        query: str,
        rag_mode: RAGMode,
        backend: VectorBackend,
        tenant_id: str,
        thread_id: str | None,
        top_k: int,
    ) -> QueryResponse:
        runnable_config = build_runnable_config(
            settings=self.settings,
            backend=backend,
            rag_mode=rag_mode,
            tenant_id=tenant_id,
            thread_id=thread_id,
            top_k=top_k,
        )

        run_tree = get_current_run_tree()
        run_id = str(run_tree.id) if run_tree is not None else str(uuid.uuid4())

        store = self._store_factory.get_store(backend)
        llm = self._get_llm()

        if rag_mode in ("standard", "hybrid"):
            chain = StandardRAGChain(llm=llm, rrf_k=self.settings.rrf_k)
            output = chain.invoke(
                question=query,
                store=store,
                tenant_id=tenant_id,
                top_k=top_k,
                hybrid=(rag_mode == "hybrid"),
                config=runnable_config,
            )
            return QueryResponse(
                answer=str(output["answer"]),
                rag_mode=rag_mode,
                backend=backend,
                tenant_id=tenant_id,
                thread_id=thread_id,
                run_id=run_id,
                citations=output["citations"],
                trace_metadata={
                    **output["trace_metadata"],
                    "tags": runnable_config.get("tags", []),
                },
            )

        if rag_mode == "crag":
            crag_graph = self._get_crag_graph(backend)
            state = crag_graph.invoke(
                {
                    "question": query,
                    "active_query": query,
                    "tenant_id": tenant_id,
                    "top_k": top_k,
                    "retry_count": 0,
                    "rewritten_queries": [],
                    "execution_steps": [],
                },
                config=runnable_config,
            )
            docs: list[Document] = state.get("filtered_documents") or []
            return QueryResponse(
                answer=str(state.get("generation", "")),
                rag_mode=rag_mode,
                backend=backend,
                tenant_id=tenant_id,
                thread_id=thread_id,
                run_id=run_id,
                citations=documents_to_citations(docs),
                trace_metadata={
                    "retry_count": state.get("retry_count", 0),
                    "rewritten_queries": state.get("rewritten_queries", []),
                    "relevant_docs_count": len(docs),
                    "steps": state.get("execution_steps", []),
                    "tags": runnable_config.get("tags", []),
                },
            )

        if rag_mode == "agentic":
            agentic_graph = self._get_agentic_graph(backend)
            effective_thread = thread_id or f"{tenant_id}-{uuid.uuid4().hex[:8]}"
            runnable_config["configurable"] = {"thread_id": effective_thread}
            state = agentic_graph.invoke(
                {
                    "question": query,
                    "tenant_id": tenant_id,
                    "top_k": top_k,
                    "execution_steps": [],
                },
                config=runnable_config,
            )
            docs = state.get("documents") or []
            return QueryResponse(
                answer=str(state.get("generation", "")),
                rag_mode=rag_mode,
                backend=backend,
                tenant_id=tenant_id,
                thread_id=effective_thread,
                run_id=run_id,
                citations=documents_to_citations(docs),
                trace_metadata={
                    "route": state.get("route", "vectorstore_retrieval"),
                    "subqueries": state.get("subqueries", []),
                    "reflection_count": state.get("reflection_count", 0),
                    "is_grounded": state.get("is_grounded", True),
                    "is_useful": state.get("is_useful", True),
                    "critique": state.get("critique", ""),
                    "steps": state.get("execution_steps", []),
                    "tags": runnable_config.get("tags", []),
                },
            )

        raise ValueError(f"Unsupported rag_mode: {rag_mode}")

    def query(self, request: QueryRequest) -> QueryResponse:
        """Execute a unified traced RAG query across any supported mode and backend."""
        selected_backend: VectorBackend = request.backend or self.settings.vector_store
        return self._execute_traced_query(
            query=request.query,
            rag_mode=request.rag_mode,
            backend=selected_backend,
            tenant_id=request.tenant_id,
            thread_id=request.thread_id,
            top_k=request.top_k,
        )

    def record_feedback(self, request: FeedbackRequest) -> FeedbackResponse:
        """Log thumbs-up/down user feedback directly to LangSmith by run_id."""
        client = self._get_langsmith_client()
        client.create_feedback(
            run_id=request.run_id,
            key=request.key,
            score=request.score,
            comment=request.comment,
        )
        return FeedbackResponse(
            run_id=request.run_id,
            key=request.key,
            score=request.score,
        )
