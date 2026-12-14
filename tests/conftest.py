"""Shared offline fixtures: deterministic embeddings, structured mock LLM, and fake LangSmith."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, PrivateAttr

from rag_pipeline.config import Settings
from rag_pipeline.schemas import (
    DocumentGrade,
    QueryRewrite,
    ReflectionGrade,
    RouteDecision,
    SubQueryPlan,
)
from rag_pipeline.service import EnterpriseRAGService
from rag_pipeline.vectorstores import InMemoryVectorStoreAdapter, VectorStoreFactory, tokenize

SAMPLE_DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


class DeterministicHashEmbeddings(Embeddings):
    """Offline bag-of-words hashed embeddings preserving lexical/cosine similarity."""

    def __init__(self, dimensions: int = 64) -> None:
        self._dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dimensions
        tokens = tokenize(text)
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class ScriptedChatModel(BaseChatModel):
    """Offline BaseChatModel supporting both free-text generation and .with_structured_output()."""

    _structured_handlers: dict[type[BaseModel], Callable[[Any], BaseModel]] = PrivateAttr(
        default_factory=dict
    )
    _text_handler: Callable[[list[BaseMessage]], str] = PrivateAttr()

    def __init__(
        self,
        *,
        text_handler: Callable[[list[BaseMessage]], str] | None = None,
        structured_handlers: dict[type[BaseModel], Callable[[Any], BaseModel]] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._text_handler = text_handler or self._default_text_handler
        self._structured_handlers = structured_handlers or self._default_structured_handlers()

    @property
    def _llm_type(self) -> str:
        return "scripted-offline-chat-model"

    @staticmethod
    def _default_text_handler(messages: list[BaseMessage]) -> str:
        combined = "\n".join(str(m.content) for m in messages)
        if "ERR-VEC-429" in combined:
            return (
                "ERR-VEC-429 triggers when PgVector pool utilization exceeds 85% or Pinecone "
                "returns HTTP 429; scale HPA pods and failover if needed [sla_and_runbook.md]."
            )
        if "SEC-ISO-01" in combined or "tenant_id" in combined:
            return (
                "Multi-tenant isolation uses tenant_id JSONB/SQL filters in PgVector and "
                "per-tenant namespaces in Pinecone [security_policy.md]."
            )
        if "RPO" in combined or "Tier-1" in combined:
            return (
                "Tier-1 Mission Critical targets 99.95% availability, 15 minutes RPO, and "
                "30 minutes RTO [sla_and_runbook.md]."
            )
        return (
            "Meridian Cloud Platform splits documents into 800-character chunks with 120 overlap "
            "and uses text-embedding-3-small (1536 dims) [architecture_overview.md]."
        )

    @staticmethod
    def _default_structured_handlers() -> dict[type[BaseModel], Callable[[Any], BaseModel]]:
        def _grade_doc(prompt_value: Any) -> BaseModel:
            text = str(prompt_value).lower()
            is_match = any(
                keyword in text
                for keyword in (
                    "err-vec-429",
                    "sec-iso-01",
                    "rpo",
                    "tier-1",
                    "chunk",
                    "pgvector",
                    "pinecone",
                    "rrf",
                )
            )
            return DocumentGrade(
                binary_score="yes" if is_match else "no",
                rationale="Offline keyword relevance verification.",
            )

        def _rewrite(prompt_value: Any) -> BaseModel:
            return QueryRewrite(
                rewritten_query="Meridian Cloud Platform SLA RPO RTO security policy ERR-VEC-429",
                rationale="Expanded enterprise query terms.",
            )

        def _route(prompt_value: Any) -> BaseModel:
            text = str(prompt_value).lower()
            if "hello" in text or "hi there" in text:
                return RouteDecision(route="direct_answer", rationale="Greeting detected.")
            if "healthcare" in text and "err-llm-504" in text:
                return RouteDecision(
                    route="decompose_subqueries",
                    rationale="Cross-document multi-hop compliance and runbook query.",
                )
            return RouteDecision(
                route="vectorstore_retrieval",
                rationale="Standard enterprise retrieval query.",
            )

        def _decompose(prompt_value: Any) -> BaseModel:
            return SubQueryPlan(
                subqueries=[
                    "regulated healthcare tenant RAG mode security policy SEC-AUD-03",
                    "ERR-LLM-504 AGENTIC_MAX_REFLECTIONS Tier-1 P95 latency runbook",
                ]
            )

        def _reflect(prompt_value: Any) -> BaseModel:
            return ReflectionGrade(
                is_grounded="yes",
                is_useful="yes",
                critique="",
            )

        return {
            DocumentGrade: _grade_doc,
            QueryRewrite: _rewrite,
            RouteDecision: _route,
            SubQueryPlan: _decompose,
            ReflectionGrade: _reflect,
        }

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        content = self._text_handler(messages)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

    def with_structured_output(  # type: ignore[override]
        self,
        schema: type[BaseModel],
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        handler = self._structured_handlers[schema]
        return RunnableLambda(handler)


class FakeLangSmithClient:
    """In-memory mock of langsmith.Client capturing create_feedback calls."""

    def __init__(self) -> None:
        self.recorded_feedback: list[dict[str, Any]] = []

    def create_feedback(
        self,
        *,
        run_id: str,
        key: str,
        score: float,
        comment: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "run_id": run_id,
            "key": key,
            "score": score,
            "comment": comment,
        }
        self.recorded_feedback.append(payload)
        return payload


@pytest.fixture()
def offline_settings() -> Settings:
    return Settings(
        APP_ENV="dev",
        OPENAI_API_KEY="offline-test-key",
        PINECONE_API_KEY="offline-pinecone-key",
        VECTOR_STORE="pgvector",
        LANGCHAIN_TRACING_V2=False,
        CHUNK_SIZE=800,
        CHUNK_OVERLAP=120,
        CRAG_MIN_RELEVANT_DOCS=1,
        CRAG_MAX_RETRIES=2,
        AGENTIC_MAX_REFLECTIONS=2,
    )


@pytest.fixture()
def offline_embeddings() -> DeterministicHashEmbeddings:
    return DeterministicHashEmbeddings(dimensions=64)


@pytest.fixture()
def offline_store_factory(
    offline_settings: Settings,
    offline_embeddings: DeterministicHashEmbeddings,
) -> VectorStoreFactory:
    return VectorStoreFactory(
        settings=offline_settings,
        embeddings=offline_embeddings,
        overrides={
            "pgvector": InMemoryVectorStoreAdapter(
                embeddings=offline_embeddings,
                backend_name="pgvector",
            ),
            "pinecone": InMemoryVectorStoreAdapter(
                embeddings=offline_embeddings,
                backend_name="pinecone",
            ),
        },
    )


@pytest.fixture()
def fake_langsmith_client() -> FakeLangSmithClient:
    return FakeLangSmithClient()


@pytest.fixture()
def offline_rag_service(
    offline_settings: Settings,
    offline_store_factory: VectorStoreFactory,
    fake_langsmith_client: FakeLangSmithClient,
) -> EnterpriseRAGService:
    return EnterpriseRAGService(
        settings=offline_settings,
        llm=ScriptedChatModel(),
        store_factory=offline_store_factory,
        langsmith_client=fake_langsmith_client,  # type: ignore[arg-type]
    )
