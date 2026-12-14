"""Offline LangGraph tests exercising conditional edges for CRAG and Agentic Self-RAG."""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langgraph.checkpoint.memory import MemorySaver

from rag_pipeline.chains.standard_rag import INSUFFICIENT_CONTEXT_ANSWER
from rag_pipeline.graphs.agentic_graph import build_agentic_graph
from rag_pipeline.graphs.crag_graph import build_crag_graph
from rag_pipeline.schemas import (
    DocumentGrade,
    QueryRewrite,
    ReflectionGrade,
    RouteDecision,
    SubQueryPlan,
)
from rag_pipeline.vectorstores import InMemoryVectorStoreAdapter
from tests.conftest import DeterministicHashEmbeddings, ScriptedChatModel


def _seeded_store() -> InMemoryVectorStoreAdapter:
    store = InMemoryVectorStoreAdapter(
        embeddings=DeterministicHashEmbeddings(dimensions=64),
        backend_name="pgvector",
    )
    store.add_documents(
        [
            Document(
                page_content=(
                    "Tier-1 Mission Critical has 99.95% availability, 15 minutes RPO, "
                    "and 30 minutes RTO."
                ),
                metadata={"source": "sla_and_runbook.md", "chunk_id": "sla-1", "chunk_index": 0},
            ),
            Document(
                page_content=(
                    "SEC-AUD-03 mandates crag or agentic mode for regulated healthcare tenants."
                ),
                metadata={"source": "security_policy.md", "chunk_id": "sec-1", "chunk_index": 0},
            ),
            Document(
                page_content=(
                    "ERR-LLM-504 remediation: cap AGENTIC_MAX_REFLECTIONS=1 if Tier-1 P95 breaches."
                ),
                metadata={"source": "sla_and_runbook.md", "chunk_id": "sla-2", "chunk_index": 1},
            ),
        ],
        tenant_id="acme-corp",
    )
    return store


def test_crag_triggers_rewrite_loop_then_generates_when_relevant() -> None:
    store = _seeded_store()
    grade_calls = {"count": 0}

    def grade_after_first_retry(_prompt: Any) -> DocumentGrade:
        grade_calls["count"] += 1
        # Fail grading on initial retrieval batch (3 docs), pass after rewrite_query loops back.
        if grade_calls["count"] <= 3:
            return DocumentGrade(binary_score="no", rationale="Initial query missed SLA metric.")
        return DocumentGrade(binary_score="yes", rationale="Rewritten query matched Tier-1 SLA.")

    llm = ScriptedChatModel(
        structured_handlers={
            DocumentGrade: grade_after_first_retry,
            QueryRewrite: lambda _: QueryRewrite(
                rewritten_query="Tier-1 Mission Critical RPO RTO availability",
                rationale="Focused SLA terms.",
            ),
        }
    )

    graph = build_crag_graph(llm=llm, store=store, min_relevant_docs=1, max_retries=2)
    result = graph.invoke(
        {
            "question": "What are our disaster recovery objectives?",
            "active_query": "What are our disaster recovery objectives?",
            "tenant_id": "acme-corp",
            "top_k": 3,
            "retry_count": 0,
            "rewritten_queries": [],
            "execution_steps": [],
        }
    )

    assert result["retry_count"] == 1
    assert "rewrite_query" in result["execution_steps"]
    assert result["execution_steps"][-1] == "generate"
    assert len(result["filtered_documents"]) >= 1
    assert "[sla_and_runbook.md]" in result["generation"]


def test_crag_returns_insufficient_context_when_retries_exhausted() -> None:
    store = _seeded_store()
    llm = ScriptedChatModel(
        structured_handlers={
            DocumentGrade: lambda _: DocumentGrade(binary_score="no", rationale="Out of domain."),
            QueryRewrite: lambda _: QueryRewrite(
                rewritten_query="meridian seat pricing yen",
                rationale="Retry attempt.",
            ),
        }
    )

    graph = build_crag_graph(llm=llm, store=store, min_relevant_docs=1, max_retries=2)
    result = graph.invoke(
        {
            "question": "What is the annual license price in Yen?",
            "active_query": "What is the annual license price in Yen?",
            "tenant_id": "acme-corp",
            "top_k": 3,
            "retry_count": 0,
            "rewritten_queries": [],
            "execution_steps": [],
        }
    )

    assert result["retry_count"] == 2
    assert result["filtered_documents"] == []
    assert result["generation"] == INSUFFICIENT_CONTEXT_ANSWER


def test_agentic_direct_answer_bypasses_retrieval() -> None:
    store = _seeded_store()
    llm = ScriptedChatModel(
        text_handler=lambda _: "Hello! Ask me about Meridian architecture, security, or SLAs."
    )
    graph = build_agentic_graph(llm=llm, store=store, checkpointer=MemorySaver())

    result = graph.invoke(
        {"question": "Hello there!", "tenant_id": "acme-corp", "top_k": 3, "execution_steps": []},
        config={"configurable": {"thread_id": "greeting-thread"}},
    )

    assert result["route"] == "direct_answer"
    assert result["documents"] == []
    assert result["execution_steps"] == ["route_query:direct_answer", "direct_answer"]


def test_agentic_multi_hop_decomposition_and_reflection_regeneration_with_memory() -> None:
    store = _seeded_store()
    reflection_calls = {"count": 0}
    generation_calls = {"count": 0}

    def scripted_generation(_messages: Any) -> str:
        generation_calls["count"] += 1
        if generation_calls["count"] == 1:
            return "Healthcare tenants can use any mode with unlimited retries."
        return (
            "Regulated healthcare tenants must use crag or agentic mode [security_policy.md] "
            "and cap AGENTIC_MAX_REFLECTIONS=1 during ERR-LLM-504 [sla_and_runbook.md]."
        )

    def scripted_reflection(_prompt: Any) -> ReflectionGrade:
        reflection_calls["count"] += 1
        if reflection_calls["count"] == 1:
            return ReflectionGrade(
                is_grounded="no",
                is_useful="no",
                critique="Remove unsupported claim; cite SEC-AUD-03 and ERR-LLM-504.",
            )
        return ReflectionGrade(is_grounded="yes", is_useful="yes", critique="")

    llm = ScriptedChatModel(
        text_handler=scripted_generation,
        structured_handlers={
            RouteDecision: lambda _: RouteDecision(
                route="decompose_subqueries",
                rationale="Multi-hop compliance + incident runbook question.",
            ),
            SubQueryPlan: lambda _: SubQueryPlan(
                subqueries=[
                    "SEC-AUD-03 regulated healthcare RAG mode",
                    "ERR-LLM-504 AGENTIC_MAX_REFLECTIONS",
                ]
            ),
            ReflectionGrade: scripted_reflection,
            QueryRewrite: lambda _: QueryRewrite(
                rewritten_query="SEC-AUD-03 ERR-LLM-504",
                rationale="Fallback rewrite.",
            ),
        },
    )

    memory = MemorySaver()
    graph = build_agentic_graph(llm=llm, store=store, checkpointer=memory, max_reflections=2)
    config = {"configurable": {"thread_id": "multi-turn-1"}}

    first_turn = graph.invoke(
        {
            "question": "For a healthcare tenant hitting ERR-LLM-504, what mode and cap apply?",
            "tenant_id": "acme-corp",
            "top_k": 3,
            "execution_steps": [],
        },
        config=config,
    )

    assert first_turn["route"] == "decompose_subqueries"
    assert "decompose_subqueries" in first_turn["execution_steps"]
    assert first_turn["reflection_count"] == 2
    assert first_turn["is_grounded"] is True
    assert first_turn["is_useful"] is True
    assert "[security_policy.md]" in first_turn["generation"]
    assert "[sla_and_runbook.md]" in first_turn["generation"]
    assert len(first_turn["conversation_history"]) == 1

    # Second turn on the same thread_id restores prior conversation_history via MemorySaver.
    second_turn = graph.invoke(
        {
            "question": "Summarize that policy again.",
            "tenant_id": "acme-corp",
            "top_k": 3,
            "execution_steps": [],
        },
        config=config,
    )
    assert len(second_turn["conversation_history"]) == 2
