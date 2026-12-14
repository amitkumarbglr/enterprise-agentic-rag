"""Corrective RAG (CRAG) orchestrated as a stateful LangGraph StateGraph."""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from rag_pipeline.chains.standard_rag import (
    GROUNDED_RAG_PROMPT,
    INSUFFICIENT_CONTEXT_ANSWER,
    format_context,
)
from rag_pipeline.graphs.state import CRAGState
from rag_pipeline.schemas import DocumentGrade, QueryRewrite
from rag_pipeline.vectorstores import VectorStoreAdapter

GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a strict relevance grader evaluating whether a retrieved enterprise "
                "document chunk helps answer the user's question. "
                "Return binary_score='yes' if the chunk contains keywords, policies, metrics, "
                "or architecture details relevant to the question; otherwise return 'no'."
            ),
        ),
        (
            "human",
            "User Question: {question}\n\nRetrieved Document Chunk:\n{document}",
        ),
    ]
)

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You rewrite enterprise search queries to improve vector and keyword recall. "
                "Preserve technical terms, acronyms, SLA metrics, and security policy names "
                "while clarifying intent."
            ),
        ),
        (
            "human",
            (
                "Original Question: {question}\n"
                "Previous Search Query: {active_query}\n"
                "Rewrite this query to retrieve more relevant enterprise documentation."
            ),
        ),
    ]
)


def build_crag_graph(
    *,
    llm: BaseChatModel,
    store: VectorStoreAdapter,
    min_relevant_docs: int = 1,
    max_retries: int = 2,
    rrf_k: int = 60,
) -> Any:
    """Compile the Corrective RAG StateGraph with retrieve -> grade -> rewrite -> generate loop."""
    grader_chain = GRADE_PROMPT | llm.with_structured_output(DocumentGrade)
    rewriter_chain = REWRITE_PROMPT | llm.with_structured_output(QueryRewrite)
    generator_chain = GROUNDED_RAG_PROMPT | llm | StrOutputParser()

    def retrieve(state: CRAGState) -> CRAGState:
        query = state.get("active_query") or state["question"]
        tenant_id = state["tenant_id"]
        top_k = state.get("top_k", 4)
        docs = store.hybrid_search(query=query, tenant_id=tenant_id, top_k=top_k, rrf_k=rrf_k)
        steps = [*state.get("execution_steps", []), "retrieve"]
        return {
            "active_query": query,
            "documents": docs,
            "execution_steps": steps,
        }

    def grade_documents(state: CRAGState) -> CRAGState:
        question = state["question"]
        docs = state.get("documents", [])
        relevant: list[Document] = []
        for doc in docs:
            grade = grader_chain.invoke(
                {"question": question, "document": doc.page_content},
            )
            if isinstance(grade, DocumentGrade) and grade.binary_score == "yes":
                relevant.append(doc)
        steps = [*state.get("execution_steps", []), "grade_documents"]
        return {
            "filtered_documents": relevant,
            "execution_steps": steps,
        }

    def rewrite_query(state: CRAGState) -> CRAGState:
        current_query = state.get("active_query") or state["question"]
        rewrite = rewriter_chain.invoke(
            {"question": state["question"], "active_query": current_query},
        )
        new_query = (
            rewrite.rewritten_query.strip()
            if isinstance(rewrite, QueryRewrite) and rewrite.rewritten_query.strip()
            else f"{state['question']} enterprise architecture policy details"
        )
        retries = state.get("retry_count", 0) + 1
        history = [*state.get("rewritten_queries", []), new_query]
        steps = [*state.get("execution_steps", []), "rewrite_query"]
        return {
            "active_query": new_query,
            "retry_count": retries,
            "rewritten_queries": history,
            "execution_steps": steps,
        }

    def generate(state: CRAGState) -> CRAGState:
        filtered = state.get("filtered_documents", [])
        steps = [*state.get("execution_steps", []), "generate"]
        if not filtered:
            return {
                "generation": INSUFFICIENT_CONTEXT_ANSWER,
                "execution_steps": steps,
            }
        context = format_context(filtered)
        answer = generator_chain.invoke(
            {"context": context, "question": state["question"]},
        )
        return {
            "generation": answer,
            "execution_steps": steps,
        }

    def decide_after_grading(state: CRAGState) -> Literal["rewrite_query", "generate"]:
        filtered = state.get("filtered_documents", [])
        retries = state.get("retry_count", 0)
        if len(filtered) < min_relevant_docs and retries < max_retries:
            return "rewrite_query"
        return "generate"

    graph = StateGraph(CRAGState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade_documents", grade_documents)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("generate", generate)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents",
        decide_after_grading,
        {
            "rewrite_query": "rewrite_query",
            "generate": "generate",
        },
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate", END)

    return graph.compile()
