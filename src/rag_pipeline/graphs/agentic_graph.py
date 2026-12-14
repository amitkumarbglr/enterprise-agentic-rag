"""Self-Reflective Agentic RAG orchestrated via LangGraph with MemorySaver checkpointing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from rag_pipeline.chains.standard_rag import INSUFFICIENT_CONTEXT_ANSWER, format_context
from rag_pipeline.graphs.state import AgenticState
from rag_pipeline.schemas import (
    QueryRewrite,
    ReflectionGrade,
    RouteDecision,
    RouteTarget,
    SubQueryPlan,
)
from rag_pipeline.vectorstores import VectorStoreAdapter, compute_doc_key

ROUTE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are an enterprise RAG router. Classify the user's request into one of:\n"
                "- 'direct_answer': greetings, pleasantries, or meta questions about capabilities.\n"
                "- 'decompose_subqueries': complex multi-hop questions spanning multiple policies, "
                "systems, or SLAs that benefit from parallel sub-queries.\n"
                "- 'vectorstore_retrieval': focused enterprise knowledge questions."
            ),
        ),
        ("human", "Conversation History:\n{history}\n\nCurrent Question: {question}"),
    ]
)

DECOMPOSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "Decompose a complex multi-hop enterprise question into 2 to 3 focused, "
                "self-contained sub-queries suitable for parallel vector + lexical retrieval."
            ),
        ),
        ("human", "Complex Question: {question}"),
    ]
)

DIRECT_ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are an enterprise AI architecture assistant. Respond politely and concisely "
                "to greetings or meta questions about how you help search enterprise documentation."
            ),
        ),
        ("human", "{question}"),
    ]
)

AGENTIC_GENERATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a strictly grounded enterprise AI assistant. Synthesize an accurate "
                "answer using ONLY the retrieved context below. Cite every factual claim inline "
                "using [filename.md]. If a previous reflection critique is provided, address it "
                "fully and remove any unsupported statement. If the context cannot answer the "
                "question, clearly state that insufficient enterprise context is available."
            ),
        ),
        (
            "human",
            (
                "Conversation History:\n{history}\n\n"
                "Retrieved Context:\n{context}\n\n"
                "Reflection Critique (if regenerating): {critique}\n\n"
                "Question: {question}"
            ),
        ),
    ]
)

REFLECT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a Self-RAG verification auditor. Evaluate the draft answer on two axes:\n"
                "1. is_grounded ('yes'|'no'): Is EVERY factual claim strictly supported by the "
                "retrieved context (no hallucinated numbers, policies, or sources)?\n"
                "2. is_useful ('yes'|'no'): Does the draft answer directly address the user's "
                "question (or appropriately state insufficiency if context truly lacks the info)?\n"
                "Provide concise actionable critique whenever either check is 'no'."
            ),
        ),
        (
            "human",
            (
                "Question: {question}\n\n"
                "Retrieved Context:\n{context}\n\n"
                "Draft Answer:\n{generation}"
            ),
        ),
    ]
)

AGENTIC_REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "Rewrite the search query using the reflection critique to recover missing "
                "enterprise facts, SLA numbers, or policy details."
            ),
        ),
        (
            "human",
            (
                "Original Question: {question}\n"
                "Previous Query: {active_query}\n"
                "Reflection Critique: {critique}"
            ),
        ),
    ]
)


def _format_history(history: list[dict[str, str]]) -> str:
    if not history:
        return "None"
    recent = history[-4:]
    return "\n".join(f"User: {turn['question']}\nAssistant: {turn['answer']}" for turn in recent)


def build_agentic_graph(
    *,
    llm: BaseChatModel,
    store: VectorStoreAdapter,
    checkpointer: MemorySaver | None = None,
    max_reflections: int = 2,
    rrf_k: int = 60,
) -> Any:
    """Compile the Self-Reflective Agentic RAG StateGraph with MemorySaver checkpointing."""
    router_chain = ROUTE_PROMPT | llm.with_structured_output(RouteDecision)
    decompose_chain = DECOMPOSE_PROMPT | llm.with_structured_output(SubQueryPlan)
    direct_chain = DIRECT_ANSWER_PROMPT | llm | StrOutputParser()
    generate_chain = AGENTIC_GENERATE_PROMPT | llm | StrOutputParser()
    reflect_chain = REFLECT_PROMPT | llm.with_structured_output(ReflectionGrade)
    rewrite_chain = AGENTIC_REWRITE_PROMPT | llm.with_structured_output(QueryRewrite)

    def route_query(state: AgenticState) -> AgenticState:
        history_text = _format_history(state.get("conversation_history", []))
        decision = router_chain.invoke(
            {"question": state["question"], "history": history_text},
        )
        chosen_route: RouteTarget = (
            decision.route if isinstance(decision, RouteDecision) else "vectorstore_retrieval"
        )
        steps = [*state.get("execution_steps", []), f"route_query:{chosen_route}"]
        return {
            "route": chosen_route,
            "active_query": state["question"],
            "subqueries": [state["question"]],
            "reflection_count": 0,
            "critique": "",
            "execution_steps": steps,
        }

    def decompose_subqueries(state: AgenticState) -> AgenticState:
        plan = decompose_chain.invoke({"question": state["question"]})
        subqueries = (
            [q.strip() for q in plan.subqueries if q.strip()]
            if isinstance(plan, SubQueryPlan) and plan.subqueries
            else [state["question"]]
        )
        steps = [*state.get("execution_steps", []), "decompose_subqueries"]
        return {
            "subqueries": subqueries,
            "execution_steps": steps,
        }

    def direct_answer(state: AgenticState) -> AgenticState:
        answer = direct_chain.invoke({"question": state["question"]})
        history = [
            *state.get("conversation_history", []),
            {"question": state["question"], "answer": answer},
        ]
        steps = [*state.get("execution_steps", []), "direct_answer"]
        return {
            "documents": [],
            "generation": answer,
            "is_grounded": True,
            "is_useful": True,
            "conversation_history": history,
            "execution_steps": steps,
        }

    def retrieve(state: AgenticState) -> AgenticState:
        tenant_id = state["tenant_id"]
        top_k = state.get("top_k", 4)
        queries = state.get("subqueries") or [state.get("active_query") or state["question"]]

        def _run_single(q: str) -> list[Document]:
            return store.hybrid_search(query=q, tenant_id=tenant_id, top_k=top_k, rrf_k=rrf_k)

        deduped: dict[str, Document] = {}
        if len(queries) > 1:
            with ThreadPoolExecutor(max_workers=min(len(queries), 4)) as executor:
                for batch in executor.map(_run_single, queries):
                    for doc in batch:
                        deduped.setdefault(compute_doc_key(doc), doc)
        else:
            for doc in _run_single(queries[0]):
                deduped.setdefault(compute_doc_key(doc), doc)

        merged_docs = list(deduped.values())[: max(top_k, len(queries) * 2)]
        steps = [*state.get("execution_steps", []), "retrieve"]
        return {
            "documents": merged_docs,
            "execution_steps": steps,
        }

    def generate(state: AgenticState) -> AgenticState:
        docs = state.get("documents", [])
        steps = [*state.get("execution_steps", []), "generate"]
        if not docs:
            answer = INSUFFICIENT_CONTEXT_ANSWER
        else:
            history_text = _format_history(state.get("conversation_history", []))
            answer = generate_chain.invoke(
                {
                    "history": history_text,
                    "context": format_context(docs),
                    "critique": state.get("critique") or "None",
                    "question": state["question"],
                }
            )
        return {
            "generation": answer,
            "execution_steps": steps,
        }

    def reflect_and_verify(state: AgenticState) -> AgenticState:
        docs = state.get("documents", [])
        generation = state.get("generation", "")
        reflection_count = state.get("reflection_count", 0) + 1
        steps = [*state.get("execution_steps", []), "reflect_and_verify"]

        verdict = reflect_chain.invoke(
            {
                "question": state["question"],
                "context": format_context(docs),
                "generation": generation,
            }
        )
        is_grounded = isinstance(verdict, ReflectionGrade) and verdict.is_grounded == "yes"
        is_useful = isinstance(verdict, ReflectionGrade) and verdict.is_useful == "yes"
        critique = verdict.critique if isinstance(verdict, ReflectionGrade) else ""

        updated_history = state.get("conversation_history", [])
        if (is_grounded and is_useful) or reflection_count >= max_reflections:
            updated_history = [
                *updated_history,
                {"question": state["question"], "answer": generation},
            ]

        return {
            "reflection_count": reflection_count,
            "is_grounded": is_grounded,
            "is_useful": is_useful,
            "critique": critique,
            "conversation_history": updated_history,
            "execution_steps": steps,
        }

    def rewrite_query(state: AgenticState) -> AgenticState:
        rewrite = rewrite_chain.invoke(
            {
                "question": state["question"],
                "active_query": state.get("active_query") or state["question"],
                "critique": state.get("critique") or "Retrieve missing grounded details.",
            }
        )
        new_query = (
            rewrite.rewritten_query.strip()
            if isinstance(rewrite, QueryRewrite) and rewrite.rewritten_query.strip()
            else f"{state['question']} {state.get('critique', '')}".strip()
        )
        steps = [*state.get("execution_steps", []), "rewrite_query"]
        return {
            "active_query": new_query,
            "subqueries": [new_query],
            "execution_steps": steps,
        }

    def route_after_classification(
        state: AgenticState,
    ) -> Literal["direct_answer", "decompose_subqueries", "retrieve"]:
        route = state.get("route", "vectorstore_retrieval")
        if route == "direct_answer":
            return "direct_answer"
        if route == "decompose_subqueries":
            return "decompose_subqueries"
        return "retrieve"

    def route_after_reflection(
        state: AgenticState,
    ) -> Literal["generate", "rewrite_query", "__end__"]:
        is_grounded = state.get("is_grounded", False)
        is_useful = state.get("is_useful", False)
        reflection_count = state.get("reflection_count", 0)

        if (is_grounded and is_useful) or reflection_count >= max_reflections:
            return "__end__"
        if not is_grounded:
            return "generate"
        return "rewrite_query"

    graph = StateGraph(AgenticState)
    graph.add_node("route_query", route_query)
    graph.add_node("decompose_subqueries", decompose_subqueries)
    graph.add_node("direct_answer", direct_answer)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("reflect_and_verify", reflect_and_verify)
    graph.add_node("rewrite_query", rewrite_query)

    graph.add_edge(START, "route_query")
    graph.add_conditional_edges(
        "route_query",
        route_after_classification,
        {
            "direct_answer": "direct_answer",
            "decompose_subqueries": "decompose_subqueries",
            "retrieve": "retrieve",
        },
    )
    graph.add_edge("direct_answer", END)
    graph.add_edge("decompose_subqueries", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "reflect_and_verify")
    graph.add_conditional_edges(
        "reflect_and_verify",
        route_after_reflection,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "__end__": END,
        },
    )
    graph.add_edge("rewrite_query", "retrieve")

    memory = checkpointer if checkpointer is not None else MemorySaver()
    return graph.compile(checkpointer=memory)
