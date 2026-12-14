"""LangChain LCEL implementation for Standard (Dense) and Hybrid (RRF) RAG."""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig, RunnableLambda

from rag_pipeline.schemas import Citation
from rag_pipeline.vectorstores import VectorStoreAdapter

INSUFFICIENT_CONTEXT_ANSWER = (
    "I do not have sufficient grounded information in the indexed enterprise documents "
    "for this tenant to answer your question accurately."
)

GROUNDED_RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are an enterprise AI architecture and compliance assistant. "
                "Answer the user's question strictly using ONLY the provided context chunks. "
                "Every factual claim MUST include an inline source citation formatted as "
                "[filename.md] matching the exact source metadata in the context. "
                "If the provided context does not contain the answer, respond concisely that "
                "there is insufficient grounded enterprise context and do not speculate."
            ),
        ),
        (
            "human",
            (
                "Context Chunks:\n{context}\n\n"
                "Question: {question}\n\n"
                "Provide a concise, well-structured grounded answer with inline [source] citations."
            ),
        ),
    ]
)


def format_context(documents: list[Document]) -> str:
    """Format retrieved Document chunks with explicit source filenames for grounded prompting."""
    if not documents:
        return "No relevant context documents were retrieved."
    sections: list[str] = []
    for idx, doc in enumerate(documents, start=1):
        source = str(doc.metadata.get("source", "unknown"))
        chunk_index = doc.metadata.get("chunk_index", 0)
        sections.append(
            f"[Document {idx} | Source: {source} | Chunk: {chunk_index}]\n{doc.page_content.strip()}"
        )
    return "\n\n---\n\n".join(sections)


def documents_to_citations(documents: list[Document]) -> list[Citation]:
    """Convert retrieved LangChain Documents into structured API Citation objects."""
    citations: list[Citation] = []
    for doc in documents:
        meta = doc.metadata
        raw_score = meta.get("rrf_score") or meta.get("dense_score") or meta.get("lexical_score")
        score = float(raw_score) if isinstance(raw_score, (int, float)) else None
        snippet = doc.page_content.strip().replace("\n", " ")
        if len(snippet) > 220:
            snippet = f"{snippet[:217]}..."
        citations.append(
            Citation(
                source=str(meta.get("source", "unknown")),
                chunk_id=str(meta.get("chunk_id", "unknown")),
                chunk_index=int(meta.get("chunk_index", 0)),
                tenant_id=str(meta.get("tenant_id", "unknown")),
                snippet=snippet,
                score=score,
            )
        )
    return citations


class StandardRAGChain:
    """LCEL chain supporting both dense-only Standard RAG and RRF Hybrid RAG."""

    def __init__(self, llm: BaseChatModel, rrf_k: int = 60) -> None:
        self._llm = llm
        self._rrf_k = rrf_k
        self._generation_chain = GROUNDED_RAG_PROMPT | self._llm | StrOutputParser()

    def invoke(
        self,
        *,
        question: str,
        store: VectorStoreAdapter,
        tenant_id: str,
        top_k: int = 4,
        hybrid: bool = False,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        """Run LCEL retrieval + grounded synthesis and return answer, docs, and metadata."""

        def _retrieve(payload: dict[str, Any]) -> dict[str, Any]:
            if hybrid:
                docs = store.hybrid_search(
                    query=payload["question"],
                    tenant_id=tenant_id,
                    top_k=top_k,
                    rrf_k=self._rrf_k,
                )
            else:
                docs = store.dense_search(
                    query=payload["question"],
                    tenant_id=tenant_id,
                    top_k=top_k,
                )
            return {
                "question": payload["question"],
                "documents": docs,
                "context": format_context(docs),
            }

        def _synthesize(payload: dict[str, Any]) -> dict[str, Any]:
            docs: list[Document] = payload["documents"]
            if not docs:
                answer = INSUFFICIENT_CONTEXT_ANSWER
            else:
                answer = self._generation_chain.invoke(
                    {"context": payload["context"], "question": payload["question"]},
                    config=config,
                )
            return {
                "answer": answer,
                "documents": docs,
                "citations": documents_to_citations(docs),
                "trace_metadata": {
                    "retrieval_strategy": "hybrid_rrf" if hybrid else "dense",
                    "retrieved_count": len(docs),
                    "rrf_k": self._rrf_k if hybrid else None,
                    "steps": ["retrieve_hybrid_rrf" if hybrid else "retrieve_dense", "generate"],
                },
            }

        pipeline = RunnableLambda(_retrieve) | RunnableLambda(_synthesize)
        result: dict[str, Any] = pipeline.invoke({"question": question}, config=config)
        return result
