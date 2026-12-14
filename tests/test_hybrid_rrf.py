"""Offline unit tests for Reciprocal Rank Fusion (RRF k=60) and Hybrid lexical recall."""

from __future__ import annotations

from langchain_core.documents import Document

from rag_pipeline.vectorstores import (
    InMemoryVectorStoreAdapter,
    bm25_rank_documents,
    reciprocal_rank_fusion,
)
from tests.conftest import DeterministicHashEmbeddings


def test_reciprocal_rank_fusion_exact_scores_and_consensus_boost() -> None:
    doc_a = Document(page_content="Chunk A", metadata={"chunk_id": "c-a", "source": "a.md"})
    doc_b = Document(page_content="Chunk B", metadata={"chunk_id": "c-b", "source": "b.md"})
    doc_c = Document(page_content="Chunk C", metadata={"chunk_id": "c-c", "source": "c.md"})

    # doc_b appears at rank 2 in dense and rank 1 in lexical -> highest combined RRF score.
    dense_list = [doc_a, doc_b]
    lexical_list = [doc_b, doc_c]

    fused = reciprocal_rank_fusion([dense_list, lexical_list], k=60, top_k=3)

    assert [doc.metadata["chunk_id"] for doc in fused] == ["c-b", "c-a", "c-c"]
    expected_b = round(1.0 / 62.0 + 1.0 / 61.0, 6)
    expected_a = round(1.0 / 61.0, 6)
    assert fused[0].metadata["rrf_score"] == expected_b
    assert fused[1].metadata["rrf_score"] == expected_a
    assert fused[0].metadata["retrieval_strategy"] == "hybrid_rrf"


def test_hybrid_search_recovers_exact_error_code_via_bm25_and_rrf(
    offline_embeddings: DeterministicHashEmbeddings,
) -> None:
    store = InMemoryVectorStoreAdapter(embeddings=offline_embeddings, backend_name="pgvector")
    store.add_documents(
        [
            Document(
                page_content="General overview of microservices and Envoy TLS ingress.",
                metadata={"chunk_id": "c-1", "source": "architecture_overview.md"},
            ),
            Document(
                page_content=(
                    "ERR-VEC-429 triggers when PgVector pool exceeds 85% or Pinecone returns 429."
                ),
                metadata={"chunk_id": "c-2", "source": "sla_and_runbook.md"},
            ),
            Document(
                page_content="Audit logs are stored for 365 days in immutable WORM S3 buckets.",
                metadata={"chunk_id": "c-3", "source": "security_policy.md"},
            ),
        ],
        tenant_id="acme-corp",
    )

    lexical_hits = bm25_rank_documents(
        query="ERR-VEC-429 remediation",
        candidates=store.dense_search("ERR-VEC-429", "acme-corp", top_k=3),
        top_k=2,
    )
    assert lexical_hits[0].metadata["chunk_id"] == "c-2"

    hybrid_hits = store.hybrid_search("ERR-VEC-429", tenant_id="acme-corp", top_k=2, rrf_k=60)
    assert hybrid_hits[0].metadata["chunk_id"] == "c-2"
    assert "rrf_score" in hybrid_hits[0].metadata
