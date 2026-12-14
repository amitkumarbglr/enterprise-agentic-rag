"""Offline unit tests for dual vector backend routing and strict multi-tenant isolation."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from rag_pipeline.config import Settings
from rag_pipeline.vectorstores import (
    PineconeServerlessAdapter,
    VectorStoreFactory,
)
from tests.conftest import DeterministicHashEmbeddings


def test_factory_switches_between_pgvector_and_pinecone(
    offline_store_factory: VectorStoreFactory,
) -> None:
    pg_store = offline_store_factory.get_store("pgvector")
    pc_store = offline_store_factory.get_store("pinecone")

    assert pg_store.backend_name == "pgvector"
    assert pc_store.backend_name == "pinecone"
    assert pg_store is not pc_store


def test_strict_multi_tenant_isolation_across_dense_lexical_and_hybrid(
    offline_store_factory: VectorStoreFactory,
) -> None:
    for backend in ("pgvector", "pinecone"):
        store = offline_store_factory.get_store(backend)  # type: ignore[arg-type]
        store.add_documents(
            [
                Document(
                    page_content="Tenant Alpha confidential encryption rotation is 30 days.",
                    metadata={"source": "alpha_secret.md", "chunk_id": "alpha-1", "chunk_index": 0},
                )
            ],
            tenant_id="tenant-alpha",
        )
        store.add_documents(
            [
                Document(
                    page_content="Tenant Beta public onboarding SLA is 24 hours.",
                    metadata={"source": "beta_sla.md", "chunk_id": "beta-1", "chunk_index": 0},
                )
            ],
            tenant_id="tenant-beta",
        )

        alpha_dense = store.dense_search("confidential encryption rotation", "tenant-alpha", top_k=4)
        beta_dense = store.dense_search("confidential encryption rotation", "tenant-beta", top_k=4)
        beta_hybrid = store.hybrid_search("confidential encryption rotation", "tenant-beta", top_k=4)

        assert all(doc.metadata["tenant_id"] == "tenant-alpha" for doc in alpha_dense)
        assert all(doc.metadata["tenant_id"] == "tenant-beta" for doc in beta_dense)
        assert all(doc.metadata["tenant_id"] == "tenant-beta" for doc in beta_hybrid)
        assert all("Alpha" not in doc.page_content for doc in beta_hybrid)


def test_pinecone_adapter_requires_api_key(
    offline_embeddings: DeterministicHashEmbeddings,
) -> None:
    settings = Settings(PINECONE_API_KEY="", LANGCHAIN_TRACING_V2=False)
    with pytest.raises(ValueError, match="PINECONE_API_KEY must be set"):
        PineconeServerlessAdapter(settings=settings, embeddings=offline_embeddings)
