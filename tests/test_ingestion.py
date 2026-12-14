"""Offline unit tests for document loading, 800/120 chunking, and tenant metadata tagging."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_pipeline.config import Settings
from rag_pipeline.ingestion import (
    DocumentIngestor,
    load_documents_from_path,
    split_and_tag_documents,
)
from rag_pipeline.vectorstores import VectorStoreFactory
from tests.conftest import SAMPLE_DOCS_DIR


def test_load_sample_markdown_documents() -> None:
    docs = load_documents_from_path(SAMPLE_DOCS_DIR)
    sources = {doc.metadata["source"] for doc in docs}
    assert sources == {
        "architecture_overview.md",
        "security_policy.md",
        "sla_and_runbook.md",
    }
    assert all(doc.page_content for doc in docs)


def test_split_and_tag_enforces_chunk_bounds_and_tenant_metadata() -> None:
    raw_docs = load_documents_from_path(SAMPLE_DOCS_DIR)
    chunks = split_and_tag_documents(
        documents=raw_docs,
        tenant_id="tenant-alpha",
        chunk_size=800,
        chunk_overlap=120,
    )
    assert len(chunks) >= len(raw_docs)
    seen_ids: set[str] = set()
    for chunk in chunks:
        assert len(chunk.page_content) <= 800
        assert chunk.metadata["tenant_id"] == "tenant-alpha"
        assert chunk.metadata["source"] in {
            "architecture_overview.md",
            "security_policy.md",
            "sla_and_runbook.md",
        }
        assert chunk.metadata["chunk_id"].startswith("tenant-alpha-")
        seen_ids.add(chunk.metadata["chunk_id"])
    assert len(seen_ids) == len(chunks)


def test_ingest_txt_file_and_reject_unsupported_extension(
    tmp_path: Path,
    offline_settings: Settings,
    offline_store_factory: VectorStoreFactory,
) -> None:
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Enterprise vector failover requires PgVector and Pinecone.", encoding="utf-8")

    ingestor = DocumentIngestor(settings=offline_settings, store_factory=offline_store_factory)
    result = ingestor.ingest_path(
        source_path=txt_file,
        tenant_id="tenant-beta",
        backend="pinecone",
    )
    assert result.backend == "pinecone"
    assert result.tenant_id == "tenant-beta"
    assert result.documents_loaded == 1
    assert result.chunks_indexed >= 1
    assert result.sources == ["notes.txt"]

    bad_file = tmp_path / "binary.exe"
    bad_file.write_bytes(b"010101")
    with pytest.raises(ValueError, match="Unsupported file extension"):
        load_documents_from_path(bad_file)


def test_load_missing_path_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_documents_from_path(tmp_path / "does_not_exist.md")
