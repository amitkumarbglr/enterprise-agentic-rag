"""Dual vector backend abstraction (PgVector + Pinecone Serverless) and Hybrid RRF."""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from rag_pipeline.config import Settings
from rag_pipeline.schemas import VectorBackend

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_\-\.]+")


def tokenize(text_value: str) -> list[str]:
    """Tokenize text into normalized alphanumeric terms for lexical/BM25 scoring."""
    return [tok.lower() for tok in TOKEN_PATTERN.findall(text_value) if len(tok) > 1]


def compute_doc_key(doc: Document) -> str:
    """Compute a stable deduplication key for a chunk document."""
    chunk_id = doc.metadata.get("chunk_id")
    if isinstance(chunk_id, str) and chunk_id:
        return chunk_id
    digest = hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest()[:16]
    source = str(doc.metadata.get("source", "unknown"))
    return f"{source}:{digest}"


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    k: int = 60,
    top_k: int = 4,
) -> list[Document]:
    """Merge multiple ranked document lists using Reciprocal Rank Fusion (RRF).

    Formula: RRF(d) = sum_{r in rankings} 1 / (k + rank_r(d))
    """
    scores: dict[str, float] = {}
    docs_by_key: dict[str, Document] = {}

    for ranking in ranked_lists:
        seen_in_list: set[str] = set()
        for rank_idx, doc in enumerate(ranking, start=1):
            key = compute_doc_key(doc)
            if key in seen_in_list:
                continue
            seen_in_list.add(key)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank_idx)
            if key not in docs_by_key:
                docs_by_key[key] = doc

    ordered_keys = sorted(scores.keys(), key=lambda item: scores[item], reverse=True)
    fused: list[Document] = []
    for key in ordered_keys[:top_k]:
        original = docs_by_key[key]
        merged_metadata = dict(original.metadata)
        merged_metadata["rrf_score"] = round(scores[key], 6)
        merged_metadata["retrieval_strategy"] = "hybrid_rrf"
        fused.append(Document(page_content=original.page_content, metadata=merged_metadata))
    return fused


def bm25_rank_documents(
    query: str,
    candidates: list[Document],
    top_k: int = 4,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[Document]:
    """Compute deterministic BM25 lexical rankings over a tenant-filtered candidate set."""
    if not candidates:
        return []

    query_tokens = tokenize(query)
    if not query_tokens:
        return candidates[:top_k]

    tokenized_docs = [
        tokenize(f"{doc.metadata.get('source', '')} {doc.page_content}") for doc in candidates
    ]
    num_docs = len(tokenized_docs)
    avg_doc_len = sum(len(tokens) for tokens in tokenized_docs) / max(num_docs, 1)

    doc_freq: Counter[str] = Counter()
    for tokens in tokenized_docs:
        for term in set(tokens):
            doc_freq[term] += 1

    scored: list[tuple[float, int, Document]] = []
    for idx, (doc, tokens) in enumerate(zip(candidates, tokenized_docs, strict=True)):
        term_counts = Counter(tokens)
        doc_len = len(tokens)
        score = 0.0
        for term in query_tokens:
            tf = term_counts.get(term, 0)
            if tf == 0:
                continue
            df = doc_freq.get(term, 0)
            idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (doc_len / max(avg_doc_len, 1.0)))
            score += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-9))
        if score > 0.0:
            scored.append((score, idx, doc))

    scored.sort(key=lambda item: (-item[0], item[1]))
    results: list[Document] = []
    for score, _, doc in scored[:top_k]:
        meta = dict(doc.metadata)
        meta["lexical_score"] = round(score, 6)
        meta["retrieval_strategy"] = "lexical_bm25"
        results.append(Document(page_content=doc.page_content, metadata=meta))
    return results


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=False))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class VectorStoreAdapter(ABC):
    """Unified interface implemented by PgVector, Pinecone Serverless, and InMemory stores."""

    backend_name: VectorBackend

    @abstractmethod
    def add_documents(self, documents: list[Document], tenant_id: str) -> int:
        """Index chunk documents under strict tenant isolation."""

    @abstractmethod
    def dense_search(self, query: str, tenant_id: str, top_k: int = 4) -> list[Document]:
        """Run dense vector similarity search filtered by tenant_id."""

    @abstractmethod
    def lexical_search(self, query: str, tenant_id: str, top_k: int = 4) -> list[Document]:
        """Run lexical full-text or BM25 search filtered by tenant_id."""

    def hybrid_search(
        self,
        query: str,
        tenant_id: str,
        top_k: int = 4,
        rrf_k: int = 60,
    ) -> list[Document]:
        """Combine dense and lexical search rankings via Reciprocal Rank Fusion."""
        candidate_k = max(top_k * 2, 8)
        dense_docs = self.dense_search(query=query, tenant_id=tenant_id, top_k=candidate_k)
        lexical_docs = self.lexical_search(query=query, tenant_id=tenant_id, top_k=candidate_k)
        return reciprocal_rank_fusion([dense_docs, lexical_docs], k=rrf_k, top_k=top_k)


class PgVectorAdapter(VectorStoreAdapter):
    """PostgreSQL + PgVector dense backend paired with native tsvector/ts_rank FTS."""

    backend_name: VectorBackend = "pgvector"

    def __init__(self, settings: Settings, embeddings: Embeddings) -> None:
        from langchain_postgres import PGVector

        self._settings = settings
        self._embeddings = embeddings
        self._collection_name = settings.pgvector_collection_name
        self._engine: Engine = create_engine(
            settings.postgres_connection_uri,
            pool_pre_ping=True,
        )
        self._vectorstore = PGVector(
            embeddings=embeddings,
            collection_name=self._collection_name,
            connection=settings.postgres_connection_uri,
            use_jsonb=True,
        )
        self._ensure_lexical_table()

    def _ensure_lexical_table(self) -> None:
        """Create the synchronized PostgreSQL tsvector FTS table if not present."""
        ddl = text(
            """
            CREATE TABLE IF NOT EXISTS rag_lexical_chunks (
                chunk_id TEXT PRIMARY KEY,
                collection_name TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                source TEXT NOT NULL,
                chunk_index INTEGER NOT NULL DEFAULT 0,
                content TEXT NOT NULL,
                metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                search_vector TSVECTOR GENERATED ALWAYS AS (
                    to_tsvector('english', coalesce(content, '') || ' ' || coalesce(source, ''))
                ) STORED,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            CREATE INDEX IF NOT EXISTS idx_rag_lexical_tenant_collection
                ON rag_lexical_chunks (tenant_id, collection_name);
            CREATE INDEX IF NOT EXISTS idx_rag_lexical_search_vector
                ON rag_lexical_chunks USING GIN (search_vector);
            """
        )
        with self._engine.begin() as conn:
            conn.execute(ddl)

    def add_documents(self, documents: list[Document], tenant_id: str) -> int:
        """Upsert chunks to PGVector (JSONB metadata) and synchronized tsvector table."""
        if not documents:
            return 0

        normalized: list[Document] = []
        ids: list[str] = []
        for doc in documents:
            meta = dict(doc.metadata)
            meta["tenant_id"] = tenant_id
            chunk_id = compute_doc_key(Document(page_content=doc.page_content, metadata=meta))
            meta["chunk_id"] = chunk_id
            normalized.append(Document(page_content=doc.page_content, metadata=meta))
            ids.append(chunk_id)

        self._vectorstore.add_documents(normalized, ids=ids)

        upsert_sql = text(
            """
            INSERT INTO rag_lexical_chunks (
                chunk_id, collection_name, tenant_id, source, chunk_index, content, metadata
            )
            VALUES (
                :chunk_id, :collection_name, :tenant_id, :source, :chunk_index, :content,
                CAST(:metadata AS JSONB)
            )
            ON CONFLICT (chunk_id) DO UPDATE SET
                content = EXCLUDED.content,
                source = EXCLUDED.source,
                chunk_index = EXCLUDED.chunk_index,
                metadata = EXCLUDED.metadata
            """
        )
        import json

        rows = [
            {
                "chunk_id": doc.metadata["chunk_id"],
                "collection_name": self._collection_name,
                "tenant_id": tenant_id,
                "source": str(doc.metadata.get("source", "unknown")),
                "chunk_index": int(doc.metadata.get("chunk_index", 0)),
                "content": doc.page_content,
                "metadata": json.dumps(doc.metadata),
            }
            for doc in normalized
        ]
        with self._engine.begin() as conn:
            conn.execute(upsert_sql, rows)
        return len(normalized)

    def dense_search(self, query: str, tenant_id: str, top_k: int = 4) -> list[Document]:
        """Run PGVector cosine similarity search with strict tenant_id JSONB filter."""
        results_with_scores = self._vectorstore.similarity_search_with_score(
            query=query,
            k=top_k,
            filter={"tenant_id": tenant_id},
        )
        documents: list[Document] = []
        for doc, distance in results_with_scores:
            meta = dict(doc.metadata)
            meta["dense_score"] = round(float(1.0 / (1.0 + max(float(distance), 0.0))), 6)
            meta["retrieval_strategy"] = "dense_pgvector"
            documents.append(Document(page_content=doc.page_content, metadata=meta))
        return documents

    def lexical_search(self, query: str, tenant_id: str, top_k: int = 4) -> list[Document]:
        """Execute native PostgreSQL tsvector / ts_rank full-text search per tenant."""
        fts_sql = text(
            """
            SELECT
                chunk_id,
                source,
                chunk_index,
                content,
                metadata,
                ts_rank_cd(search_vector, websearch_to_tsquery('english', :query)) AS rank_score
            FROM rag_lexical_chunks
            WHERE tenant_id = :tenant_id
              AND collection_name = :collection_name
              AND search_vector @@ websearch_to_tsquery('english', :query)
            ORDER BY rank_score DESC
            LIMIT :top_k
            """
        )
        with self._engine.connect() as conn:
            rows = conn.execute(
                fts_sql,
                {
                    "query": query,
                    "tenant_id": tenant_id,
                    "collection_name": self._collection_name,
                    "top_k": top_k,
                },
            ).mappings()

            results: list[Document] = []
            for row in rows:
                meta = dict(row["metadata"]) if isinstance(row["metadata"], dict) else {}
                meta.update(
                    {
                        "chunk_id": row["chunk_id"],
                        "tenant_id": tenant_id,
                        "source": row["source"],
                        "chunk_index": row["chunk_index"],
                        "lexical_score": round(float(row["rank_score"]), 6),
                        "retrieval_strategy": "lexical_pg_tsvector",
                    }
                )
                results.append(Document(page_content=str(row["content"]), metadata=meta))
        return results


class PineconeServerlessAdapter(VectorStoreAdapter):
    """Pinecone Serverless vector store with auto-provisioning and tenant namespaces."""

    backend_name: VectorBackend = "pinecone"

    def __init__(self, settings: Settings, embeddings: Embeddings) -> None:
        from langchain_pinecone import PineconeVectorStore
        from pinecone import Pinecone, ServerlessSpec

        if not settings.pinecone_api_key:
            raise ValueError("PINECONE_API_KEY must be set when VECTOR_STORE=pinecone.")

        self._settings = settings
        self._embeddings = embeddings
        self._index_name = settings.pinecone_index_name
        self._client = Pinecone(api_key=settings.pinecone_api_key)

        existing_indexes = {idx.name for idx in self._client.list_indexes()}
        if self._index_name not in existing_indexes:
            self._client.create_index(
                name=self._index_name,
                dimension=settings.openai_embedding_dimensions,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud=settings.pinecone_cloud,
                    region=settings.pinecone_region,
                ),
            )

        self._index = self._client.Index(self._index_name)
        self._vectorstore_cls = PineconeVectorStore
        # Tenant-scoped local BM25 cache synchronized on ingest; falls back to dense pool
        # candidate rescoring if process restarts without local lexical cache.
        self._tenant_lexical_cache: dict[str, dict[str, Document]] = {}

    def _store_for_tenant(self, tenant_id: str) -> Any:
        return self._vectorstore_cls(
            index=self._index,
            embedding=self._embeddings,
            namespace=tenant_id,
        )

    def add_documents(self, documents: list[Document], tenant_id: str) -> int:
        """Upsert chunks into the tenant-isolated Pinecone namespace."""
        if not documents:
            return 0

        normalized: list[Document] = []
        ids: list[str] = []
        tenant_cache = self._tenant_lexical_cache.setdefault(tenant_id, {})

        for doc in documents:
            meta = dict(doc.metadata)
            meta["tenant_id"] = tenant_id
            chunk_id = compute_doc_key(Document(page_content=doc.page_content, metadata=meta))
            meta["chunk_id"] = chunk_id
            clean_doc = Document(page_content=doc.page_content, metadata=meta)
            normalized.append(clean_doc)
            ids.append(chunk_id)
            tenant_cache[chunk_id] = clean_doc

        store = self._store_for_tenant(tenant_id)
        store.add_documents(normalized, ids=ids)
        return len(normalized)

    def dense_search(self, query: str, tenant_id: str, top_k: int = 4) -> list[Document]:
        """Run dense cosine similarity search inside the tenant's Pinecone namespace."""
        store = self._store_for_tenant(tenant_id)
        matches = store.similarity_search_with_score(
            query=query,
            k=top_k,
            filter={"tenant_id": {"$eq": tenant_id}},
        )
        documents: list[Document] = []
        for doc, score in matches:
            meta = dict(doc.metadata)
            meta["tenant_id"] = tenant_id
            meta["dense_score"] = round(float(score), 6)
            meta["retrieval_strategy"] = "dense_pinecone"
            documents.append(Document(page_content=doc.page_content, metadata=meta))
        return documents

    def lexical_search(self, query: str, tenant_id: str, top_k: int = 4) -> list[Document]:
        """Run BM25 lexical scoring over tenant-scoped documents for Hybrid RRF."""
        cached = list(self._tenant_lexical_cache.get(tenant_id, {}).values())
        candidates = (
            cached
            if cached
            else self.dense_search(query=query, tenant_id=tenant_id, top_k=max(top_k * 4, 16))
        )
        return bm25_rank_documents(query=query, candidates=candidates, top_k=top_k)


class InMemoryVectorStoreAdapter(VectorStoreAdapter):
    """Deterministic in-memory vector + BM25 backend for offline testing and CI."""

    def __init__(
        self,
        embeddings: Embeddings,
        backend_name: VectorBackend = "pgvector",
    ) -> None:
        self.backend_name = backend_name
        self._embeddings = embeddings
        self._records: dict[str, list[tuple[Document, list[float]]]] = {}

    def add_documents(self, documents: list[Document], tenant_id: str) -> int:
        if not documents:
            return 0
        texts = [doc.page_content for doc in documents]
        vectors = self._embeddings.embed_documents(texts)
        bucket = self._records.setdefault(tenant_id, [])

        existing_by_id = {
            compute_doc_key(existing_doc): idx for idx, (existing_doc, _) in enumerate(bucket)
        }
        for doc, vector in zip(documents, vectors, strict=True):
            meta = dict(doc.metadata)
            meta["tenant_id"] = tenant_id
            chunk_id = compute_doc_key(Document(page_content=doc.page_content, metadata=meta))
            meta["chunk_id"] = chunk_id
            stored_doc = Document(page_content=doc.page_content, metadata=meta)
            if chunk_id in existing_by_id:
                bucket[existing_by_id[chunk_id]] = (stored_doc, vector)
            else:
                existing_by_id[chunk_id] = len(bucket)
                bucket.append((stored_doc, vector))
        return len(documents)

    def dense_search(self, query: str, tenant_id: str, top_k: int = 4) -> list[Document]:
        bucket = self._records.get(tenant_id, [])
        if not bucket:
            return []
        query_vector = self._embeddings.embed_query(query)
        scored = [
            (cosine_similarity(query_vector, vec), idx, doc)
            for idx, (doc, vec) in enumerate(bucket)
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        results: list[Document] = []
        for score, _, doc in scored[:top_k]:
            meta = dict(doc.metadata)
            meta["dense_score"] = round(float(score), 6)
            meta["retrieval_strategy"] = f"dense_{self.backend_name}"
            results.append(Document(page_content=doc.page_content, metadata=meta))
        return results

    def lexical_search(self, query: str, tenant_id: str, top_k: int = 4) -> list[Document]:
        candidates = [doc for doc, _ in self._records.get(tenant_id, [])]
        return bm25_rank_documents(query=query, candidates=candidates, top_k=top_k)


class VectorStoreFactory:
    """Runtime factory returning PgVector or Pinecone adapters with instance caching."""

    def __init__(
        self,
        settings: Settings,
        embeddings: Embeddings | None = None,
        overrides: dict[VectorBackend, VectorStoreAdapter] | None = None,
    ) -> None:
        self._settings = settings
        self._embeddings = embeddings
        self._cache: dict[VectorBackend, VectorStoreAdapter] = dict(overrides or {})

    def _get_embeddings(self) -> Embeddings:
        if self._embeddings is None:
            self._embeddings = OpenAIEmbeddings(
                model=self._settings.openai_embedding_model,
                dimensions=self._settings.openai_embedding_dimensions,
                api_key=self._settings.resolved_llm_api_key or None,
                base_url=self._settings.openai_base_url or None,
                check_embedding_ctx_length=not bool(self._settings.openai_base_url),
            )
        return self._embeddings

    def get_store(self, backend: VectorBackend | None = None) -> VectorStoreAdapter:
        """Return configured vector store adapter for the requested backend."""
        selected: VectorBackend = backend or self._settings.vector_store
        if selected in self._cache:
            return self._cache[selected]

        embeddings = self._get_embeddings()
        adapter: VectorStoreAdapter
        if selected == "pgvector":
            adapter = PgVectorAdapter(settings=self._settings, embeddings=embeddings)
        elif selected == "pinecone":
            adapter = PineconeServerlessAdapter(settings=self._settings, embeddings=embeddings)
        else:
            raise ValueError(f"Unsupported vector store backend: {selected}")

        self._cache[selected] = adapter
        return adapter
