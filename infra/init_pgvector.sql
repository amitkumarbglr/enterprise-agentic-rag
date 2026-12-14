-- Enterprise Agentic RAG: PostgreSQL + PgVector Bootstrap
-- Executed automatically on first initialization of pgvector/pgvector:pg16.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- Dedicated lexical full-text search index table synchronized alongside PGVector
-- embeddings so Hybrid RAG executes native PostgreSQL tsvector / ts_rank queries
-- with strict multi-tenant isolation.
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

CREATE INDEX IF NOT EXISTS idx_rag_lexical_metadata_gin
    ON rag_lexical_chunks USING GIN (metadata);
