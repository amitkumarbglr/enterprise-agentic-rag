# Meridian Cloud Platform — Enterprise AI Architecture Overview

## 1. Platform Topology

Meridian Cloud Platform operates a multi-region, Kubernetes-orchestrated AI inference and retrieval control plane deployed across `us-east-1` (primary) and `eu-west-1` (active-passive DR). All external client requests terminate at the Envoy API Gateway with TLS 1.3 and mutual TLS (mTLS) enforced inside the Istio service mesh.

Core microservices include:

- **Ingestion Worker Pool (`svc-ingest`)**: Parses Markdown, plain text, and PDF corporate artifacts into `800`-character overlapping chunks (`120`-character overlap) tagged with mandatory `tenant_id`, `source`, and deterministic SHA-256 `chunk_id` metadata.
- **Dual Vector Storage Layer**: Supports runtime-switchable indexing across **PostgreSQL 16 + PgVector** (`use_jsonb=True`, synchronized `tsvector` GIN full-text index) and **Pinecone Serverless** (`aws/us-east-1`, `cosine` metric, strict namespace isolation per `tenant_id`).
- **Orchestration Engine (`svc-rag-orchestrator`)**: Exposes four selectable RAG strategies (`standard`, `hybrid`, `crag`, `agentic`) powered by OpenAI `gpt-4o-mini` (`temperature=0.0`) and `text-embedding-3-small` (`1536` dimensions).

## 2. Retrieval & Ranking Standards

1. **Standard RAG**: Dense cosine retrieval (`top_k=4`) filtered strictly by `tenant_id`, synthesized via LangChain LCEL with mandatory `[source]` inline citations.
2. **Hybrid RAG (RRF)**: Executes parallel dense vector search and lexical full-text search (PostgreSQL `ts_rank_cd` over `tsvector` for PgVector; tenant-scoped BM25 scoring for Pinecone) merged via Reciprocal Rank Fusion using constant `k = 60`.
3. **Corrective RAG (CRAG)**: Uses a stateful LangGraph `StateGraph` with structured LLM relevance grading (`yes` / `no`). If relevant chunks fall below `CRAG_MIN_RELEVANT_DOCS=1`, the graph rewrites the query up to `2` retries before either generating a grounded answer or returning an explicit insufficient-context refusal.
4. **Self-Reflective Agentic RAG**: Uses a `MemorySaver`-checkpointed LangGraph workflow supporting `thread_id` multi-turn conversations. Queries pass through a structured router (`vectorstore_retrieval`, `decompose_subqueries`, or `direct_answer`), execute parallel multi-query retrieval with deduplication, and undergo Self-RAG hallucination and usefulness verification capped at `2` reflection loops.

## 3. Observability & Experimentation

All orchestrator executions emit OpenTelemetry spans and LangSmith traces (`LANGCHAIN_TRACING_V2=true`) tagged with `backend:<pgvector|pinecone>`, `mode:<standard|hybrid|crag|agentic>`, and `env:<dev|staging|prod>`. Production answers return a `run_id` enabling end-users to log thumbs-up/down scores directly to LangSmith via `POST /feedback`.
