# Test Strategy, Coverage Matrix & Evaluation Plan

## 1. Automated Offline Unit Test Matrix (`pytest`)

All unit tests in `tests/` execute completely offline with deterministic fake embeddings, fake LLMs, an in-memory dual-strategy vector adapter, and a mocked LangSmith client so CI requires zero external API keys.

| Test Module | Scope | Key Assertions |
| :--- | :--- | :--- |
| `tests/test_ingestion.py` | Document loading & chunking | Loads `.md`, `.txt`, `.pdf`; enforces `800`/`120` splitter bounds; attaches deterministic `chunk_id`, `tenant_id`, `source`, `chunk_index`; rejects unsupported extensions and missing paths. |
| `tests/test_vectorstores.py` | Dual backend routing & isolation | Verifies `VectorStoreFactory` runtime switching (`pgvector` vs `pinecone`); guarantees strict multi-tenant isolation so Tenant A never retrieves Tenant B chunks; validates Pinecone missing-key guard. |
| `tests/test_hybrid_rrf.py` | Hybrid RRF & BM25 ranking | Verifies exact RRF formula `1/(k + rank)` with `k=60`; confirms consensus documents outrank single-modality results; checks deduplication by `chunk_id` and exact error-code lexical recall (`ERR-VEC-429`). |
| `tests/test_graphs.py` | CRAG & Agentic LangGraph edges | Verifies CRAG direct generation when docs pass grading, CRAG `rewrite_query -> retrieve` retry loop, and CRAG insufficient-context refusal when retries exhaust (`retry_count == 2`). Verifies Agentic `direct_answer` bypass, `decompose_subqueries` multi-hop retrieval, Self-RAG hallucination regeneration loop, and `MemorySaver` multi-turn persistence by `thread_id`. |
| `tests/test_api.py` | FastAPI HTTP & LangSmith hooks | Tests `/health`, `/ingest`, `/query` across all 4 modes (`standard`, `hybrid`, `crag`, `agentic`) and both backends (`pgvector`, `pinecone`), `/feedback` forwarding to `LangSmith.create_feedback`, and standardized `RunnableConfig` tags (`backend:*`, `mode:*`, `env:*`). |

---

## 2. Multi-Tenant Isolation Verification Checklist

1. **PgVector Dense Path**: Every similarity query passes `filter={"tenant_id": tenant_id}` against JSONB metadata.
2. **PgVector Lexical Path**: Every `tsvector` query binds parameterized `WHERE tenant_id = :tenant_id AND collection_name = :collection_name`.
3. **Pinecone Serverless Path**: Every upsert and query targets `namespace=tenant_id` plus `filter={"tenant_id": {"$eq": tenant_id}}`.
4. **Agentic Checkpointing**: Conversation memory is isolated per `thread_id` via `MemorySaver`.

---

## 3. LangSmith Offline Evaluation Matrix (`evals/`)

Benchmark all 8 `(backend, mode)` combinations against the 10-case `evals/golden_dataset.json`:

| Command | Backend | RAG Mode | Target Judges |
| :--- | :--- | :--- | :--- |
| `make eval BACKEND=pgvector MODE=standard` | `pgvector` | `standard` | `correctness`, `groundedness`, `citation_accuracy` |
| `make eval BACKEND=pgvector MODE=hybrid` | `pgvector` | `hybrid` | `correctness`, `groundedness`, `citation_accuracy` |
| `make eval BACKEND=pgvector MODE=crag` | `pgvector` | `crag` | `correctness`, `groundedness`, `citation_accuracy` |
| `make eval BACKEND=pgvector MODE=agentic` | `pgvector` | `agentic` | `correctness`, `groundedness`, `citation_accuracy` |
| `make eval BACKEND=pinecone MODE=standard` | `pinecone` | `standard` | `correctness`, `groundedness`, `citation_accuracy` |
| `make eval BACKEND=pinecone MODE=hybrid` | `pinecone` | `hybrid` | `correctness`, `groundedness`, `citation_accuracy` |
| `make eval BACKEND=pinecone MODE=crag` | `pinecone` | `crag` | `correctness`, `groundedness`, `citation_accuracy` |
| `make eval BACKEND=pinecone MODE=agentic` | `pinecone` | `agentic` | `correctness`, `groundedness`, `citation_accuracy` |
