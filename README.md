# Enterprise Agentic RAG (`enterprise-agentic-rag`)

Production-grade, multi-tenant Python RAG platform implementing **Standard RAG**, **Hybrid RAG (RRF)**, **Corrective RAG (CRAG)**, and **Self-Reflective Agentic RAG** across dual runtime-switchable vector backends (**PostgreSQL 16 + PgVector** and **Pinecone Serverless**), orchestrated with **LangChain (LCEL)** and **LangGraph**, with full **LangSmith** tracing, `/feedback`, and offline LLM-as-a-judge evaluation.

---

## Key Capabilities

- **4 Selectable RAG Architectures (`rag_mode`)**:
  - `standard`: Dense vector retrieval (`top_k=4`, strict `tenant_id` filter) -> grounded LCEL chain with inline `[source]` citations.
  - `hybrid`: Parallel dense vector + lexical search (PostgreSQL `tsvector`/`ts_rank_cd` or Pinecone tenant-scoped BM25) merged via **Reciprocal Rank Fusion (`k=60`)**.
  - `crag`: LangGraph `StateGraph` (`retrieve -> grade_documents -> rewrite_query (max 2) -> generate`) with structured Pydantic relevance grading and explicit insufficient-context fallback.
  - `agentic`: LangGraph `StateGraph` with `MemorySaver` checkpointer (`thread_id` multi-turn memory), structured query router (`vectorstore_retrieval`, `decompose_subqueries`, `direct_answer`), parallel multi-query retrieval + deduplication, and Self-RAG hallucination/usefulness reflection loop (`max 2`).
- **Dual Vector Backends**: Switch globally via `VECTOR_STORE=pgvector|pinecone` or per request via `backend`.
- **Provider-Flexible LLM & Embeddings**: Defaults to **Google Gemini** (`gemini-3.5-flash-lite` + `gemini-embedding-001`, 1536 dims) via its OpenAI-compatible endpoint (`OPENAI_BASE_URL`), and also supports OpenAI or any OpenAI-compatible endpoint.
- **Interactive Single-Page Web UI**: Built-in console at `http://localhost:8000/` (`GET /`) displaying chat responses, step-by-step LangGraph execution traces, source citations, one-click ingestion, and LangSmith feedback.
- **Podman-Native Local Stack**: Containerized with `Containerfile` and `compose.yaml` (`make podman-up` / `make podman-down`), exposing PostgreSQL 16 + PgVector on host port `5445` and FastAPI on port `8000`.
- **LangSmith Observability & Offline Evals**: `@traceable(name="enterprise_rag_run")`, standardized tags (`backend:*`, `mode:*`, `env:*`), `POST /feedback`, and 3 LLM-as-a-judge evaluators (`correctness`, `groundedness`, `citation_accuracy`).
- **Zero-Key Offline CI**: `ruff`, `mypy`, and full `pytest` suite run offline with mocked LLMs and embeddings.

---

## Quick Start

### 1. Configure Environment & Start Stack with Podman Compose

```bash
cp .env.example .env
# Edit .env with your GEMINI_API_KEY (from https://aistudio.google.com/apikey),
# optional LANGCHAIN_API_KEY, and optional PINECONE_API_KEY

make podman-up
curl -s http://localhost:8000/health | jq
```

Open the interactive web console at **http://localhost:8000/** (or Swagger UI at **http://localhost:8000/docs**). PostgreSQL + PgVector is exposed on host port **`5445`**.

To stop the stack:
```bash
make podman-down
```

### 2. Local Python 3.11 Development Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
make install
```

### 3. Ingest Enterprise Sample Documents

```bash
# Ingest into PostgreSQL + PgVector (default)
make ingest BACKEND=pgvector TENANT=acme-corp

# Ingest into Pinecone Serverless (auto-creates aws/us-east-1 cosine index)
make ingest BACKEND=pinecone TENANT=acme-corp
```

### 4. Query All 4 RAG Modes Across Both Backends

#### Via CLI (`rag-cli`)

```bash
# 1. Standard RAG (PgVector)
rag-cli query "What chunk size and embedding model does Meridian use?" \
  --mode standard --backend pgvector --tenant-id acme-corp

# 2. Hybrid RAG with RRF k=60 (PgVector tsvector + dense)
rag-cli query "What triggers error code ERR-VEC-429 and how do we remediate it?" \
  --mode hybrid --backend pgvector --tenant-id acme-corp

# 3. Corrective RAG (Pinecone Serverless)
rag-cli query "How is multi-tenant isolation enforced under SEC-ISO-01?" \
  --mode crag --backend pinecone --tenant-id acme-corp

# 4. Self-Reflective Agentic RAG with multi-turn thread memory (PgVector)
rag-cli query "For a regulated healthcare tenant hitting ERR-LLM-504, which RAG modes are mandated and what reflection cap applies?" \
  --mode agentic --backend pgvector --tenant-id acme-corp --thread-id arch-session-01

# Render LangGraph Mermaid state diagrams
make graph
```

#### Via FastAPI HTTP Endpoints (`make serve`)

```bash
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the Tier-1 RPO and RTO targets?",
    "rag_mode": "agentic",
    "backend": "pgvector",
    "tenant_id": "acme-corp",
    "thread_id": "demo-thread-1",
    "top_k": 4
  }' | jq

# Submit thumbs-up feedback to LangSmith using the returned run_id
curl -s -X POST http://localhost:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{
    "run_id": "<RUN_ID_FROM_QUERY_RESPONSE>",
    "key": "user_score",
    "score": 1.0,
    "comment": "Accurate SLA numbers with grounded citations."
  }' | jq
```

### 5. Run Offline Tests, Linting & Type Checking (Zero API Keys Required)

```bash
make lint
make typecheck
make test
```

### 6. Run Offline Benchmarks in LangSmith Experiments

```bash
make eval BACKEND=pgvector MODE=standard
make eval BACKEND=pgvector MODE=hybrid
make eval BACKEND=pgvector MODE=crag
make eval BACKEND=pgvector MODE=agentic
make eval BACKEND=pinecone MODE=agentic
```

---

## Documentation

- Architecture diagrams & ADRs: `docs/architecture.md`
- Unit, multi-tenant, and evaluation test matrix: `docs/test_cases.md`
- Kubernetes deployment manifest: `infra/k8s-deployment.yaml`
