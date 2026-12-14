# Enterprise Agentic RAG — Architecture & Decision Records

## 1. System Architecture Overview

```mermaid
flowchart LR
    Client["Web UI (GET /) / FastAPI / CLI"] --> Service["EnterpriseRAGService\n@traceable + RunnableConfig"]
    Service --> Standard["standard\nLCEL Dense RAG"]
    Service --> Hybrid["hybrid\nDense + Lexical + RRF (k=60)"]
    Service --> CRAG["crag\nLangGraph Corrective RAG"]
    Service --> Agentic["agentic\nLangGraph Self-RAG + MemorySaver"]

    Standard --> Factory["VectorStoreFactory"]
    Hybrid --> Factory
    CRAG --> Factory
    Agentic --> Factory

    Factory --> PgVector["PostgreSQL 16 + PgVector\nPodman :5445->5432, JSONB + tsvector FTS"]
    Factory --> Pinecone["Pinecone Serverless\nAWS us-east-1 + tenant namespaces"]

    Service --> LLM["LLM & Embeddings\nGemini (default) / OpenAI-compatible"]
    Service --> LangSmith["LangSmith\nTraces, Tags, /feedback & Evals"]
```

---

## 2. RAG Mode 1 — Standard RAG (LCEL)

```mermaid
flowchart LR
    Q["User Query + tenant_id"] --> Dense["Dense Vector Search\ntop_k=4, strict tenant filter"]
    Dense --> Ctx["Format Context\nwith [source] headers"]
    Ctx --> Prompt["Grounded ChatPromptTemplate"]
    Prompt --> LLM["LLM (Gemini 3.5 Flash-Lite / OpenAI)\ntemperature=0.0"]
    LLM --> Parser["StrOutputParser"]
    Parser --> Out["Answer + Citations + run_id"]
```

---

## 3. RAG Mode 2 — Hybrid RAG (Dense + Lexical + RRF `k=60`)

```mermaid
flowchart LR
    Q["User Query + tenant_id"] --> Dense["Dense Vector Search\nPgVector cosine / Pinecone cosine"]
    Q --> Lex["Lexical Search\nPg tsvector ts_rank_cd / BM25"]
    Dense --> RRF["Reciprocal Rank Fusion\nscore = sum(1 / (60 + rank))"]
    Lex --> RRF
    RRF --> TopK["Top-K Deduplicated Chunks"]
    TopK --> Synth["LCEL Grounded Prompt -> LLM (Gemini / OpenAI)"]
    Synth --> Out["Answer + RRF Citations"]
```

---

## 4. RAG Mode 3 — Corrective RAG (`crag` LangGraph StateGraph)

```mermaid
stateDiagram-v2
    [*] --> retrieve
    retrieve --> grade_documents: Fetch top-k chunks
    grade_documents --> rewrite_query: relevant < threshold AND retry_count < 2
    grade_documents --> generate: relevant >= threshold OR retry_count >= 2
    rewrite_query --> retrieve: Loop with rewritten query
    generate --> [*]: Grounded answer or insufficient-context refusal
```

---

## 5. RAG Mode 4 — Self-Reflective Agentic RAG (`agentic` LangGraph StateGraph)

```mermaid
stateDiagram-v2
    [*] --> route_query: MemorySaver restores thread_id history
    route_query --> direct_answer: route == direct_answer
    route_query --> decompose_subqueries: route == decompose_subqueries
    route_query --> retrieve: route == vectorstore_retrieval

    direct_answer --> [*]
    decompose_subqueries --> retrieve: Parallel multi-query retrieval + dedup
    retrieve --> generate: Draft answer with [source] citations
    generate --> reflect_and_verify: Hallucination & Usefulness audit

    reflect_and_verify --> [*]: grounded & useful OR reflection_count >= 2
    reflect_and_verify --> generate: NOT grounded (regenerate with critique)
    reflect_and_verify --> rewrite_query: grounded BUT NOT useful
    rewrite_query --> retrieve: Fetch better context
```

---

## 6. Architecture Decision Records (ADRs)

### ADR-001: Dual Runtime-Switchable Vector Backends (`PgVector` + `Pinecone Serverless`)
- **Context**: Enterprise deployments split between data-sovereign self-hosted PostgreSQL and managed zero-ops Pinecone Serverless.
- **Decision**: Encapsulate storage behind `VectorStoreAdapter` with a runtime `VectorStoreFactory` selectable via `VECTOR_STORE` or per-request `backend`.
- **Consequences**: Identical LCEL and LangGraph code runs seamlessly across both stores; tenant isolation is enforced via JSONB + SQL `WHERE tenant_id = :tenant_id` in PostgreSQL and per-tenant namespaces + metadata filters in Pinecone.

### ADR-002: Native PostgreSQL `tsvector` + RRF (`k=60`) for Hybrid Retrieval
- **Context**: Pure dense embeddings underperform on exact error codes (`ERR-VEC-429`), policy IDs (`SEC-ISO-01`), and SLA acronyms.
- **Decision**: Maintain a synchronized `rag_lexical_chunks` table with a generated GIN-indexed `tsvector` column for PgVector and deterministic tenant-scoped BM25 scoring for Pinecone, fused via RRF (`k=60`).
- **Consequences**: Combines semantic recall with exact lexical precision without introducing an external Elasticsearch/OpenSearch dependency.

### ADR-003: Bounded LangGraph Loops & Structured Pydantic Graders
- **Context**: Unbounded agentic loops risk high tail latency and runaway token spend.
- **Decision**: Use `.with_structured_output()` Pydantic schemas (`DocumentGrade`, `RouteDecision`, `ReflectionGrade`) with strict loop ceilings (`CRAG_MAX_RETRIES=2`, `AGENTIC_MAX_REFLECTIONS=2`) and explicit refusal fallbacks.
- **Consequences**: Predictable P95 latency within Tier-1 SLA (`<= 3.8s`) and auditable node transitions in LangSmith.

### ADR-004: OpenAI-Compatible Provider Abstraction & Podman-Native Stack
- **Context**: Teams need to validate and prototype without paid OpenAI credits and run containers rootlessly without Docker Desktop.
- **Decision**: Support `OPENAI_BASE_URL` and `GEMINI_API_KEY` (with fallback to `OPENAI_API_KEY`) across `ChatOpenAI` and `OpenAIEmbeddings` (defaulting to Google Gemini `gemini-3.5-flash-lite` + `gemini-embedding-001` at 1536 dims), package the runtime with `Containerfile` + `compose.yaml` for Podman Compose (PostgreSQL exposed on host port `5445`), and serve a zero-dependency interactive web UI at `GET /`.
- **Consequences**: Zero-cost local validation with Google AI Studio free keys, full compatibility with OpenAI or local Ollama endpoints, and a single-command Podman workflow (`make podman-up`).
