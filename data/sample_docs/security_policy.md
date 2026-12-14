# Meridian Cloud Platform — Information Security & Multi-Tenant Policy

## 1. Multi-Tenant Data Isolation Mandate (SEC-ISO-01)

Strict logical isolation between enterprise tenants is mandatory across every ingestion, indexing, caching, and retrieval code path:

- **PostgreSQL + PgVector**: Every vector record and synchronized `rag_lexical_chunks` row MUST carry a non-null `tenant_id`. Every dense query must pass `filter={"tenant_id": tenant_id}` and every SQL full-text query must bind `WHERE tenant_id = :tenant_id` using parameterized queries. Cross-tenant wildcard queries are strictly prohibited.
- **Pinecone Serverless**: Each tenant is assigned a dedicated Pinecone namespace equal to its verified `tenant_id`. Additionally, metadata filtering `{"tenant_id": {"$eq": tenant_id}}` is enforced as defense-in-depth.

## 2. Encryption & Key Management (SEC-ENC-02)

- **Data at Rest**: All PostgreSQL EBS volumes and automated snapshots are encrypted with AES-256 via AWS KMS Customer Managed Keys (CMKs) rotated automatically every `90` days.
- **Data in Transit**: All external ingress requires TLS 1.3 (`TLS_AES_256_GCM_SHA384`). East-west pod traffic inside Kubernetes requires SPIFFE-backed mTLS certificates rotated every `24` hours.
- **Secrets Governance**: API keys (`OPENAI_API_KEY`, `PINECONE_API_KEY`, `LANGCHAIN_API_KEY`) must never be committed to source control or logged in traces. Production workloads mount secrets from AWS Secrets Manager via External Secrets Operator into `enterprise-rag-secrets`.

## 3. PII Handling, Retention & Audit Compliance (SEC-AUD-03)

- **Audit Logs**: Access logs and query metadata (`tenant_id`, `rag_mode`, `backend`, `run_id`) are retained for `365` days in immutable WORM S3 buckets to satisfy SOC 2 Type II and ISO 27001 controls.
- **Hallucination & Grounding Guardrail**: For regulated financial or healthcare tenants, `crag` or `agentic` mode is mandatory so every claim undergoes automated groundedness verification and includes `[filename.md]` citations.
- **Data Deletion SLA**: Upon receiving a verified GDPR Article 17 erasure ticket (`SEC-DEL-17`), tenant vectors, lexical rows, and conversation checkpoints must be purged within `72` hours.
