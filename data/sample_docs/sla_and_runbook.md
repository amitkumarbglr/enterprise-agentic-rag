# Meridian Cloud Platform — Production SLA & Incident Response Runbook

## 1. Service Level Agreements (SLAs)

| Service Tier | Availability Target | P95 Query Latency (`standard`/`hybrid`) | P95 Query Latency (`crag`/`agentic`) | RPO | RTO |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Tier-1 Mission Critical | `99.95%` monthly | `<= 1.2s` | `<= 3.8s` | `15 minutes` | `30 minutes` |
| Tier-2 Standard Enterprise | `99.90%` monthly | `<= 2.0s` | `<= 5.0s` | `1 hour` | `4 hours` |

## 2. Error Codes & Remediation Playbooks

### `ERR-VEC-429`: Vector Backend Rate Limit or Connection Saturation
- **Trigger**: PgVector connection pool utilization exceeds `85%` for 3 consecutive minutes or Pinecone Serverless returns HTTP `429`.
- **Immediate Action**:
  1. Verify Kubernetes pod HPA scaling (`minReplicas=2`, `maxReplicas=10`) in namespace `ai-platform`.
  2. If PostgreSQL CPU exceeds `80%`, switch non-critical tenants temporarily to `backend=pinecone` via feature flag or per-request routing override.
  3. Inspect `rag_lexical_chunks` GIN index bloat and confirm `pg_stat_activity` shows no long-running unindexed queries.

### `ERR-LLM-504`: Upstream LLM Timeout or Grounding Circuit Breaker
- **Trigger**: OpenAI `gpt-4o-mini` P99 latency exceeds `8.0s` or Self-RAG reflection failures exceed `12%` over a 10-minute rolling window.
- **Immediate Action**:
  1. Inspect LangSmith traces filtered by `mode:agentic` and `env:prod` to verify whether failures stem from stale chunks or upstream timeouts.
  2. Cap `AGENTIC_MAX_REFLECTIONS=1` temporarily if latency budgets breach Tier-1 P95 (`3.8s`).
  3. Trigger an offline evaluation regression run (`make eval MODE=agentic BACKEND=pgvector`) before re-enabling full reflection depth.

## 3. Incident Escalation Matrix

- **SEV-1 (Complete Outage or Cross-Tenant Leakage Suspected)**: Page Primary On-Call SRE via PagerDuty within `5` minutes, open war room `#inc-sev1-rag`, and notify Security Incident Commander within `15` minutes. If cross-tenant isolation (`SEC-ISO-01`) is suspected, immediately revoke affected tenant API tokens and freeze ingestion workers.
- **SEV-2 (Degraded Latency or Single Backend Outage)**: Acknowledge within `15` minutes, failover traffic to secondary vector backend (`pgvector` <-> `pinecone`), and post hourly status updates in `#platform-status`.
- **Post-Incident Review**: Blameless post-mortem required within `48` hours of SEV-1/SEV-2 resolution, including a new regression case added to `evals/golden_dataset.json`.
