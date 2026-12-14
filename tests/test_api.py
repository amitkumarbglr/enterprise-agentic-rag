"""Offline FastAPI TestClient suite verifying /health, /ingest, /query, and /feedback."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from rag_pipeline.api import app, get_rag_service
from rag_pipeline.service import EnterpriseRAGService
from tests.conftest import SAMPLE_DOCS_DIR, FakeLangSmithClient


@pytest.fixture()
def client(offline_rag_service: EnterpriseRAGService) -> TestClient:
    app.dependency_overrides[get_rag_service] = lambda: offline_rag_service
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["default_backend"] == "pgvector"
    assert payload["supported_modes"] == ["standard", "hybrid", "crag", "agentic"]


def test_ingest_and_query_all_four_modes_across_both_backends(client: TestClient) -> None:
    for backend in ("pgvector", "pinecone"):
        ingest_resp = client.post(
            "/ingest",
            json={
                "source_path": str(SAMPLE_DOCS_DIR),
                "tenant_id": "acme-corp",
                "backend": backend,
            },
        )
        assert ingest_resp.status_code == 200
        ingest_data = ingest_resp.json()
        assert ingest_data["backend"] == backend
        assert ingest_data["documents_loaded"] == 3
        assert ingest_data["chunks_indexed"] >= 3

        for mode in ("standard", "hybrid", "crag", "agentic"):
            query_resp = client.post(
                "/query",
                json={
                    "query": "What triggers ERR-VEC-429?",
                    "rag_mode": mode,
                    "backend": backend,
                    "tenant_id": "acme-corp",
                    "thread_id": f"thread-{backend}-{mode}",
                    "top_k": 4,
                },
            )
            assert query_resp.status_code == 200
            data = query_resp.json()
            assert data["rag_mode"] == mode
            assert data["backend"] == backend
            assert data["tenant_id"] == "acme-corp"
            assert data["run_id"]
            assert data["answer"]
            assert len(data["citations"]) >= 1
            tags = data["trace_metadata"]["tags"]
            assert f"backend:{backend}" in tags
            assert f"mode:{mode}" in tags
            assert "env:dev" in tags


def test_feedback_endpoint_logs_score_to_langsmith(
    client: TestClient,
    fake_langsmith_client: FakeLangSmithClient,
) -> None:
    response = client.post(
        "/feedback",
        json={
            "run_id": "11111111-2222-3333-4444-555555555555",
            "key": "user_score",
            "score": 1.0,
            "comment": "Grounded answer with valid citations.",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "recorded"
    assert payload["score"] == 1.0
    assert len(fake_langsmith_client.recorded_feedback) == 1
    assert (
        fake_langsmith_client.recorded_feedback[0]["run_id"]
        == "11111111-2222-3333-4444-555555555555"
    )


def test_ingest_missing_path_returns_404(client: TestClient) -> None:
    response = client.post(
        "/ingest",
        json={"source_path": "/nonexistent/path/docs", "tenant_id": "acme-corp"},
    )
    assert response.status_code == 404
