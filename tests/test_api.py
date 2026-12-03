"""API tests using FastAPI's TestClient.

These cover the endpoint surface the README claims as implemented:
/health, /strategies, /query resolution, the unknown-strategy 400, the
top_k override, and chunk_count_for_query accuracy.
"""
import pytest
from fastapi.testclient import TestClient

from src.api.app import app


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "healthy"}


def test_strategies_lists_config_declared_strategies(client):
    r = client.get("/strategies")
    assert r.status_code == 200
    assert set(r.json()["strategies"]) == {"baseline", "optimized"}


def test_query_resolves_optimized_strategy(client):
    r = client.post("/query", json={"query": "x" * 1000, "strategy": "optimized"})
    assert r.status_code == 200
    body = r.json()
    resolved = body["resolved_strategy"]
    assert resolved["chunk_size"] == 300
    assert resolved["chunk_overlap"] == 100
    assert resolved["top_k"] == 5
    assert resolved["rerank"] is True
    assert body["strategy"] == "optimized"
    # Query-shaped: 1000 chars at 300/100 -> 5 chunks
    assert body["chunk_count_for_query"] == 5


def test_query_resolves_baseline_strategy(client):
    r = client.post("/query", json={"query": "x" * 1000, "strategy": "baseline"})
    assert r.status_code == 200
    resolved = r.json()["resolved_strategy"]
    assert resolved["chunk_size"] == 500
    assert resolved["chunk_overlap"] == 50
    assert resolved["top_k"] == 3
    assert resolved["rerank"] is False
    assert r.json()["chunk_count_for_query"] == 3


def test_unknown_strategy_returns_400_not_500(client):
    r = client.post("/query", json={"query": "anything", "strategy": "nope"})
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert "nope" in detail
    assert "baseline" in detail


def test_top_k_override_is_honoured(client):
    r = client.post("/query", json={"query": "hello world", "strategy": "baseline", "top_k": 9})
    assert r.status_code == 200
    assert r.json()["resolved_strategy"]["top_k"] == 9


def test_empty_query_rejected(client):
    r = client.post("/query", json={"query": "", "strategy": "baseline"})
    # pydantic min_length=1 on QueryRequest
    assert r.status_code == 422


def test_whitespace_query_counts_no_chunks(client):
    r = client.post("/query", json={"query": "    ", "strategy": "baseline"})
    assert r.status_code == 200
    assert r.json()["chunk_count_for_query"] == 0