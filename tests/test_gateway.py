import json

from fastapi.testclient import TestClient

from llm_gateway.app import create_app
from llm_gateway.budget import BudgetGuard
from llm_gateway.cache import InMemoryCache
from llm_gateway.providers import MockProvider, ProviderTransientError, heuristic_triage_json
from llm_gateway.router import GatewayMetrics, MultiProviderRouter


def test_failover_on_429_and_cache_hit():
    def failing_primary(_sys: str, _user: str, _n: int) -> str:
        raise ProviderTransientError("openai", "HTTP 429 rate limited", 429)

    fallback = MockProvider(
        name="anthropic",
        model="claude-3-5-haiku-latest",
        handler=lambda _sys, user, _n: heuristic_triage_json(user),
    )
    router = MultiProviderRouter(
        providers=[
            MockProvider("openai", "gpt-4o-mini", failing_primary),
            fallback,
        ],
        cache=InMemoryCache(),
        budget=BudgetGuard(default_limit_usd=5.0),
        metrics=GatewayMetrics(),
    )
    client = TestClient(create_app(router))

    payload = {
        "tenant_id": "uk-clinic-1",
        "schema_name": "incident_triage",
        "input_text": "Staff are locked out of Entra ID login across the building.",
    }

    # First call fails over from openai -> anthropic
    r1 = client.post("/v1/extract", json=payload)
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["provider"] == "anthropic"
    assert body1["failover_count"] == 1
    assert body1["cached"] is False
    assert body1["data"]["severity"] == "critical"
    assert body1["data"]["category"] == "auth"

    # Second identical call hits cache with zero cost and zero provider calls
    r2 = client.post("/v1/extract", json=payload)
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["cached"] is True
    assert body2["estimated_cost_usd"] == 0.0
    assert fallback.call_count == 1

    # Verify Prometheus /metrics records cache hit and failover
    metrics_res = client.get("/metrics")
    assert metrics_res.status_code == 200
    assert 'llmgw_failovers_total{from_provider="openai"} 1.0' in metrics_res.text
    assert "llmgw_cache_hits_total 1.0" in metrics_res.text


def test_schema_validation_auto_repair():
    def flaky_json_model(_sys: str, user: str, n: int) -> str:
        if n == 1:
            return '{"severity": "WRONG_VALUE", "summary": "oops"}'
        return json.dumps(
            {
                "severity": "high",
                "category": "database",
                "summary": "PostgreSQL timeout on checkout service.",
                "action_items": ["Check connection pool", "Inspect slow queries"],
                "confidence": 0.94,
            }
        )

    router = MultiProviderRouter(
        providers=[MockProvider("openai", "gpt-4o-mini", flaky_json_model)],
        cache=InMemoryCache(),
        budget=BudgetGuard(default_limit_usd=5.0),
    )
    client = TestClient(create_app(router))

    res = client.post(
        "/v1/extract",
        json={
            "tenant_id": "tenant-repair",
            "schema_name": "incident_triage",
            "input_text": "PostgreSQL connection timeout on checkout.",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["repair_attempts"] == 1
    assert body["data"]["category"] == "database"


def test_budget_guard_blocks_when_cap_reached():
    budget = BudgetGuard(default_limit_usd=0.00001)
    router = MultiProviderRouter(
        providers=[
            MockProvider(
                "openai",
                "gpt-4o-mini",
                handler=lambda _s, u, _n: heuristic_triage_json(u),
                cost_per_1k_input=0.01,
                cost_per_1k_output=0.01,
            )
        ],
        cache=InMemoryCache(),
        budget=budget,
    )
    client = TestClient(create_app(router))

    r1 = client.post(
        "/v1/extract",
        json={
            "tenant_id": "tight-budget",
            "schema_name": "incident_triage",
            "input_text": "VPN is intermittent for remote staff.",
            "bypass_cache": True,
        },
    )
    assert r1.status_code == 200

    # Budget is now exceeded -> next call returns 429
    r2 = client.post(
        "/v1/extract",
        json={
            "tenant_id": "tight-budget",
            "schema_name": "incident_triage",
            "input_text": "Printer is slow on floor 2.",
            "bypass_cache": True,
        },
    )
    assert r2.status_code == 429
    assert "exceeded daily LLM budget" in r2.json()["detail"]

    usage = client.get("/v1/budget/tight-budget").json()
    assert usage["requests_count"] == 1
    assert usage["spent_usd"] > 0.0
