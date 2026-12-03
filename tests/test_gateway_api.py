"""End-to-end integration tests for FastAPI gateway endpoints, cascading, and streaming SSE."""

from __future__ import annotations

from fastapi.testclient import TestClient

from strataroute.config import Settings
from strataroute.gateway.app import create_app
from strataroute.gateway.orchestrator import GatewayOrchestrator


def _build_test_client() -> TestClient:
    settings = Settings(enable_semantic_cache=True, enable_cascade=True)
    orch = GatewayOrchestrator(settings=settings, sleep_scale=0.0)
    app = create_app(settings=settings, orchestrator=orch)
    return TestClient(app)


def test_health_models_and_route_preview():
    client = _build_test_client()

    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200
    assert len(client.get("/v1/models").json()["data"]) == 4

    r = client.post(
        "/v1/route",
        json={"messages": [{"role": "user", "content": "What is the capital of France?"}]},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["selected_tier"] == "small"
    assert body["p_small_succeeds"] > 0.7


def test_chat_completion_semantic_cache_and_cascade():
    client = _build_test_client()

    easy_payload = {
        "model": "auto",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Briefly explain what DNS does."},
        ],
    }
    first = client.post("/v1/chat/completions", json=easy_payload)
    assert first.status_code == 200
    d1 = first.json()
    assert d1["routing"]["semantic_cache_hit"] is False
    assert d1["routing"]["final_tier"] == "small"

    second = client.post("/v1/chat/completions", json=easy_payload)
    assert second.status_code == 200
    d2 = second.json()
    assert d2["routing"]["semantic_cache_hit"] is True
    assert d2["routing"]["estimated_cost_usd"] == 0.0

    # Force a hard prompt onto small tier to verify confidence-based cascade escalation
    hard_pinned = {
        "model": "small",
        "bypass_cache": True,
        "enable_cascade": True,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Prove the FLP impossibility theorem for asynchronous distributed consensus "
                    "and derive the formal induction invariant step-by-step."
                ),
            }
        ],
    }
    cascaded = client.post("/v1/chat/completions", json=hard_pinned)
    assert cascaded.status_code == 200
    dc = cascaded.json()
    assert dc["routing"]["escalated"] is True
    assert dc["routing"]["final_tier"] == "medium"


def test_streaming_sse_and_prometheus_metrics():
    client = _build_test_client()

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "auto",
            "stream": True,
            "messages": [{"role": "user", "content": "Give a quick TLDR of Docker containers."}],
        },
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
        assert "strataroute" in body
        assert "[DONE]" in body

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "strataroute_active_queue_depth" in metrics_resp.text

    stats_resp = client.get("/v1/stats")
    assert stats_resp.status_code == 200
    assert "telemetry" in stats_resp.json()


def test_web_ui_benchmarks_and_burst_endpoint():
    client = _build_test_client()

    html = client.get("/")
    assert html.status_code == 200
    assert "StrataRoute" in html.text

    assert client.get("/assets/system.css").status_code == 200
    assert client.get("/assets/pareto_frontier.png").status_code == 200
    assert client.get("/assets/kv_cache_ablation.png").status_code == 200
    assert client.get("/assets/burst_latency_breakdown.png").status_code == 200
    assert client.get("/workbench.js").status_code == 200
    assert client.get("/favicon.svg").status_code == 200

    bench = client.get("/v1/benchmarks")
    assert bench.status_code == 200
    assert "pareto_experiment" in bench.json()

    burst = client.post("/v1/simulate-burst?n_requests=6")
    assert burst.status_code == 200
    body = burst.json()
    assert body["completed"] == 6
    assert body["stats"]["telemetry"]["total_requests"] >= 6
