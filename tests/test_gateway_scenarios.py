"""End-to-end integration tests covering all 8 required gateway scenarios."""

from __future__ import annotations

import httpx
from fastapi.testclient import TestClient

from tests.conftest import (
    InMemoryAsyncRedis,
    anthropic_success_handler,
    build_test_app,
    make_test_settings,
    ollama_success_handler,
    openai_success_handler,
)


def _sample_payload(**overrides) -> dict:
    base = {
        "messages": [{"role": "user", "content": "Explain circuit breakers in one sentence."}],
        "temperature": 0.3,
        "max_tokens": 128,
    }
    base.update(overrides)
    return base


def test_scenario_1_openai_responds_successfully() -> None:
    app, _ = build_test_app(openai_handler=openai_success_handler("OpenAI primary answer"))

    with TestClient(app) as client:
        resp = client.post("/v1/chat/completions", json=_sample_payload(), headers={"X-API-Key": "client-1"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["provider"] == "openai"
    assert body["fallback_used"] is False
    assert body["attempts"] == 1
    assert body["choices"][0]["message"]["content"] == "OpenAI primary answer"
    assert resp.headers["X-Provider-Used"] == "openai"
    assert resp.headers["X-Fallback-Used"] == "false"


def test_scenario_2_openai_fails_and_anthropic_handles_request() -> None:
    def openai_500(req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "OpenAI internal error"}})

    app, _ = build_test_app(
        openai_handler=openai_500,
        anthropic_handler=anthropic_success_handler("Anthropic fallback answer"),
    )

    with TestClient(app) as client:
        resp = client.post("/v1/chat/completions", json=_sample_payload())

    assert resp.status_code == 200
    body = resp.json()
    assert body["provider"] == "anthropic"
    assert body["fallback_used"] is True
    assert body["attempts"] == 2
    assert body["choices"][0]["message"]["content"] == "Anthropic fallback answer"
    assert body["attempt_history"][0]["provider"] == "openai"
    assert body["attempt_history"][0]["status"] == "failed"
    assert body["attempt_history"][1]["provider"] == "anthropic"
    assert body["attempt_history"][1]["status"] == "success"


def test_scenario_3_openai_and_anthropic_fail_and_ollama_handles_request() -> None:
    def openai_429(req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "OpenAI rate limit"}})

    def anthropic_503(req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "Anthropic overloaded"}})

    app, _ = build_test_app(
        openai_handler=openai_429,
        anthropic_handler=anthropic_503,
        ollama_handler=ollama_success_handler("Ollama local rescue"),
    )

    with TestClient(app) as client:
        resp = client.post("/v1/chat/completions", json=_sample_payload())

    assert resp.status_code == 200
    body = resp.json()
    assert body["provider"] == "ollama"
    assert body["fallback_used"] is True
    assert body["attempts"] == 3
    assert body["choices"][0]["message"]["content"] == "Ollama local rescue"
    assert [a["status"] for a in body["attempt_history"]] == ["failed", "failed", "success"]


def test_scenario_4_all_providers_unavailable() -> None:
    def fail_503(req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "Service down"})

    app, _ = build_test_app(
        openai_handler=fail_503,
        anthropic_handler=fail_503,
        ollama_handler=fail_503,
    )

    with TestClient(app) as client:
        resp = client.post("/v1/chat/completions", json=_sample_payload())

    assert resp.status_code == 503
    body = resp.json()
    assert body["error"] == "all_providers_unavailable"
    assert len(body["details"]["attempts"]) == 3


def test_scenario_5_redis_rate_limit_exceeded() -> None:
    settings = make_test_settings(bucket_capacity=2, refill_rate_per_second=0.5)
    app, _ = build_test_app(settings=settings, redis_client=InMemoryAsyncRedis())

    with TestClient(app) as client:
        r1 = client.post("/v1/chat/completions", json=_sample_payload(), headers={"X-API-Key": "user-key-9"})
        r2 = client.post("/v1/chat/completions", json=_sample_payload(), headers={"X-API-Key": "user-key-9"})
        r3 = client.post("/v1/chat/completions", json=_sample_payload(), headers={"X-API-Key": "user-key-9"})
        stats = client.get("/admin/stats").json()

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert r3.json()["error"] == "rate_limit_exceeded"
    assert "Retry-After" in r3.headers
    assert stats["rate_limit_rejections"] == 1


def test_scenario_6_provider_timeout_triggers_fallback() -> None:
    def openai_timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Simulated read timeout", request=req)

    app, _ = build_test_app(
        openai_handler=openai_timeout,
        anthropic_handler=anthropic_success_handler("Recovered after OpenAI timeout"),
    )

    with TestClient(app) as client:
        resp = client.post("/v1/chat/completions", json=_sample_payload())

    assert resp.status_code == 200
    body = resp.json()
    assert body["provider"] == "anthropic"
    assert body["fallback_used"] is True
    assert body["attempt_history"][0]["error_type"] == "timeout"


def test_scenario_7_unhealthy_provider_recovers_and_becomes_eligible_again() -> None:
    now = [1000.0]
    openai_healthy = [False]

    def toggle_openai(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200 if openai_healthy[0] else 503)
        if not openai_healthy[0]:
            return httpx.Response(503, json={"error": "Outage"})
        return openai_success_handler("OpenAI is back!")(req)

    settings = make_test_settings(failure_threshold=2, recovery_timeout_seconds=15.0)
    app, _ = build_test_app(
        settings=settings,
        openai_handler=toggle_openai,
        anthropic_handler=anthropic_success_handler("Anthropic temporary"),
        clock=lambda: now[0],
    )

    with TestClient(app) as client:
        # 1st & 2nd requests fail on OpenAI -> trips circuit breaker to unhealthy
        r1 = client.post("/v1/chat/completions", json=_sample_payload())
        r2 = client.post("/v1/chat/completions", json=_sample_payload())
        assert r1.json()["provider"] == "anthropic"
        assert r2.json()["provider"] == "anthropic"

        health_unhealthy = client.get("/health/providers").json()
        openai_status = next(p for p in health_unhealthy["providers"] if p["provider"] == "openai")
        assert openai_status["state"] == "unhealthy"

        # 3rd request skips OpenAI directly without calling upstream
        r3 = client.post("/v1/chat/completions", json=_sample_payload())
        assert r3.json()["provider"] == "anthropic"
        assert r3.json()["attempt_history"][0]["status"] == "skipped"
        assert r3.json()["attempt_history"][0]["error_type"] == "circuit_open"

        # OpenAI recovers and cooldown elapses -> transitions to half_open and succeeds
        openai_healthy[0] = True
        now[0] += 16.0
        r4 = client.post("/v1/chat/completions", json=_sample_payload())
        assert r4.status_code == 200
        assert r4.json()["provider"] == "openai"
        assert r4.json()["fallback_used"] is False

        health_recovered = client.get("/health/providers").json()
        openai_recovered = next(p for p in health_recovered["providers"] if p["provider"] == "openai")
        assert openai_recovered["state"] == "healthy"


def test_scenario_8_metrics_and_admin_endpoints_reflect_activity() -> None:
    openai_calls = [0]

    def flaky_openai(req: httpx.Request) -> httpx.Response:
        openai_calls[0] += 1
        if openai_calls[0] == 1:
            return httpx.Response(503, json={"error": "Transient error"})
        return openai_success_handler("OpenAI recovered")(req)

    settings = make_test_settings(bucket_capacity=2, refill_rate_per_second=0.1)
    app, _ = build_test_app(
        settings=settings,
        openai_handler=flaky_openai,
        anthropic_handler=anthropic_success_handler("Anthropic fallback"),
    )

    with TestClient(app) as client:
        # Request 1: OpenAI fails -> Anthropic succeeds (fallback)
        res1 = client.post("/v1/chat/completions", json=_sample_payload(), headers={"X-API-Key": "metrics-key"})
        # Request 2: OpenAI succeeds
        res2 = client.post("/v1/chat/completions", json=_sample_payload(), headers={"X-API-Key": "metrics-key"})
        # Request 3: Rate limit exceeded (429)
        res3 = client.post("/v1/chat/completions", json=_sample_payload(), headers={"X-API-Key": "metrics-key"})

        assert res1.status_code == 200 and res1.json()["provider"] == "anthropic"
        assert res2.status_code == 200 and res2.json()["provider"] == "openai"
        assert res3.status_code == 429

        metrics_text = client.get("/metrics").text
        stats = client.get("/admin/stats").json()
        admin_providers = client.get("/admin/providers").json()
        overall_health = client.get("/health").json()
        probed_health = client.get("/health/providers?probe=true").json()

    # Verify Prometheus exposition metrics
    assert "llm_gateway_requests_total" in metrics_text
    assert "llm_gateway_provider_requests_total" in metrics_text
    assert "llm_gateway_provider_failures_total" in metrics_text
    assert "llm_gateway_fallback_attempts_total" in metrics_text
    assert "llm_gateway_fallback_success_total" in metrics_text
    assert "llm_gateway_rate_limit_rejections_total" in metrics_text
    assert "llm_gateway_request_duration_milliseconds_count" in metrics_text
    assert "llm_gateway_provider_duration_milliseconds_count" in metrics_text
    assert "llm_gateway_provider_available" in metrics_text

    # Verify /admin/stats
    assert stats["total_requests"] == 3
    assert stats["successful_requests"] == 2
    assert stats["failed_requests"] == 1
    assert stats["fallback_attempts"] == 1
    assert stats["successful_fallbacks"] == 1
    assert stats["rate_limit_rejections"] == 1
    assert stats["requests_by_provider"]["openai"] == 2
    assert stats["requests_by_provider"]["anthropic"] == 1
    assert stats["failures_by_provider"]["openai"] == 1

    # Verify /admin/providers does not leak secret API keys
    admin_json_str = str(admin_providers)
    assert "sk-test-openai-secret" not in admin_json_str
    assert "sk-ant-test-secret" not in admin_json_str

    assert overall_health["redis_connected"] is True
    assert overall_health["healthy_providers"] == 3
    assert len(probed_health["providers"]) == 3


def test_validation_error_returns_422() -> None:
    app, _ = build_test_app()
    with TestClient(app) as client:
        resp = client.post("/v1/chat/completions", json={"messages": []})
    assert resp.status_code == 422
    assert resp.json()["error"] == "validation_error"

