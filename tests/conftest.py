"""Shared test fixtures, fake async Redis Lua executor, and mock LLM transports."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any, Callable

import httpx
from prometheus_client import CollectorRegistry

from app.core.config import HealthSettings, ProviderSettings, RateLimitSettings, Settings
from app.core.router import ProviderHealthTracker
from app.main import GatewayService, create_app
from app.observability.metrics import GatewayTelemetry
from app.observability.tracing import GatewayTracer
from app.providers.anthropic import AnthropicProvider
from app.providers.ollama import OllamaProvider
from app.providers.openai import OpenAIProvider
from app.rate_limiter.token_bucket import RedisTokenBucketRateLimiter


class InMemoryAsyncRedis:
    """Thread/async-safe stdlib double implementing Redis commands and token bucket Lua logic."""

    def __init__(self, *, fail_on_command: bool = False) -> None:
        self._hashes: dict[str, dict[str, str]] = {}
        self._lock = asyncio.Lock()
        self.fail_on_command = fail_on_command

    async def ping(self) -> bool:
        if self.fail_on_command:
            raise ConnectionError("Redis unavailable")
        return True

    async def aclose(self) -> None:
        return None

    async def hmget(self, key: str, *fields: str) -> list[str | None]:
        if self.fail_on_command:
            raise ConnectionError("Redis unavailable")
        async with self._lock:
            bucket = self._hashes.get(key, {})
            return [bucket.get(f) for f in fields]

    def register_script(self, script: str) -> Callable[..., Any]:
        async def _run(*, keys: list[str], args: list[str]) -> list[Any]:
            return await self.eval(script, len(keys), *keys, *args)

        return _run

    async def eval(self, script: str, numkeys: int, *keys_and_args: str) -> list[Any]:
        if self.fail_on_command:
            raise ConnectionError("Redis unavailable")
        key = keys_and_args[0]
        capacity = float(keys_and_args[1])
        refill_rate = float(keys_and_args[2])
        requested = float(keys_and_args[3])
        now = float(keys_and_args[4])

        async with self._lock:
            bucket = self._hashes.get(key)
            if not bucket or "tokens" not in bucket or "last_refill" not in bucket:
                tokens = capacity
                last_refill = now
            else:
                tokens = float(bucket["tokens"])
                last_refill = float(bucket["last_refill"])
                elapsed = max(0.0, now - last_refill)
                tokens = min(capacity, tokens + (elapsed * refill_rate))
                last_refill = now

            allowed = 0
            retry_after = 0.0
            if tokens >= requested:
                tokens -= requested
                allowed = 1
            else:
                deficit = requested - tokens
                retry_after = (deficit / refill_rate) if refill_rate > 0 else 60.0

            self._hashes[key] = {
                "tokens": str(tokens),
                "last_refill": str(last_refill),
            }
            return [allowed, str(tokens), str(retry_after)]


def make_test_settings(
    *,
    failure_threshold: int = 2,
    recovery_timeout_seconds: float = 30.0,
    bucket_capacity: int = 10,
    refill_rate_per_second: float = 2.0,
    max_fallback_retries: int = 3,
    rate_limit_enabled: bool = True,
) -> Settings:
    """Create isolated deterministic Settings for testing."""
    return Settings(
        gateway_host="127.0.0.1",
        gateway_port=8000,
        log_level="INFO",
        environment="test",
        provider_priority=["openai", "anthropic", "ollama"],
        max_fallback_retries=max_fallback_retries,
        default_request_timeout=5.0,
        otel_service_name="intelligent-llm-gateway-test",
        otel_tracing_console_export=False,
        health=HealthSettings(
            failure_threshold=failure_threshold,
            recovery_timeout_seconds=recovery_timeout_seconds,
            half_open_success_threshold=1,
            health_check_timeout_seconds=2.0,
        ),
        rate_limit=RateLimitSettings(
            enabled=rate_limit_enabled,
            redis_url="redis://localhost:6379/0",
            bucket_capacity=bucket_capacity,
            refill_rate_per_second=refill_rate_per_second,
            tokens_per_request=1,
            fail_open=True,
        ),
        providers={
            "openai": ProviderSettings(
                name="openai",
                enabled=True,
                api_key="sk-test-openai-secret",
                base_url="https://api.openai.com/v1",
                default_model="gpt-4o-mini",
                timeout_seconds=2.0,
            ),
            "anthropic": ProviderSettings(
                name="anthropic",
                enabled=True,
                api_key="sk-ant-test-secret",
                base_url="https://api.anthropic.com/v1",
                default_model="claude-3-5-haiku-latest",
                api_version="2023-06-01",
                timeout_seconds=2.0,
            ),
            "ollama": ProviderSettings(
                name="ollama",
                enabled=True,
                api_key="",
                base_url="http://localhost:11434",
                default_model="llama3.2",
                timeout_seconds=2.0,
            ),
        },
    )


def openai_success_handler(text: str = "Hello from OpenAI") -> Callable[[httpx.Request], httpx.Response]:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "gpt-4o-mini"}]})
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-openai-1",
                "model": "gpt-4o-mini",
                "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    return _handler


def anthropic_success_handler(text: str = "Hello from Anthropic") -> Callable[[httpx.Request], httpx.Response]:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "claude-3-5-haiku-latest"}]})
        return httpx.Response(
            200,
            json={
                "id": "msg-anthropic-1",
                "model": "claude-3-5-haiku-latest",
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 12, "output_tokens": 6},
            },
        )

    return _handler


def ollama_success_handler(text: str = "Hello from Ollama") -> Callable[[httpx.Request], httpx.Response]:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"models": [{"name": "llama3.2"}]})
        return httpx.Response(
            200,
            json={
                "model": "llama3.2",
                "message": {"role": "assistant", "content": text},
                "done_reason": "stop",
                "prompt_eval_count": 8,
                "eval_count": 4,
            },
        )

    return _handler


def build_test_app(
    *,
    settings: Settings | None = None,
    openai_handler: Callable[[httpx.Request], httpx.Response] | None = None,
    anthropic_handler: Callable[[httpx.Request], httpx.Response] | None = None,
    ollama_handler: Callable[[httpx.Request], httpx.Response] | None = None,
    redis_client: InMemoryAsyncRedis | None = None,
    clock: Callable[[], float] | None = None,
):
    """Assemble an isolated FastAPI gateway app with mock provider transports and Redis double."""
    cfg = settings or make_test_settings()
    providers = {
        "openai": OpenAIProvider(
            cfg.providers["openai"],
            client=httpx.AsyncClient(transport=httpx.MockTransport(openai_handler or openai_success_handler())),
        ),
        "anthropic": AnthropicProvider(
            cfg.providers["anthropic"],
            client=httpx.AsyncClient(transport=httpx.MockTransport(anthropic_handler or anthropic_success_handler())),
        ),
        "ollama": OllamaProvider(
            cfg.providers["ollama"],
            client=httpx.AsyncClient(transport=httpx.MockTransport(ollama_handler or ollama_success_handler())),
        ),
    }
    clock_fn = clock or (lambda: 1000.0)
    tracker = ProviderHealthTracker(cfg.health, clock=clock_fn)
    limiter = RedisTokenBucketRateLimiter(
        cfg.rate_limit,
        redis_client=redis_client or InMemoryAsyncRedis(),
        clock=clock_fn,
    )
    tracer = GatewayTracer(cfg)
    telemetry = GatewayTelemetry(
        cfg,
        tracer=tracer,
        registry=CollectorRegistry(auto_describe=True),
        register_global_meter_provider=False,
    )
    service = GatewayService(
        cfg,
        providers=providers,
        rate_limiter=limiter,
        health_tracker=tracker,
        tracer=tracer,
        telemetry=telemetry,
    )
    app = create_app(cfg, gateway_service=service, enable_fastapi_otel=False)
    return app, service

