"""FastAPI application entrypoint for the Intelligent LLM Gateway."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.admin import router as admin_router
from app.api.chat import router as chat_router
from app.api.health import router as health_router
from app.core.config import Settings, get_settings
from app.core.exceptions import GatewayError, RateLimitExceededError
from app.core.fallback import FallbackHandler
from app.core.router import ProviderHealthTracker, SmartProviderRouter
from app.observability.metrics import GatewayTelemetry
from app.observability.tracing import GatewayTracer
from app.providers import BaseLLMProvider, build_providers
from app.rate_limiter.token_bucket import RedisTokenBucketRateLimiter
from app.schemas.request import ChatCompletionRequest
from app.schemas.response import (
    AdminProvidersResponse,
    AdminStatsResponse,
    ChatCompletionResponse,
    ErrorResponse,
    GatewayHealthResponse,
    ProviderAdminInfo,
    ProviderHealthStatus,
    ProvidersHealthResponse,
)

logger = logging.getLogger("llm_gateway.main")


def configure_logging(level: str) -> None:
    """Configure structured standard-library logging for the gateway."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


class GatewayService:
    """Orchestrates rate limiting, smart routing, fallback handling, health checks, and telemetry."""

    def __init__(
        self,
        settings: Settings,
        *,
        providers: dict[str, BaseLLMProvider] | None = None,
        rate_limiter: RedisTokenBucketRateLimiter | None = None,
        health_tracker: ProviderHealthTracker | None = None,
        tracer: GatewayTracer | None = None,
        telemetry: GatewayTelemetry | None = None,
    ) -> None:
        self.settings = settings
        self.started_at = time.monotonic()

        self.providers = providers if providers is not None else build_providers(settings)
        self.health_tracker = health_tracker or ProviderHealthTracker(settings.health)
        self.rate_limiter = rate_limiter or RedisTokenBucketRateLimiter(settings.rate_limit)
        self.tracer = tracer or GatewayTracer(settings)
        self.telemetry = telemetry or GatewayTelemetry(settings, tracer=self.tracer)
        self.telemetry.set_provider_availability_callback(self._get_provider_availability_map)

        self.router = SmartProviderRouter(settings, self.providers, self.health_tracker)
        self.fallback_handler = FallbackHandler(
            self.router,
            self.providers,
            self.health_tracker,
            max_fallback_retries=settings.max_fallback_retries,
            telemetry=self.telemetry,
        )

    async def startup(self) -> None:
        """Initialize async resources on application startup."""
        redis_ok = await self.rate_limiter.check_connection()
        logger.info(
            "Gateway started (env=%s, priority=%s, redis_connected=%s)",
            self.settings.environment,
            ",".join(self.settings.provider_priority),
            redis_ok,
        )

    async def shutdown(self) -> None:
        """Gracefully close provider HTTP clients and Redis connections."""
        for provider in self.providers.values():
            await provider.close()
        await self.rate_limiter.close()
        logger.info("Gateway shut down cleanly.")

    def _get_provider_availability_map(self) -> dict[str, int]:
        availability: dict[str, int] = {}
        for name, provider in self.providers.items():
            configured = provider.is_configured()
            snapshot = self.health_tracker.get_snapshot_sync(name)
            state = snapshot["state"]
            is_up = configured and state not in {"unhealthy", "disabled"}
            availability[name] = 1 if is_up else 0
        return availability

    async def handle_chat_completion(
        self,
        payload: ChatCompletionRequest,
        caller_id: str,
    ) -> ChatCompletionResponse:
        """Run rate limiting, smart routing, fallback, and observability for a completion."""
        req_start = time.perf_counter()

        async with self.tracer.start_span(
            "gateway.chat_completion",
            attributes={
                "gateway.caller_id": caller_id,
                "llm.requested_provider": payload.provider,
                "llm.requested_model": payload.model,
            },
        ) as root_span:
            trace_id = self.tracer.get_current_trace_id()

            # 1. Redis Token Bucket Rate Limiting
            try:
                async with self.tracer.start_span(
                    "gateway.rate_limit",
                    attributes={"gateway.caller_id": caller_id},
                ):
                    await self.rate_limiter.consume(caller_id)
            except RateLimitExceededError:
                elapsed_ms = round((time.perf_counter() - req_start) * 1000.0, 2)
                self.telemetry.record_rate_limit_rejection(caller_id, elapsed_ms)
                root_span.set_attribute("gateway.rate_limited", True)
                raise
            except GatewayError:
                elapsed_ms = round((time.perf_counter() - req_start) * 1000.0, 2)
                self.telemetry.record_gateway_failure(elapsed_ms, status_label="rate_limiter_error")
                raise

            # 2. Smart Provider Routing + Fallback Execution
            try:
                async with self.tracer.start_span("gateway.smart_router"):
                    response = await self.fallback_handler.execute(payload, trace_id=trace_id)
            except GatewayError:
                elapsed_ms = round((time.perf_counter() - req_start) * 1000.0, 2)
                self.telemetry.record_gateway_failure(elapsed_ms, status_label="error")
                raise

            elapsed_ms = round((time.perf_counter() - req_start) * 1000.0, 2)
            self.telemetry.record_gateway_success(elapsed_ms)
            root_span.set_attribute("llm.provider_used", response.provider)
            root_span.set_attribute("llm.fallback_used", response.fallback_used)
            root_span.set_attribute("llm.attempts", response.attempts)
            return response

    async def get_providers_health(self, active_probe: bool = False) -> ProvidersHealthResponse:
        """Return health status for all providers, optionally running active HTTP probes."""
        statuses: list[ProviderHealthStatus] = []
        for name in self._ordered_all_providers():
            provider = self.providers[name]
            configured = provider.is_configured()
            if active_probe and configured:
                probe_ok = await provider.health_check()
                await self.health_tracker.mark_probe_result(name, probe_ok, configured=configured)
            status = await self.health_tracker.get_status(
                name,
                enabled=provider.enabled,
                configured=configured,
            )
            statuses.append(status)

        healthy_count = sum(1 for s in statuses if s.state in {"healthy", "degraded", "half_open"})
        if healthy_count == len(statuses) and len(statuses) > 0:
            overall = "healthy"
        elif healthy_count > 0:
            overall = "degraded"
        else:
            overall = "unhealthy"

        return ProvidersHealthResponse(
            status=overall,  # type: ignore[arg-type]
            providers=statuses,
        )

    async def get_overall_health(self) -> GatewayHealthResponse:
        """Return aggregate gateway health, provider readiness, and Redis connectivity."""
        providers_health = await self.get_providers_health(active_probe=False)
        redis_connected = await self.rate_limiter.check_connection()
        healthy_count = sum(
            1 for p in providers_health.providers if p.state in {"healthy", "degraded", "half_open"}
        )
        return GatewayHealthResponse(
            status=providers_health.status,
            healthy_providers=healthy_count,
            total_providers=len(providers_health.providers),
            redis_connected=redis_connected,
            uptime_seconds=round(time.monotonic() - self.started_at, 3),
        )

    def get_admin_providers(self) -> AdminProvidersResponse:
        """Return sanitized provider configs, priority rank, and circuit states."""
        infos: list[ProviderAdminInfo] = []
        for idx, name in enumerate(self._ordered_all_providers(), start=1):
            provider = self.providers[name]
            cfg = provider.settings
            snap = self.health_tracker.get_snapshot_sync(name)
            state = str(snap["state"]) if provider.is_configured() else "disabled"
            infos.append(
                ProviderAdminInfo(
                    provider=name,
                    priority_rank=idx,
                    enabled=cfg.enabled,
                    configured=provider.is_configured(),
                    base_url=cfg.base_url,
                    default_model=cfg.default_model,
                    timeout_seconds=cfg.timeout_seconds,
                    health_state=state,
                    consecutive_failures=int(snap["consecutive_failures"] or 0),
                    total_requests=int(snap["total_requests"] or 0),
                    total_successes=int(snap["total_successes"] or 0),
                    total_failures=int(snap["total_failures"] or 0),
                )
            )
        return AdminProvidersResponse(
            provider_priority=self.settings.provider_priority,
            max_fallback_retries=self.settings.max_fallback_retries,
            providers=infos,
        )

    def get_admin_stats(self) -> AdminStatsResponse:
        """Return usage, fallback, rate limit, and latency statistics."""
        snapshot = self.telemetry.get_stats_snapshot()
        return AdminStatsResponse(
            uptime_seconds=round(time.monotonic() - self.started_at, 3),
            total_requests=snapshot["total_requests"],
            successful_requests=snapshot["successful_requests"],
            failed_requests=snapshot["failed_requests"],
            fallback_attempts=snapshot["fallback_attempts"],
            successful_fallbacks=snapshot["successful_fallbacks"],
            rate_limit_rejections=snapshot["rate_limit_rejections"],
            average_latency_ms=snapshot["average_latency_ms"],
            requests_by_provider=snapshot["requests_by_provider"],
            failures_by_provider=snapshot["failures_by_provider"],
            average_latency_by_provider_ms=snapshot["average_latency_by_provider_ms"],
            rate_limiter=self.rate_limiter.get_stats(),
        )

    def _ordered_all_providers(self) -> list[str]:
        ordered = [name for name in self.settings.provider_priority if name in self.providers]
        for name in self.providers:
            if name not in ordered:
                ordered.append(name)
        return ordered


def create_app(
    settings: Settings | None = None,
    gateway_service: GatewayService | None = None,
    *,
    enable_fastapi_otel: bool = True,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    service = gateway_service or GatewayService(resolved_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = resolved_settings
        app.state.gateway = service
        await service.startup()
        try:
            yield
        finally:
            await service.shutdown()

    app = FastAPI(
        title="Intelligent LLM Gateway with Smart Fallbacks",
        description=(
            "Unified FastAPI gateway routing chat completions across OpenAI, Anthropic, "
            "and Ollama with smart fallback, Redis token bucket rate limiting, and "
            "OpenTelemetry/Prometheus observability."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.state.settings = resolved_settings
    app.state.gateway = service

    if enable_fastapi_otel:
        service.tracer.instrument_app(app)

    @app.exception_handler(GatewayError)
    async def handle_gateway_error(request: Request, exc: GatewayError) -> JSONResponse:
        headers: dict[str, str] = {}
        trace_id = service.tracer.get_current_trace_id()
        if trace_id:
            headers["X-Trace-Id"] = trace_id
        if isinstance(exc, RateLimitExceededError):
            headers["Retry-After"] = str(max(1, int(exc.retry_after_seconds + 0.999)))
            headers["X-RateLimit-Remaining"] = str(int(exc.remaining_tokens))
            headers["X-RateLimit-Limit"] = str(exc.capacity)
        body = ErrorResponse(
            error=exc.error_code,
            message=exc.message,
            details=exc.details,
            trace_id=trace_id,
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump(), headers=headers)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        trace_id = service.tracer.get_current_trace_id()
        body = ErrorResponse(
            error="validation_error",
            message="Invalid request payload.",
            details={"errors": exc.errors()},
            trace_id=trace_id,
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @app.get("/metrics", tags=["Observability"], summary="Prometheus Metrics")
    async def prometheus_metrics() -> Response:
        payload, content_type = service.telemetry.render_prometheus_metrics()
        return Response(content=payload, media_type=content_type)

    app.include_router(chat_router)
    app.include_router(health_router)
    app.include_router(admin_router)

    return app


app = create_app()
