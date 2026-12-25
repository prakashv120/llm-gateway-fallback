"""OpenTelemetry tracing configuration and span helpers."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Awaitable, TypeVar

from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
from opentelemetry.trace import NoOpTracerProvider, Status, StatusCode

from app.core.config import Settings

logger = logging.getLogger("llm_gateway.tracing")

T = TypeVar("T")


class GatewayTracer:
    """Manages OpenTelemetry TracerProvider and gateway/provider span instrumentation."""

    def __init__(self, settings: Settings) -> None:
        resource = Resource.create(
            {
                "service.name": settings.otel_service_name,
                "deployment.environment": settings.environment,
            }
        )
        self.provider = TracerProvider(resource=resource)
        if settings.otel_tracing_console_export:
            self.provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

        if isinstance(trace.get_tracer_provider(), NoOpTracerProvider):
            trace.set_tracer_provider(self.provider)
        self.tracer = self.provider.get_tracer("intelligent-llm-gateway", "1.0.0")

    def instrument_app(self, app: FastAPI) -> None:
        """Attach OpenTelemetry FastAPI middleware instrumentation."""
        try:
            FastAPIInstrumentor.instrument_app(
                app,
                tracer_provider=self.provider,
                excluded_urls="/metrics",
            )
        except Exception as exc:
            logger.warning("FastAPI OpenTelemetry instrumentation skipped: %s", exc)

    def get_current_trace_id(self) -> str | None:
        """Return the active span's 32-char hex trace ID, if recording."""
        span = trace.get_current_span()
        ctx = span.get_span_context()
        if ctx is not None and ctx.is_valid:
            return format(ctx.trace_id, "032x")
        return None

    @asynccontextmanager
    async def start_span(
        self,
        name: str,
        attributes: dict[str, Any] | None = None,
    ) -> AsyncIterator[Any]:
        """Create an async OpenTelemetry span around a logical gateway step."""
        with self.tracer.start_as_current_span(name) as span:
            if attributes:
                for key, value in attributes.items():
                    if value is not None:
                        span.set_attribute(key, value)
            try:
                yield span
            except Exception as exc:
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise

    async def trace_provider_call(self, provider_name: str, coro: Awaitable[T]) -> T:
        """Trace an individual upstream LLM provider call."""
        async with self.start_span(
            f"llm.provider.{provider_name}",
            attributes={"llm.provider": provider_name},
        ) as span:
            result = await coro
            if hasattr(result, "model"):
                span.set_attribute("llm.model", getattr(result, "model"))
            if hasattr(result, "total_tokens"):
                span.set_attribute("llm.total_tokens", getattr(result, "total_tokens"))
            return result
