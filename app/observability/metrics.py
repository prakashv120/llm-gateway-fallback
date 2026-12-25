"""OpenTelemetry metrics bridged to Prometheus exposition format."""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any, Callable

from opentelemetry import metrics
from opentelemetry.exporter.prometheus import PrometheusMetricReader
from opentelemetry.metrics import Observation
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.resources import Resource
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, generate_latest

from app.core.config import Settings


class GatewayTelemetry:
    """Unified metrics + tracing facade for the Intelligent LLM Gateway."""

    def __init__(
        self,
        settings: Settings,
        tracer: Any | None = None,
        *,
        registry: CollectorRegistry | None = None,
        register_global_meter_provider: bool = True,
        provider_availability_fn: Callable[[], dict[str, int]] | None = None,
    ) -> None:
        self.settings = settings
        self.tracer = tracer
        self._registry = registry or CollectorRegistry(auto_describe=True)
        self._provider_availability_fn = provider_availability_fn

        resource = Resource.create(
            {
                "service.name": settings.otel_service_name,
                "deployment.environment": settings.environment,
            }
        )
        self._reader = PrometheusMetricReader(registry=self._registry)
        self._meter_provider = MeterProvider(
            resource=resource,
            metric_readers=[self._reader],
        )
        if register_global_meter_provider and isinstance(
            metrics.get_meter_provider(), metrics.NoOpMeterProvider
        ):
            metrics.set_meter_provider(self._meter_provider)

        meter = self._meter_provider.get_meter("intelligent-llm-gateway", "1.0.0")

        # OpenTelemetry Counters, Histograms, and Gauges exported to Prometheus
        self._requests_total = meter.create_counter(
            name="llm_gateway_requests",
            description="Total LLM gateway requests partitioned by outcome status.",
            unit="1",
        )
        self._requests_success = meter.create_counter(
            name="llm_gateway_requests_success",
            description="Total successful LLM gateway requests.",
            unit="1",
        )
        self._requests_failed = meter.create_counter(
            name="llm_gateway_requests_failed",
            description="Total failed LLM gateway requests.",
            unit="1",
        )
        self._request_latency_ms = meter.create_histogram(
            name="llm_gateway_request_duration",
            description="End-to-end gateway request latency in milliseconds.",
            unit="ms",
        )
        self._provider_requests = meter.create_counter(
            name="llm_gateway_provider_requests",
            description="Total requests sent to each LLM provider.",
            unit="1",
        )
        self._provider_failures = meter.create_counter(
            name="llm_gateway_provider_failures",
            description="Total LLM provider failures partitioned by provider and error type.",
            unit="1",
        )
        self._provider_latency_ms = meter.create_histogram(
            name="llm_gateway_provider_duration",
            description="Upstream provider call latency in milliseconds.",
            unit="ms",
        )
        self._fallback_attempts = meter.create_counter(
            name="llm_gateway_fallback_attempts",
            description="Total fallback attempts triggered toward secondary/tertiary providers.",
            unit="1",
        )
        self._fallback_success = meter.create_counter(
            name="llm_gateway_fallback_success",
            description="Total requests resolved successfully via fallback.",
            unit="1",
        )
        self._rate_limit_rejections = meter.create_counter(
            name="llm_gateway_rate_limit_rejections",
            description="Total requests rejected with HTTP 429 by Redis token bucket.",
            unit="1",
        )
        meter.create_observable_gauge(
            name="llm_gateway_provider_available",
            callbacks=[self._observe_provider_availability],
            description="Provider availability (1=available/eligible, 0=unhealthy/disabled).",
            unit="1",
        )

        # In-process thread-safe stats snapshot for GET /admin/stats
        self._lock = threading.Lock()
        self._stats_total = 0
        self._stats_success = 0
        self._stats_failed = 0
        self._stats_fallback_attempts = 0
        self._stats_fallback_success = 0
        self._stats_rate_limit_rejections = 0
        self._stats_total_latency_ms = 0.0
        self._stats_provider_requests: dict[str, int] = defaultdict(int)
        self._stats_provider_failures: dict[str, int] = defaultdict(int)
        self._stats_provider_latency_ms: dict[str, float] = defaultdict(float)

    def set_provider_availability_callback(self, fn: Callable[[], dict[str, int]]) -> None:
        self._provider_availability_fn = fn

    def _observe_provider_availability(self, options: Any) -> list[Observation]:
        if self._provider_availability_fn is None:
            return []
        observations: list[Observation] = []
        for provider, state_val in self._provider_availability_fn().items():
            observations.append(Observation(state_val, {"provider": provider}))
        return observations

    def record_gateway_success(self, latency_ms: float) -> None:
        self._requests_total.add(1, {"status": "success"})
        self._requests_success.add(1)
        self._request_latency_ms.record(latency_ms, {"status": "success"})
        with self._lock:
            self._stats_total += 1
            self._stats_success += 1
            self._stats_total_latency_ms += latency_ms

    def record_gateway_failure(self, latency_ms: float, *, status_label: str = "error") -> None:
        self._requests_total.add(1, {"status": status_label})
        self._requests_failed.add(1, {"reason": status_label})
        self._request_latency_ms.record(latency_ms, {"status": status_label})
        with self._lock:
            self._stats_total += 1
            self._stats_failed += 1
            self._stats_total_latency_ms += latency_ms

    def record_rate_limit_rejection(self, caller_id: str, latency_ms: float) -> None:
        caller_type = caller_id.split(":", 1)[0] if ":" in caller_id else "unknown"
        self._rate_limit_rejections.add(1, {"caller_type": caller_type})
        self._requests_total.add(1, {"status": "rate_limited"})
        self._requests_failed.add(1, {"reason": "rate_limited"})
        self._request_latency_ms.record(latency_ms, {"status": "rate_limited"})
        with self._lock:
            self._stats_total += 1
            self._stats_failed += 1
            self._stats_rate_limit_rejections += 1
            self._stats_total_latency_ms += latency_ms

    def record_provider_success(self, provider: str, latency_ms: float) -> None:
        self._provider_requests.add(1, {"provider": provider, "status": "success"})
        self._provider_latency_ms.record(latency_ms, {"provider": provider})
        with self._lock:
            self._stats_provider_requests[provider] += 1
            self._stats_provider_latency_ms[provider] += latency_ms

    def record_provider_failure(self, provider: str, error_type: str, latency_ms: float) -> None:
        self._provider_requests.add(1, {"provider": provider, "status": "error"})
        self._provider_failures.add(1, {"provider": provider, "error_type": error_type})
        self._provider_latency_ms.record(latency_ms, {"provider": provider})
        with self._lock:
            self._stats_provider_requests[provider] += 1
            self._stats_provider_failures[provider] += 1
            self._stats_provider_latency_ms[provider] += latency_ms

    def record_fallback_attempt(self, target_provider: str) -> None:
        self._fallback_attempts.add(1, {"provider": target_provider})
        with self._lock:
            self._stats_fallback_attempts += 1

    def record_fallback_success(self, provider: str) -> None:
        self._fallback_success.add(1, {"provider": provider})
        with self._lock:
            self._stats_fallback_success += 1

    async def trace_provider_call(self, provider_name: str, coro: Any) -> Any:
        if self.tracer is not None:
            return await self.tracer.trace_provider_call(provider_name, coro)
        return await coro

    def get_current_trace_id(self) -> str | None:
        if self.tracer is not None:
            return self.tracer.get_current_trace_id()
        return None

    def get_stats_snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_latency = (
                round(self._stats_total_latency_ms / self._stats_total, 2)
                if self._stats_total > 0
                else 0.0
            )
            avg_by_provider = {
                prov: round(self._stats_provider_latency_ms[prov] / count, 2)
                for prov, count in self._stats_provider_requests.items()
                if count > 0
            }
            return {
                "total_requests": self._stats_total,
                "successful_requests": self._stats_success,
                "failed_requests": self._stats_failed,
                "fallback_attempts": self._stats_fallback_attempts,
                "successful_fallbacks": self._stats_fallback_success,
                "rate_limit_rejections": self._stats_rate_limit_rejections,
                "average_latency_ms": avg_latency,
                "requests_by_provider": dict(self._stats_provider_requests),
                "failures_by_provider": dict(self._stats_provider_failures),
                "average_latency_by_provider_ms": avg_by_provider,
            }

    def render_prometheus_metrics(self) -> tuple[bytes, str]:
        """Serialize all Prometheus metrics from this telemetry instance's registry."""
        return generate_latest(self._registry), CONTENT_TYPE_LATEST
