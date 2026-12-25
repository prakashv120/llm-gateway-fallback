"""Smart provider routing and circuit-breaker health tracking."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Callable

from app.core.config import HealthSettings, Settings
from app.providers.base import BaseLLMProvider
from app.schemas.request import ChatCompletionRequest
from app.schemas.response import ProviderHealthStatus


@dataclass
class _ProviderCircuitState:
    """Mutable circuit-breaker and telemetry state for a single provider."""

    consecutive_failures: int = 0
    half_open_successes: int = 0
    state: str = "healthy"  # healthy | degraded | unhealthy | half_open | disabled
    opened_at: float | None = None
    total_requests: int = 0
    total_successes: int = 0
    total_failures: int = 0
    total_latency_ms: float = 0.0
    last_latency_ms: float | None = None
    last_error: str | None = None


class ProviderHealthTracker:
    """Tracks per-provider health, circuit-breaker state, and automatic recovery."""

    def __init__(
        self,
        health_settings: HealthSettings,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = health_settings
        self._clock = clock
        self._states: dict[str, _ProviderCircuitState] = {}
        self._lock = asyncio.Lock()

    def _get_or_create(self, provider: str) -> _ProviderCircuitState:
        if provider not in self._states:
            self._states[provider] = _ProviderCircuitState()
        return self._states[provider]

    def _refresh_state_unlocked(self, entry: _ProviderCircuitState, configured: bool) -> None:
        if not configured:
            entry.state = "disabled"
            return
        if entry.state == "disabled":
            entry.state = "healthy"
        if entry.state == "unhealthy" and entry.opened_at is not None:
            elapsed = self._clock() - entry.opened_at
            if elapsed >= self.settings.recovery_timeout_seconds:
                entry.state = "half_open"
                entry.half_open_successes = 0

    async def is_eligible(self, provider: str, *, configured: bool = True) -> bool:
        """Return True if the provider is eligible to receive a request."""
        async with self._lock:
            entry = self._get_or_create(provider)
            self._refresh_state_unlocked(entry, configured)
            return entry.state in {"healthy", "degraded", "half_open"}

    async def record_success(self, provider: str, latency_ms: float) -> None:
        """Record a successful provider call and close any open/half-open circuit."""
        async with self._lock:
            entry = self._get_or_create(provider)
            entry.total_requests += 1
            entry.total_successes += 1
            entry.total_latency_ms += latency_ms
            entry.last_latency_ms = latency_ms
            entry.last_error = None
            entry.consecutive_failures = 0

            if entry.state == "half_open":
                entry.half_open_successes += 1
                if entry.half_open_successes >= self.settings.half_open_success_threshold:
                    entry.state = "healthy"
                    entry.opened_at = None
                    entry.half_open_successes = 0
            else:
                entry.state = "healthy"
                entry.opened_at = None

    async def record_failure(self, provider: str, error_message: str, latency_ms: float = 0.0) -> str:
        """Record a failed provider call and trip the circuit breaker when threshold is reached."""
        async with self._lock:
            entry = self._get_or_create(provider)
            entry.total_requests += 1
            entry.total_failures += 1
            entry.total_latency_ms += latency_ms
            if latency_ms > 0:
                entry.last_latency_ms = latency_ms
            entry.last_error = error_message
            entry.consecutive_failures += 1

            if entry.state == "half_open" or entry.consecutive_failures >= self.settings.failure_threshold:
                entry.state = "unhealthy"
                entry.opened_at = self._clock()
                entry.half_open_successes = 0
            else:
                entry.state = "degraded"
            return entry.state

    async def mark_probe_result(self, provider: str, healthy: bool, *, configured: bool = True) -> None:
        """Update circuit state based on an active health probe."""
        async with self._lock:
            entry = self._get_or_create(provider)
            if not configured:
                entry.state = "disabled"
                return
            if healthy:
                entry.state = "healthy"
                entry.consecutive_failures = 0
                entry.half_open_successes = 0
                entry.opened_at = None
                entry.last_error = None
            else:
                entry.state = "unhealthy"
                entry.opened_at = self._clock()
                entry.last_error = "Active health check probe failed"

    async def get_status(self, provider: str, *, enabled: bool, configured: bool) -> ProviderHealthStatus:
        """Return a snapshot of a provider's current health status."""
        async with self._lock:
            entry = self._get_or_create(provider)
            self._refresh_state_unlocked(entry, configured)
            next_retry: float | None = None
            if entry.state == "unhealthy" and entry.opened_at is not None:
                remaining = self.settings.recovery_timeout_seconds - (self._clock() - entry.opened_at)
                next_retry = round(max(0.0, remaining), 2)

            return ProviderHealthStatus(
                provider=provider,
                enabled=enabled,
                configured=configured,
                state=entry.state,  # type: ignore[arg-type]
                consecutive_failures=entry.consecutive_failures,
                total_requests=entry.total_requests,
                total_successes=entry.total_successes,
                total_failures=entry.total_failures,
                last_error=entry.last_error,
                last_latency_ms=round(entry.last_latency_ms, 2) if entry.last_latency_ms is not None else None,
                next_retry_in_seconds=next_retry,
            )

    def get_snapshot_sync(self, provider: str) -> dict[str, float | int | str | None]:
        """Return non-async snapshot metrics for admin endpoints."""
        entry = self._get_or_create(provider)
        avg_latency = (
            round(entry.total_latency_ms / entry.total_requests, 2)
            if entry.total_requests > 0
            else 0.0
        )
        return {
            "state": entry.state,
            "consecutive_failures": entry.consecutive_failures,
            "total_requests": entry.total_requests,
            "total_successes": entry.total_successes,
            "total_failures": entry.total_failures,
            "average_latency_ms": avg_latency,
        }


class SmartProviderRouter:
    """Computes ordered provider candidate lists based on priority, request preferences, and models."""

    def __init__(
        self,
        settings: Settings,
        providers: dict[str, BaseLLMProvider],
        health_tracker: ProviderHealthTracker,
    ) -> None:
        self.settings = settings
        self.providers = providers
        self.health_tracker = health_tracker

    def get_ordered_provider_names(self, request: ChatCompletionRequest) -> list[str]:
        """Determine provider attempt order honoring explicit provider, model family, and priority."""
        ordered: list[str] = []

        # 1. Explicit provider preference goes first
        if request.provider and request.provider in self.providers:
            ordered.append(request.provider)

        # 2. If no explicit provider, check if the requested model clearly identifies a provider
        elif request.model:
            for name in self.settings.provider_priority:
                provider = self.providers.get(name)
                if provider and provider.supports_model(request.model):
                    ordered.append(name)
                    break

        # 3. Fill in remaining providers according to configured priority
        for name in self.settings.provider_priority:
            if name in self.providers and name not in ordered:
                ordered.append(name)

        # 4. Append any extra registered providers not listed in priority
        for name in self.providers:
            if name not in ordered:
                ordered.append(name)

        return ordered

