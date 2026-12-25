"""Normalized response schemas for the Unified LLM Gateway."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class UsageInfo(BaseModel):
    """Token accounting normalized across all LLM providers."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChoiceMessage(BaseModel):
    """Normalized assistant message."""

    role: Literal["assistant"] = "assistant"
    content: str


class CompletionChoice(BaseModel):
    """Single completion choice."""

    index: int = 0
    message: ChoiceMessage
    finish_reason: str = "stop"


class AttemptSummary(BaseModel):
    """Summary of an attempt made during smart routing/fallback."""

    provider: str
    status: Literal["success", "failed", "skipped"]
    latency_ms: float = 0.0
    error_type: str | None = None
    reason: str | None = None


class ChatCompletionResponse(BaseModel):
    """Consistent unified completion response returned to clients."""

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    provider: str
    fallback_used: bool = False
    attempts: int = 1
    attempt_history: list[AttemptSummary] = Field(default_factory=list)
    choices: list[CompletionChoice]
    usage: UsageInfo = Field(default_factory=UsageInfo)
    latency_ms: float = 0.0
    trace_id: str | None = None


class ProviderHealthStatus(BaseModel):
    """Health and circuit-breaker state for a single provider."""

    provider: str
    enabled: bool
    configured: bool
    state: Literal["healthy", "degraded", "unhealthy", "half_open", "disabled"]
    consecutive_failures: int = 0
    total_requests: int = 0
    total_successes: int = 0
    total_failures: int = 0
    last_error: str | None = None
    last_latency_ms: float | None = None
    next_retry_in_seconds: float | None = None


class GatewayHealthResponse(BaseModel):
    """Overall gateway health response."""

    status: Literal["healthy", "degraded", "unhealthy"]
    healthy_providers: int
    total_providers: int
    redis_connected: bool
    uptime_seconds: float


class ProvidersHealthResponse(BaseModel):
    """Detailed health breakdown across all providers."""

    status: Literal["healthy", "degraded", "unhealthy"]
    providers: list[ProviderHealthStatus]


class ProviderAdminInfo(BaseModel):
    """Sanitized provider configuration and live status (no secrets exposed)."""

    provider: str
    priority_rank: int
    enabled: bool
    configured: bool
    base_url: str
    default_model: str
    timeout_seconds: float
    health_state: str
    consecutive_failures: int
    total_requests: int
    total_successes: int
    total_failures: int


class AdminProvidersResponse(BaseModel):
    """Response for GET /admin/providers."""

    provider_priority: list[str]
    max_fallback_retries: int
    providers: list[ProviderAdminInfo]


class AdminStatsResponse(BaseModel):
    """Gateway usage and performance statistics for GET /admin/stats."""

    uptime_seconds: float
    total_requests: int
    successful_requests: int
    failed_requests: int
    fallback_attempts: int
    successful_fallbacks: int
    rate_limit_rejections: int
    average_latency_ms: float
    requests_by_provider: dict[str, int]
    failures_by_provider: dict[str, int]
    average_latency_by_provider_ms: dict[str, float]
    rate_limiter: dict[str, Any]


class ErrorResponse(BaseModel):
    """Structured error response body."""

    error: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    trace_id: str | None = None

