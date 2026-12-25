"""Domain exceptions for the Intelligent LLM Gateway."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class GatewayError(Exception):
    """Base exception for all gateway errors."""

    status_code: int = 500
    error_code: str = "gateway_error"

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class RateLimitExceededError(GatewayError):
    """Raised when a caller exhausts their Redis token bucket."""

    status_code = 429
    error_code = "rate_limit_exceeded"

    def __init__(
        self,
        message: str = "Rate limit exceeded. Too many requests.",
        retry_after_seconds: float = 1.0,
        remaining_tokens: float = 0.0,
        capacity: int = 0,
    ) -> None:
        super().__init__(
            message,
            details={
                "retry_after_seconds": round(retry_after_seconds, 3),
                "remaining_tokens": round(remaining_tokens, 3),
                "capacity": capacity,
            },
        )
        self.retry_after_seconds = retry_after_seconds
        self.remaining_tokens = remaining_tokens
        self.capacity = capacity


class InvalidRequestError(GatewayError):
    """Raised when client request parameters are invalid."""

    status_code = 400
    error_code = "invalid_request"


@dataclass
class ProviderFailureRecord:
    """Captured failure information for a single provider attempt."""

    provider: str
    reason: str
    error_type: str
    status_code: int | None = None
    retryable: bool = True


class ProviderError(GatewayError):
    """Raised by a provider integration when an upstream call fails."""

    status_code = 502
    error_code = "provider_error"

    def __init__(
        self,
        provider: str,
        message: str,
        *,
        error_type: str = "api_error",
        upstream_status: int | None = None,
        retryable: bool = True,
    ) -> None:
        super().__init__(
            message,
            details={
                "provider": provider,
                "error_type": error_type,
                "upstream_status": upstream_status,
            },
        )
        self.provider = provider
        self.error_type = error_type
        self.upstream_status = upstream_status
        self.retryable = retryable


class ProviderTimeoutError(ProviderError):
    """Raised when a provider exceeds its configured timeout."""

    status_code = 504
    error_code = "provider_timeout"

    def __init__(self, provider: str, timeout_seconds: float) -> None:
        super().__init__(
            provider,
            f"Provider '{provider}' timed out after {timeout_seconds:.2f}s",
            error_type="timeout",
            upstream_status=504,
            retryable=True,
        )


class ProviderRateLimitError(ProviderError):
    """Raised when an upstream LLM provider returns HTTP 429."""

    status_code = 429
    error_code = "provider_rate_limit"

    def __init__(self, provider: str, message: str = "Upstream provider rate limit reached") -> None:
        super().__init__(
            provider,
            message,
            error_type="rate_limit",
            upstream_status=429,
            retryable=True,
        )


class ProviderUnavailableError(ProviderError):
    """Raised when a provider is unreachable, misconfigured, or circuit-open."""

    status_code = 503
    error_code = "provider_unavailable"

    def __init__(
        self,
        provider: str,
        message: str = "Provider unavailable",
        *,
        upstream_status: int | None = 503,
    ) -> None:
        super().__init__(
            provider,
            message,
            error_type="unavailable",
            upstream_status=upstream_status,
            retryable=True,
        )


class AllProvidersFailedError(GatewayError):
    """Raised when all candidate providers fail or are unhealthy."""

    status_code = 503
    error_code = "all_providers_unavailable"

    def __init__(
        self,
        message: str = "All LLM providers failed or are currently unavailable.",
        attempts: list[ProviderFailureRecord] | None = None,
    ) -> None:
        records = attempts or []
        super().__init__(
            message,
            details={
                "attempts": [
                    {
                        "provider": rec.provider,
                        "error_type": rec.error_type,
                        "status_code": rec.status_code,
                        "reason": rec.reason,
                    }
                    for rec in records
                ]
            },
        )
        self.attempts = records

