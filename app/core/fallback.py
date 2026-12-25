"""Automatic fallback execution handler across ordered LLM providers."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from app.core.exceptions import (
    AllProvidersFailedError,
    ProviderError,
    ProviderFailureRecord,
)
from app.core.router import ProviderHealthTracker, SmartProviderRouter
from app.providers.base import BaseLLMProvider, ProviderCompletionResult
from app.schemas.request import ChatCompletionRequest
from app.schemas.response import (
    AttemptSummary,
    ChatCompletionResponse,
    ChoiceMessage,
    CompletionChoice,
    UsageInfo,
)

logger = logging.getLogger("llm_gateway.fallback")


class FallbackHandler:
    """Executes chat completion requests with smart provider fallback and observability hooks."""

    def __init__(
        self,
        router: SmartProviderRouter,
        providers: dict[str, BaseLLMProvider],
        health_tracker: ProviderHealthTracker,
        *,
        max_fallback_retries: int = 3,
        telemetry: Any | None = None,
    ) -> None:
        self.router = router
        self.providers = providers
        self.health_tracker = health_tracker
        self.max_fallback_retries = max_fallback_retries
        self.telemetry = telemetry

    async def execute(
        self,
        request: ChatCompletionRequest,
        *,
        trace_id: str | None = None,
    ) -> ChatCompletionResponse:
        """Attempt providers in priority order until one succeeds or retries are exhausted."""
        overall_start = time.perf_counter()
        ordered_names = self.router.get_ordered_provider_names(request)
        max_attempts = 1 + max(0, self.max_fallback_retries)

        attempt_history: list[AttemptSummary] = []
        failure_records: list[ProviderFailureRecord] = []
        executed_attempts = 0

        for provider_name in ordered_names:
            if executed_attempts >= max_attempts:
                break

            provider = self.providers.get(provider_name)
            if provider is None:
                continue

            if not provider.is_configured():
                attempt_history.append(
                    AttemptSummary(
                        provider=provider_name,
                        status="skipped",
                        error_type="unconfigured",
                        reason="Provider is disabled or missing credentials.",
                    )
                )
                continue

            eligible = await self.health_tracker.is_eligible(provider_name, configured=True)
            if not eligible:
                attempt_history.append(
                    AttemptSummary(
                        provider=provider_name,
                        status="skipped",
                        error_type="circuit_open",
                        reason="Provider circuit breaker is open (unhealthy).",
                    )
                )
                continue

            is_fallback = executed_attempts > 0
            executed_attempts += 1

            if is_fallback and self.telemetry is not None:
                self.telemetry.record_fallback_attempt(provider_name)

            attempt_start = time.perf_counter()
            try:
                result = await self._call_provider(provider, request, is_fallback=is_fallback)
                attempt_latency_ms = round((time.perf_counter() - attempt_start) * 1000.0, 2)
                await self.health_tracker.record_success(provider_name, attempt_latency_ms)

                if self.telemetry is not None:
                    self.telemetry.record_provider_success(provider_name, attempt_latency_ms)
                    if is_fallback:
                        self.telemetry.record_fallback_success(provider_name)

                attempt_history.append(
                    AttemptSummary(
                        provider=provider_name,
                        status="success",
                        latency_ms=attempt_latency_ms,
                    )
                )

                total_latency_ms = round((time.perf_counter() - overall_start) * 1000.0, 2)
                return self._build_response(
                    result=result,
                    fallback_used=is_fallback,
                    attempts=executed_attempts,
                    attempt_history=attempt_history,
                    total_latency_ms=total_latency_ms,
                    trace_id=trace_id,
                )

            except ProviderError as exc:
                attempt_latency_ms = round((time.perf_counter() - attempt_start) * 1000.0, 2)
                new_state = await self.health_tracker.record_failure(
                    provider_name,
                    exc.message,
                    attempt_latency_ms,
                )
                if self.telemetry is not None:
                    self.telemetry.record_provider_failure(
                        provider_name,
                        exc.error_type,
                        attempt_latency_ms,
                    )

                logger.warning(
                    "Provider '%s' failed (%s, state=%s): %s",
                    provider_name,
                    exc.error_type,
                    new_state,
                    exc.message,
                )

                failure_records.append(
                    ProviderFailureRecord(
                        provider=provider_name,
                        reason=exc.message,
                        error_type=exc.error_type,
                        status_code=exc.upstream_status,
                        retryable=exc.retryable,
                    )
                )
                attempt_history.append(
                    AttemptSummary(
                        provider=provider_name,
                        status="failed",
                        latency_ms=attempt_latency_ms,
                        error_type=exc.error_type,
                        reason=exc.message,
                    )
                )

        if not failure_records:
            # All providers were skipped due to open circuits or missing configuration.
            for item in attempt_history:
                failure_records.append(
                    ProviderFailureRecord(
                        provider=item.provider,
                        reason=item.reason or "Provider unavailable",
                        error_type=item.error_type or "unavailable",
                        status_code=503,
                    )
                )

        raise AllProvidersFailedError(
            "All LLM providers failed or are currently unavailable.",
            attempts=failure_records,
        )

    async def _call_provider(
        self,
        provider: BaseLLMProvider,
        request: ChatCompletionRequest,
        *,
        is_fallback: bool,
    ) -> ProviderCompletionResult:
        if self.telemetry is not None:
            return await self.telemetry.trace_provider_call(
                provider.name,
                provider.generate(request, is_fallback=is_fallback),
            )
        return await provider.generate(request, is_fallback=is_fallback)

    @staticmethod
    def _build_response(
        *,
        result: ProviderCompletionResult,
        fallback_used: bool,
        attempts: int,
        attempt_history: list[AttemptSummary],
        total_latency_ms: float,
        trace_id: str | None,
    ) -> ChatCompletionResponse:
        return ChatCompletionResponse(
            id=result.upstream_id or f"chatcmpl-{uuid.uuid4().hex[:24]}",
            created=int(time.time()),
            model=result.model,
            provider=result.provider,
            fallback_used=fallback_used,
            attempts=attempts,
            attempt_history=attempt_history,
            choices=[
                CompletionChoice(
                    index=0,
                    message=ChoiceMessage(content=result.content),
                    finish_reason=result.finish_reason,
                )
            ],
            usage=UsageInfo(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.total_tokens,
            ),
            latency_ms=total_latency_ms,
            trace_id=trace_id,
        )

