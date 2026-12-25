"""Base abstraction and shared HTTP mechanics for modular LLM providers."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import httpx

from app.core.config import ProviderSettings
from app.core.exceptions import (
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from app.schemas.request import ChatCompletionRequest

logger = logging.getLogger("llm_gateway.providers")


@dataclass(frozen=True)
class ProviderCompletionResult:
    """Normalized completion payload returned by any provider adapter."""

    provider: str
    model: str
    content: str
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    upstream_id: str | None = None


class BaseLLMProvider(ABC):
    """Modular base class for LLM provider integrations."""

    requires_api_key: bool = True
    model_prefixes: tuple[str, ...] = ()

    def __init__(
        self,
        settings: ProviderSettings,
        *,
        health_check_timeout: float = 5.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self.health_check_timeout = health_check_timeout
        self._owns_client = client is None
        self._client = client

    @property
    def name(self) -> str:
        return self.settings.name

    @property
    def enabled(self) -> bool:
        return self.settings.enabled

    def is_configured(self) -> bool:
        """Return True if the provider is enabled and has required credentials."""
        if not self.settings.enabled:
            return False
        if self.requires_api_key and not self.settings.api_key.strip():
            return False
        return bool(self.settings.base_url.strip())

    def supports_model(self, model: str) -> bool:
        """Heuristic check to detect whether a requested model belongs to this provider."""
        normalized = model.strip().lower()
        return any(normalized.startswith(prefix) for prefix in self.model_prefixes)

    def resolve_model(self, requested_model: str | None, *, is_fallback: bool = False) -> str:
        """Select the model to send to this provider, translating across providers on fallback."""
        if not requested_model or not requested_model.strip():
            return self.settings.default_model
        if is_fallback and not self.supports_model(requested_model):
            return self.settings.default_model
        return requested_model.strip()

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.settings.timeout_seconds),
            )
        return self._client

    async def close(self) -> None:
        """Close the owned async HTTP client."""
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    async def _post_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute an async POST JSON call with unified timeout and error mapping."""
        if not self.settings.enabled:
            raise ProviderUnavailableError(self.name, f"Provider '{self.name}' is disabled.")
        if self.requires_api_key and not self.settings.api_key.strip():
            raise ProviderUnavailableError(
                self.name,
                f"Provider '{self.name}' API key is not configured.",
            )

        client = await self._get_client()
        try:
            response = await client.post(
                url,
                headers=headers,
                json=payload,
                timeout=self.settings.timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(self.name, self.settings.timeout_seconds) from exc
        except httpx.RequestError as exc:
            raise ProviderUnavailableError(
                self.name,
                f"Network error contacting '{self.name}': {exc}",
            ) from exc

        self._raise_for_status(response)
        try:
            return response.json()
        except ValueError as exc:
            raise ProviderError(
                self.name,
                f"Provider '{self.name}' returned invalid JSON.",
                error_type="invalid_response",
                upstream_status=response.status_code,
            ) from exc

    async def _get_probe(self, url: str, *, headers: dict[str, str] | None = None) -> bool:
        """Run a lightweight HTTP GET health probe."""
        if not self.is_configured():
            return False
        client = await self._get_client()
        try:
            response = await client.get(
                url,
                headers=headers or {},
                timeout=self.health_check_timeout,
            )
            return response.status_code < 500 and response.status_code not in (401, 403)
        except (httpx.TimeoutException, httpx.RequestError) as exc:
            logger.debug("Health probe failed for %s: %s", self.name, exc)
            return False

    def _raise_for_status(self, response: httpx.Response) -> None:
        """Translate upstream HTTP status codes into structured gateway provider errors."""
        status = response.status_code
        if 200 <= status < 300:
            return

        detail = self._extract_error_message(response)
        if status == 429:
            raise ProviderRateLimitError(self.name, f"{self.name} rate limit exceeded: {detail}")
        if status in (401, 403):
            raise ProviderUnavailableError(
                self.name,
                f"{self.name} authentication failed ({status}): {detail}",
                upstream_status=status,
            )
        if status in (500, 502, 503, 504):
            raise ProviderUnavailableError(
                self.name,
                f"{self.name} upstream service error ({status}): {detail}",
                upstream_status=status,
            )
        raise ProviderError(
            self.name,
            f"{self.name} API error ({status}): {detail}",
            error_type="api_error",
            upstream_status=status,
            retryable=True,
        )

    @staticmethod
    def _extract_error_message(response: httpx.Response) -> str:
        try:
            data = response.json()
        except ValueError:
            return response.text[:300] or f"HTTP {response.status_code}"

        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                return str(err.get("message") or err)
            if err:
                return str(err)
            if "message" in data:
                return str(data["message"])
        return str(data)[:300]

    @abstractmethod
    async def generate(
        self,
        request: ChatCompletionRequest,
        *,
        is_fallback: bool = False,
    ) -> ProviderCompletionResult:
        """Send a chat completion request and return normalized output."""

    @abstractmethod
    async def health_check(self) -> bool:
        """Actively verify provider reachability and readiness."""

