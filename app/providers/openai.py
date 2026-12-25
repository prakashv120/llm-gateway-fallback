"""OpenAI provider integration."""

from __future__ import annotations

from typing import Any

from app.core.exceptions import ProviderError
from app.providers.base import BaseLLMProvider, ProviderCompletionResult
from app.schemas.request import ChatCompletionRequest


class OpenAIProvider(BaseLLMProvider):
    """Adapter for the OpenAI Chat Completions API."""

    requires_api_key = True
    model_prefixes = ("gpt-", "o1", "o3", "o4", "chatgpt-")

    async def generate(
        self,
        request: ChatCompletionRequest,
        *,
        is_fallback: bool = False,
    ) -> ProviderCompletionResult:
        model = self.resolve_model(request.model, is_fallback=is_fallback)
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "temperature": request.temperature,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.top_p is not None:
            payload["top_p"] = request.top_p

        headers = {
            "Authorization": f"Bearer {self.settings.api_key}",
            "Content-Type": "application/json",
        }
        data = await self._post_json(
            f"{self.settings.base_url}/chat/completions",
            headers=headers,
            payload=payload,
        )

        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(
                self.name,
                "OpenAI response did not include any choices.",
                error_type="invalid_response",
            )

        first = choices[0]
        message = first.get("message") or {}
        content = message.get("content")
        if content is None:
            raise ProviderError(
                self.name,
                "OpenAI choice missing message content.",
                error_type="invalid_response",
            )

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens) or 0)

        return ProviderCompletionResult(
            provider=self.name,
            model=str(data.get("model") or model),
            content=str(content),
            finish_reason=str(first.get("finish_reason") or "stop"),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            upstream_id=data.get("id"),
        )

    async def health_check(self) -> bool:
        headers = {"Authorization": f"Bearer {self.settings.api_key}"}
        return await self._get_probe(f"{self.settings.base_url}/models", headers=headers)

