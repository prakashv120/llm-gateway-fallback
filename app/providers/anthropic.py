"""Anthropic provider integration."""

from __future__ import annotations

from typing import Any

from app.core.exceptions import ProviderError
from app.providers.base import BaseLLMProvider, ProviderCompletionResult
from app.schemas.request import ChatCompletionRequest


class AnthropicProvider(BaseLLMProvider):
    """Adapter for the Anthropic Messages API."""

    requires_api_key = True
    model_prefixes = ("claude-",)

    async def generate(
        self,
        request: ChatCompletionRequest,
        *,
        is_fallback: bool = False,
    ) -> ProviderCompletionResult:
        model = self.resolve_model(request.model, is_fallback=is_fallback)

        system_parts: list[str] = []
        conversation_messages: list[dict[str, str]] = []
        for msg in request.messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            else:
                conversation_messages.append({"role": msg.role, "content": msg.content})

        if not conversation_messages:
            # Anthropic requires at least one non-system message.
            conversation_messages.append({"role": "user", "content": "\n".join(system_parts)})
            system_parts.clear()

        payload: dict[str, Any] = {
            "model": model,
            "messages": conversation_messages,
            "max_tokens": request.max_tokens or 512,
            "temperature": min(request.temperature, 1.0),
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if request.top_p is not None:
            payload["top_p"] = request.top_p

        headers = {
            "x-api-key": self.settings.api_key,
            "anthropic-version": self.settings.api_version or "2023-06-01",
            "Content-Type": "application/json",
        }
        data = await self._post_json(
            f"{self.settings.base_url}/messages",
            headers=headers,
            payload=payload,
        )

        blocks = data.get("content") or []
        text_segments = [
            str(block.get("text", ""))
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        content = "".join(text_segments).strip()
        if not content:
            raise ProviderError(
                self.name,
                "Anthropic response did not contain any text content.",
                error_type="invalid_response",
            )

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("input_tokens", 0) or 0)
        completion_tokens = int(usage.get("output_tokens", 0) or 0)

        stop_reason = data.get("stop_reason") or "stop"
        finish_reason = "stop" if stop_reason == "end_turn" else str(stop_reason)

        return ProviderCompletionResult(
            provider=self.name,
            model=str(data.get("model") or model),
            content=content,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            upstream_id=data.get("id"),
        )

    async def health_check(self) -> bool:
        headers = {
            "x-api-key": self.settings.api_key,
            "anthropic-version": self.settings.api_version or "2023-06-01",
        }
        return await self._get_probe(f"{self.settings.base_url}/models", headers=headers)

