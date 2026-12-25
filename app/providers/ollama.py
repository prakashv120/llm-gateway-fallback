"""Ollama local LLM provider integration."""

from __future__ import annotations

from typing import Any

from app.core.exceptions import ProviderError
from app.providers.base import BaseLLMProvider, ProviderCompletionResult
from app.schemas.request import ChatCompletionRequest


class OllamaProvider(BaseLLMProvider):
    """Adapter for a local Ollama server (/api/chat)."""

    requires_api_key = False
    model_prefixes = ("llama", "mistral", "qwen", "deepseek", "phi", "gemma", "codellama")

    async def generate(
        self,
        request: ChatCompletionRequest,
        *,
        is_fallback: bool = False,
    ) -> ProviderCompletionResult:
        model = self.resolve_model(request.model, is_fallback=is_fallback)

        options: dict[str, Any] = {"temperature": request.temperature}
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        if request.top_p is not None:
            options["top_p"] = request.top_p

        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "stream": False,
            "options": options,
        }

        data = await self._post_json(
            f"{self.settings.base_url}/api/chat",
            headers={"Content-Type": "application/json"},
            payload=payload,
        )

        message = data.get("message") or {}
        content = message.get("content")
        if content is None or not str(content).strip():
            raise ProviderError(
                self.name,
                "Ollama response did not contain message content.",
                error_type="invalid_response",
            )

        prompt_tokens = int(data.get("prompt_eval_count", 0) or 0)
        completion_tokens = int(data.get("eval_count", 0) or 0)

        return ProviderCompletionResult(
            provider=self.name,
            model=str(data.get("model") or model),
            content=str(content),
            finish_reason=str(data.get("done_reason") or "stop"),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )

    async def health_check(self) -> bool:
        return await self._get_probe(f"{self.settings.base_url}/api/tags")

