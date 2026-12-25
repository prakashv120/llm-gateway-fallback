"""Provider registry and factory helpers."""

from __future__ import annotations

from app.core.config import Settings
from app.providers.anthropic import AnthropicProvider
from app.providers.base import BaseLLMProvider
from app.providers.ollama import OllamaProvider
from app.providers.openai import OpenAIProvider

PROVIDER_CLASSES: dict[str, type[BaseLLMProvider]] = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "ollama": OllamaProvider,
}


def build_providers(settings: Settings) -> dict[str, BaseLLMProvider]:
    """Instantiate all configured LLM providers without coupling to routing logic."""
    registry: dict[str, BaseLLMProvider] = {}
    for name, provider_cfg in settings.providers.items():
        cls = PROVIDER_CLASSES.get(name)
        if cls is None:
            continue
        registry[name] = cls(
            provider_cfg,
            health_check_timeout=settings.health.health_check_timeout_seconds,
        )
    return registry


__all__ = [
    "AnthropicProvider",
    "BaseLLMProvider",
    "OllamaProvider",
    "OpenAIProvider",
    "PROVIDER_CLASSES",
    "build_providers",
]

