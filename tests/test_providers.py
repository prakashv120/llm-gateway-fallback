"""Unit tests for OpenAI, Anthropic, and Ollama provider adapters."""

from __future__ import annotations

import json

import httpx
import pytest

from app.core.config import ProviderSettings
from app.core.exceptions import (
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from app.providers.anthropic import AnthropicProvider
from app.providers.ollama import OllamaProvider
from app.providers.openai import OpenAIProvider
from app.schemas.request import ChatCompletionRequest, ChatMessage


@pytest.mark.asyncio
async def test_openai_request_formatting_and_normalization() -> None:
    captured: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured["url"] = str(req.url)
        captured["auth"] = req.headers.get("authorization")
        captured["body"] = json.loads(req.content)
        return httpx.Response(
            200,
            json={
                "id": "cmpl-123",
                "model": "gpt-4o-mini",
                "choices": [{"message": {"content": "Normalized OpenAI"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
            },
        )

    provider = OpenAIProvider(
        ProviderSettings("openai", True, "https://api.openai.com/v1", "gpt-4o-mini", 5.0, api_key="sk-123"),
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Ping")],
        temperature=0.2,
        max_tokens=100,
    )
    res = await provider.generate(req)

    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["auth"] == "Bearer sk-123"
    assert captured["body"]["model"] == "gpt-4o-mini"
    assert res.provider == "openai"
    assert res.content == "Normalized OpenAI"
    assert res.total_tokens == 18


@pytest.mark.asyncio
async def test_anthropic_extracts_system_prompt_and_translates_fallback_model() -> None:
    captured: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured["x_api_key"] = req.headers.get("x-api-key")
        captured["version"] = req.headers.get("anthropic-version")
        captured["body"] = json.loads(req.content)
        return httpx.Response(
            200,
            json={
                "id": "msg-abc",
                "model": "claude-3-5-haiku-latest",
                "content": [
                    {"type": "text", "text": "Part 1 "},
                    {"type": "text", "text": "Part 2"},
                ],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 9, "output_tokens": 4},
            },
        )

    provider = AnthropicProvider(
        ProviderSettings(
            "anthropic",
            True,
            "https://api.anthropic.com/v1",
            "claude-3-5-haiku-latest",
            5.0,
            api_key="ant-key",
            api_version="2023-06-01",
        ),
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    req = ChatCompletionRequest(
        model="gpt-4o",
        messages=[
            ChatMessage(role="system", content="Be brief"),
            ChatMessage(role="user", content="Hi"),
        ],
    )
    res = await provider.generate(req, is_fallback=True)

    assert captured["x_api_key"] == "ant-key"
    assert captured["version"] == "2023-06-01"
    # On fallback from gpt-4o, Anthropic translates to its configured default model
    assert captured["body"]["model"] == "claude-3-5-haiku-latest"
    assert captured["body"]["system"] == "Be brief"
    assert captured["body"]["messages"] == [{"role": "user", "content": "Hi"}]
    assert res.content == "Part 1 Part 2"
    assert res.finish_reason == "stop"
    assert res.total_tokens == 13


@pytest.mark.asyncio
async def test_ollama_request_formatting_and_health_check() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "llama3.2"}]})
        body = json.loads(req.content)
        assert body["stream"] is False
        assert body["model"] == "llama3.2"
        return httpx.Response(
            200,
            json={
                "model": "llama3.2",
                "message": {"role": "assistant", "content": "Local llama response"},
                "done_reason": "stop",
                "prompt_eval_count": 5,
                "eval_count": 6,
            },
        )

    provider = OllamaProvider(
        ProviderSettings("ollama", True, "http://localhost:11434", "llama3.2", 5.0),
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    assert await provider.health_check() is True

    res = await provider.generate(
        ChatCompletionRequest(messages=[ChatMessage(role="user", content="Hello")]),
        is_fallback=True,
    )
    assert res.provider == "ollama"
    assert res.content == "Local llama response"
    assert res.total_tokens == 11


@pytest.mark.asyncio
async def test_provider_error_mapping_for_timeout_rate_limit_and_5xx() -> None:
    def timeout_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=req)

    def ratelimit_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "Quota exceeded"}})

    def server_error_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "Service overloaded"})

    def bad_json_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not-json")

    req = ChatCompletionRequest(messages=[ChatMessage(role="user", content="Test")])
    cfg = ProviderSettings("openai", True, "https://api.openai.com/v1", "gpt-4o-mini", 1.5, api_key="k")

    with pytest.raises(ProviderTimeoutError):
        await OpenAIProvider(cfg, client=httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler))).generate(req)

    with pytest.raises(ProviderRateLimitError):
        await OpenAIProvider(cfg, client=httpx.AsyncClient(transport=httpx.MockTransport(ratelimit_handler))).generate(req)

    with pytest.raises(ProviderUnavailableError):
        await OpenAIProvider(cfg, client=httpx.AsyncClient(transport=httpx.MockTransport(server_error_handler))).generate(req)

    with pytest.raises(ProviderError):
        await OpenAIProvider(cfg, client=httpx.AsyncClient(transport=httpx.MockTransport(bad_json_handler))).generate(req)

