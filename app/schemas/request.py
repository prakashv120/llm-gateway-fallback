"""Validated request schemas for the Unified LLM Gateway."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ChatMessage(BaseModel):
    """Single message in a chat conversation."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1, max_length=200_000)

    @field_validator("content")
    @classmethod
    def content_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message content must not be empty or whitespace only.")
        return value


class ChatCompletionRequest(BaseModel):
    """Unified request body for POST /v1/chat/completions."""

    messages: list[ChatMessage] = Field(..., min_length=1, max_length=100)
    model: str | None = Field(
        default=None,
        description="Optional model override (e.g. gpt-4o-mini, claude-3-5-haiku-latest, llama3.2).",
    )
    provider: Literal["openai", "anthropic", "ollama"] | None = Field(
        default=None,
        description="Optional preferred primary provider; fallback continues through remaining providers.",
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=512, ge=1, le=32768)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    user: str | None = Field(
        default=None,
        max_length=128,
        description="Optional caller identifier used for per-user rate limiting.",
    )
    metadata: dict[str, str] = Field(default_factory=dict)

