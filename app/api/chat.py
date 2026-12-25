"""Chat completions endpoint for the Intelligent LLM Gateway."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Header, Request, Response

from app.schemas.request import ChatCompletionRequest
from app.schemas.response import ChatCompletionResponse

logger = logging.getLogger("llm_gateway.api.chat")
router = APIRouter(tags=["Chat Completions"])


def _resolve_caller_id(
    body: ChatCompletionRequest,
    x_api_key: str | None,
    authorization: str | None,
    request: Request,
) -> str:
    """Derive a stable rate-limit identity from API key, Bearer token, user field, or client IP."""
    if x_api_key and x_api_key.strip():
        return f"key:{x_api_key.strip()}"
    if authorization and authorization.strip():
        token = authorization.strip()
        if token.lower().startswith("bearer "):
            token = token[7:].strip()
        if token:
            return f"bearer:{token}"
    if body.user and body.user.strip():
        return f"user:{body.user.strip()}"
    client_host = request.client.host if request.client else "anonymous"
    return f"ip:{client_host}"


@router.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    summary="Unified Chat Completion",
    description="Route a chat completion request through rate limiting, smart provider routing, and automatic fallback.",
)
async def create_chat_completion(
    payload: ChatCompletionRequest,
    request: Request,
    response: Response,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
) -> ChatCompletionResponse:
    """Execute a unified chat completion request."""
    gateway = request.app.state.gateway
    caller_id = _resolve_caller_id(payload, x_api_key, authorization, request)

    result = await gateway.handle_chat_completion(payload, caller_id=caller_id)

    response.headers["X-Provider-Used"] = result.provider
    response.headers["X-Fallback-Used"] = str(result.fallback_used).lower()
    response.headers["X-Fallback-Attempts"] = str(result.attempts)
    if result.trace_id:
        response.headers["X-Trace-Id"] = result.trace_id
    return result

