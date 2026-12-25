"""Health check endpoints for the gateway and individual LLM providers."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas.response import GatewayHealthResponse, ProvidersHealthResponse

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=GatewayHealthResponse,
    summary="Overall Gateway Health",
)
async def get_gateway_health(request: Request) -> GatewayHealthResponse:
    """Return aggregate gateway, provider, and Redis connectivity health."""
    return await request.app.state.gateway.get_overall_health()


@router.get(
    "/health/providers",
    response_model=ProvidersHealthResponse,
    summary="Individual Provider Health",
)
async def get_providers_health(
    request: Request,
    probe: bool = False,
) -> ProvidersHealthResponse:
    """Return health and circuit-breaker status for every configured provider."""
    return await request.app.state.gateway.get_providers_health(active_probe=probe)

