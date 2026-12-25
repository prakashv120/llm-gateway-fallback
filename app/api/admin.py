"""Administrative inspection endpoints for providers and gateway statistics."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas.response import AdminProvidersResponse, AdminStatsResponse

router = APIRouter(prefix="/admin", tags=["Admin"])


@router.get(
    "/providers",
    response_model=AdminProvidersResponse,
    summary="Provider Configuration and Status",
)
async def get_admin_providers(request: Request) -> AdminProvidersResponse:
    """Return sanitized provider configuration, priority order, and live circuit status."""
    return request.app.state.gateway.get_admin_providers()


@router.get(
    "/stats",
    response_model=AdminStatsResponse,
    summary="Gateway Usage and Performance Statistics",
)
async def get_admin_stats(request: Request) -> AdminStatsResponse:
    """Return gateway usage, fallback, rate-limit, and latency statistics."""
    return request.app.state.gateway.get_admin_stats()

