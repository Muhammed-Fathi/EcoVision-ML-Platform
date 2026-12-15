"""Liveness and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from backend.config import API_VERSION
from backend.schemas.common import HealthLiveResponse, HealthReadyResponse

router = APIRouter(prefix="/health", tags=["Health"])


@router.get(
    "/live",
    response_model=HealthLiveResponse,
    summary="Service liveness probe (independent of model readiness)",
)
def health_live() -> HealthLiveResponse:
    """Return HTTP 200 whenever the FastAPI process is alive."""
    return HealthLiveResponse(api_version=API_VERSION)


@router.get(
    "/ready",
    response_model=HealthReadyResponse,
    responses={503: {"model": HealthReadyResponse, "description": "One or more artifacts are not ready."}},
    summary="Artifact readiness and integrity probe",
)
def health_ready(request: Request) -> JSONResponse:
    """Reflect actual availability, metadata validity, size, and SHA-256 integrity."""
    registry = request.app.state.registry
    settings = request.app.state.settings
    statuses = registry.get_all_statuses()
    all_ready = all(item.ready for item in statuses.values())
    payload = HealthReadyResponse(
        status="ready" if all_ready else "not_ready",
        ready=all_ready,
        api_version=API_VERSION,
        max_concurrent_inferences=settings.max_concurrent_inferences,
        projects=statuses,
    )
    return JSONResponse(
        status_code=200 if all_ready else 503,
        content=payload.model_dump(mode="json"),
    )
