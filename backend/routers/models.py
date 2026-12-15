"""Model metadata, schema, metrics, and comparison endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.schemas.common import (
    ErrorResponse,
    ModelComparisonResponse,
    ModelDetailResponse,
    ModelMetricsResponse,
    ModelSchemaResponse,
    ModelsListResponse,
)
from backend.services.artifacts import validate_project_id

router = APIRouter(prefix="/models", tags=["Models"])


@router.get(
    "",
    response_model=ModelsListResponse,
    summary="List all three EcoVision ML projects and artifact readiness",
)
def list_models(request: Request) -> ModelsListResponse:
    return request.app.state.results_service.list_models()


@router.get(
    "/{project}",
    response_model=ModelDetailResponse,
    responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Get model card, artifact integrity, limitations, and figure links for a project",
)
def get_model(project: str, request: Request) -> ModelDetailResponse:
    pid = validate_project_id(project)
    return request.app.state.results_service.get_model_detail(pid)


@router.get(
    "/{project}/schema",
    response_model=ModelSchemaResponse,
    responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Get authoritative input and output schemas for a project",
)
def get_model_schema(project: str, request: Request) -> ModelSchemaResponse:
    pid = validate_project_id(project)
    return request.app.state.results_service.get_model_schema(pid)


@router.get(
    "/{project}/metrics",
    response_model=ModelMetricsResponse,
    responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Get separate validation and test metrics cross-checked against comparison CSV",
)
def get_model_metrics(project: str, request: Request) -> ModelMetricsResponse:
    pid = validate_project_id(project)
    return request.app.state.results_service.get_model_metrics(pid)


@router.get(
    "/{project}/comparison",
    response_model=ModelComparisonResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Get per-model comparison table (6/6/3 trained families; baselines separated)",
)
def get_model_comparison(project: str, request: Request) -> ModelComparisonResponse:
    pid = validate_project_id(project)
    return request.app.state.results_service.get_model_comparison(pid)
