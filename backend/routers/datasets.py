"""Dataset metadata, quality, splits, examples, and allowlisted figure endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse

from backend.schemas.common import (
    DatasetDetailResponse,
    DatasetExamplesResponse,
    DatasetQualityResponse,
    DatasetSplitsResponse,
    DatasetsListResponse,
    ErrorResponse,
)
from backend.services.artifacts import validate_project_id

router = APIRouter(prefix="/datasets", tags=["Datasets"])


@router.get(
    "",
    response_model=DatasetsListResponse,
    summary="List all three EcoVision datasets and partition summaries",
)
def list_datasets(request: Request) -> DatasetsListResponse:
    return request.app.state.results_service.list_datasets()


@router.get(
    "/{project}",
    response_model=DatasetDetailResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Get dataset provenance, attribution, counts, limitations, and figure links",
)
def get_dataset(project: str, request: Request) -> DatasetDetailResponse:
    pid = validate_project_id(project)
    return request.app.state.results_service.get_dataset_detail(pid)


@router.get(
    "/{project}/quality",
    response_model=DatasetQualityResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Get committed data quality report for a project",
)
def get_dataset_quality(project: str, request: Request) -> DatasetQualityResponse:
    pid = validate_project_id(project)
    return request.app.state.results_service.get_dataset_quality(pid)


@router.get(
    "/{project}/splits",
    response_model=DatasetSplitsResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Get split strategy, partition counts, and grouping audit summary",
)
def get_dataset_splits(project: str, request: Request) -> DatasetSplitsResponse:
    pid = validate_project_id(project)
    return request.app.state.results_service.get_dataset_splits(pid)


@router.get(
    "/{project}/examples",
    response_model=DatasetExamplesResponse,
    responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Get real published demo records for a project",
)
def get_dataset_examples(project: str, request: Request) -> DatasetExamplesResponse:
    pid = validate_project_id(project)
    return request.app.state.examples_service.get_examples(pid)


@router.get(
    "/{project}/figures/{asset_name:path}",
    responses={
        200: {"content": {"image/png": {}}},
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
    },
    summary="Serve an allowlisted evaluation PNG figure for a project",
)
def get_dataset_figure(project: str, asset_name: str, request: Request) -> FileResponse:
    pid = validate_project_id(project)
    resolved = request.app.state.results_service.resolve_figure_path(pid, asset_name)
    return FileResponse(
        path=resolved,
        media_type="image/png",
        filename=resolved.name,
        content_disposition_type="inline",
    )
