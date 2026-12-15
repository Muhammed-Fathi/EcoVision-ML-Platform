"""Opt-in, localhost-restricted REST routes for allowlisted local dataset testing (CP04).

All endpoints enforce:
- Local deployment boundary (loopback clients only; rejects non-local forwarded requests).
- No unrestricted filesystem browsing or client-supplied raw paths.
- Zero absolute path leakage in responses or errors.
- Bounded pagination and strict format/ID validation.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import Response

from backend.config import DEFAULT_LOCAL_DATASET_PAGE_LIMIT, MAX_LOCAL_DATASET_PAGE_LIMIT
from backend.schemas.common import ApiError
from backend.schemas.local_datasets import (
    LocalAirQualitySequenceResponse,
    LocalAirQualityStatus,
    LocalForestDatasetStatus,
    LocalForestRecordResponse,
    LocalImageDatasetStatus,
    LocalImagePredictResponse,
    LocalImageRecordDetail,
    LocalImageRecordsPage,
)
from backend.services.local_datasets import LocalDatasetService

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


def require_local_request(request: Request) -> None:
    """Restrict local dataset browsing strictly to the local deployment boundary."""
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        hops = [h.strip() for h in forwarded.split(",") if h.strip()]
        if any(hop not in _LOOPBACK_HOSTS for hop in hops):
            raise ApiError(
                status_code=403,
                code="LOCAL_ACCESS_ONLY",
                message="Local dataset browsing is restricted to loopback (localhost) requests.",
            )
    client_host = request.client.host if request.client else ""
    if client_host not in _LOOPBACK_HOSTS:
        raise ApiError(
            status_code=403,
            code="LOCAL_ACCESS_ONLY",
            message="Local dataset browsing is restricted to loopback (localhost) requests.",
        )


router = APIRouter(
    prefix="/local-datasets",
    tags=["Local Datasets"],
    dependencies=[Depends(require_local_request)],
)


def _service(request: Request) -> LocalDatasetService:
    return request.app.state.local_dataset_service


# --- PlantVillage (Images) ---
@router.get("/images/status", response_model=LocalImageDatasetStatus)
def images_status(service: LocalDatasetService = Depends(_service)) -> LocalImageDatasetStatus:
    return service.images.get_status()


@router.get("/images/records", response_model=LocalImageRecordsPage)
def images_records(
    plant: str | None = Query(default=None, max_length=80),
    class_name: str | None = Query(default=None, max_length=120),
    split: str | None = Query(default=None, max_length=20),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=DEFAULT_LOCAL_DATASET_PAGE_LIMIT, ge=1, le=MAX_LOCAL_DATASET_PAGE_LIMIT),
    service: LocalDatasetService = Depends(_service),
) -> LocalImageRecordsPage:
    return service.images.list_records(
        plant=plant,
        class_name=class_name,
        split=split,
        offset=offset,
        limit=limit,
    )


@router.get("/images/records/random", response_model=LocalImageRecordDetail)
def images_random_record(
    plant: str | None = Query(default=None, max_length=80),
    class_name: str | None = Query(default=None, max_length=120),
    split: str | None = Query(default=None, max_length=20),
    service: LocalDatasetService = Depends(_service),
) -> LocalImageRecordDetail:
    return service.images.get_random_record(plant=plant, class_name=class_name, split=split)


@router.get("/images/records/{record_id}", response_model=LocalImageRecordDetail)
def images_record_detail(
    record_id: str,
    plant: str | None = Query(default=None, max_length=80),
    class_name: str | None = Query(default=None, max_length=120),
    split: str | None = Query(default=None, max_length=20),
    service: LocalDatasetService = Depends(_service),
) -> LocalImageRecordDetail:
    return service.images.get_record_detail(record_id, plant=plant, class_name=class_name, split=split)


@router.get("/images/records/{record_id}/thumbnail")
def images_record_thumbnail(
    record_id: str,
    service: LocalDatasetService = Depends(_service),
) -> Response:
    jpeg_bytes = service.images.get_thumbnail_jpeg(record_id)
    return Response(
        content=jpeg_bytes,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "private, max-age=3600",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post("/images/records/{record_id}/predict", response_model=LocalImagePredictResponse)
def images_predict_record(
    record_id: str,
    service: LocalDatasetService = Depends(_service),
) -> LocalImagePredictResponse:
    return service.images.predict_record(record_id)


# --- Air Quality (Regression) ---
@router.get("/regression/status", response_model=LocalAirQualityStatus)
def regression_status(service: LocalDatasetService = Depends(_service)) -> LocalAirQualityStatus:
    return service.regression.get_status()


@router.get("/regression/sequence", response_model=LocalAirQualitySequenceResponse)
def regression_sequence(
    station: str = Query(..., max_length=40),
    timestamp: str = Query(..., max_length=32),
    service: LocalDatasetService = Depends(_service),
) -> LocalAirQualitySequenceResponse:
    return service.regression.get_sequence(station=station, timestamp=timestamp)


@router.get("/regression/sequence/random", response_model=LocalAirQualitySequenceResponse)
def regression_random_sequence(
    station: str | None = Query(default=None, max_length=40),
    split: str | None = Query(default=None, max_length=20),
    require_observed_target: bool = Query(default=True),
    service: LocalDatasetService = Depends(_service),
) -> LocalAirQualitySequenceResponse:
    return service.regression.get_random_sequence(
        station=station,
        split=split,
        require_observed_target=require_observed_target,
    )


@router.get("/regression/templates/{fmt}")
def regression_template(
    fmt: Literal["csv", "json"],
    service: LocalDatasetService = Depends(_service),
) -> Response:
    filename, media_type, content = service.regression.build_template(fmt)
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
        },
    )


# --- Forest Cover (Classification) ---
@router.get("/classification/status", response_model=LocalForestDatasetStatus)
def classification_status(service: LocalDatasetService = Depends(_service)) -> LocalForestDatasetStatus:
    return service.classification.get_status()


@router.get("/classification/records/random", response_model=LocalForestRecordResponse)
def classification_random_record(
    cover_type: int | None = Query(default=None, ge=1, le=7),
    service: LocalDatasetService = Depends(_service),
) -> LocalForestRecordResponse:
    return service.classification.get_random_record(cover_type=cover_type)


@router.get("/classification/records/{record_id}", response_model=LocalForestRecordResponse)
def classification_record(
    record_id: int,
    cover_type: int | None = Query(default=None, ge=1, le=7),
    service: LocalDatasetService = Depends(_service),
) -> LocalForestRecordResponse:
    return service.classification.get_record(record_id, cover_type=cover_type)


@router.get("/classification/templates/{fmt}")
def classification_template(
    fmt: Literal["csv", "json"],
    service: LocalDatasetService = Depends(_service),
) -> Response:
    filename, media_type, content = service.classification.build_template(fmt)
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
        },
    )
