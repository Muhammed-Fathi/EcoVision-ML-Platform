"""REST routes for the opt-in experimental neural-knowledge analysis."""

from __future__ import annotations

import anyio
from fastapi import APIRouter, Depends, File, Request, UploadFile
from fastapi.responses import Response

from backend.routers.local_datasets import require_local_request
from backend.schemas.common import ApiError, ErrorResponse
from src.neural_knowledge.service.schemas import NeuralPredictResponse, NeuralStatusResponse
from src.neural_knowledge.service.service import NeuralKnowledgeService

router = APIRouter(prefix="/neural-knowledge", tags=["Neural Knowledge (experimental)"])


def _service(request: Request) -> NeuralKnowledgeService:
    return request.app.state.neural_knowledge_service


def _is_local(request: Request) -> bool:
    try:
        require_local_request(request)
    except ApiError:
        return False
    return True


@router.get("/status", response_model=NeuralStatusResponse, summary="Experimental feature state")
def neural_status(request: Request) -> NeuralStatusResponse:
    return _service(request).status(request_is_local=_is_local(request))


@router.post(
    "/predict",
    response_model=NeuralPredictResponse,
    responses={
        413: {"model": ErrorResponse, "description": "Image exceeds upload or pixel budget."},
        415: {"model": ErrorResponse, "description": "Unsupported image format or content type."},
        422: {"model": ErrorResponse, "description": "Missing, empty or corrupt image upload."},
        503: {"model": ErrorResponse, "description": "Feature disabled, missing, invalid or busy."},
    },
    summary="Experimental case-based analysis of an uploaded leaf image",
)
async def neural_predict(
    request: Request,
    image: UploadFile = File(
        ...,
        description="Leaf image upload (JPEG, PNG, WEBP, BMP, or TIFF; max 10 MiB by default).",
    ),
) -> NeuralPredictResponse:
    service = _service(request)
    service.ensure_enabled()
    validated = await request.app.state.prediction_service.read_and_validate_image_upload(image)
    return await anyio.to_thread.run_sync(service.predict, validated, _is_local(request))


@router.get(
    "/cases/{case_id}",
    dependencies=[Depends(require_local_request)],
    summary="Loopback-only bounded thumbnail of an indexed training case",
)
def neural_case_thumbnail(case_id: str, request: Request) -> Response:
    return Response(
        content=_service(request).case_thumbnail(case_id),
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"},
    )
