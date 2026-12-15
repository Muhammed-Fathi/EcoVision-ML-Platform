"""Inference endpoint for A3 PlantVillage plant-disease leaf image classification."""

from __future__ import annotations

import anyio
from fastapi import APIRouter, File, Request, UploadFile

from backend.schemas.common import ErrorResponse
from backend.schemas.images import ImagePredictResponse

router = APIRouter(prefix="/predict", tags=["Inference"])


@router.post(
    "/images",
    response_model=ImagePredictResponse,
    responses={
        413: {"model": ErrorResponse, "description": "Image exceeds upload or pixel budget."},
        415: {"model": ErrorResponse, "description": "Unsupported image format or content type."},
        422: {"model": ErrorResponse, "description": "Empty or corrupt image upload."},
        503: {"model": ErrorResponse, "description": "Model artifact unavailable or service busy."},
    },
    summary="Predict plant species and disease class from an uploaded leaf image",
)
async def predict_images(
    request: Request,
    file: UploadFile = File(
        ...,
        description="Leaf image upload (JPEG, PNG, WEBP, BMP, or TIFF; max 10 MiB by default).",
    ),
) -> ImagePredictResponse:
    service = request.app.state.prediction_service
    validated = await service.read_and_validate_image_upload(file)
    return await anyio.to_thread.run_sync(service.predict_images, validated)
