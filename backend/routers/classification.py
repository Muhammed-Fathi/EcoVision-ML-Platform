"""Inference endpoint for A2 Covertype forest-cover multiclass classification."""

from __future__ import annotations

import anyio
from fastapi import APIRouter, Request

from backend.schemas.classification import (
    ClassificationPredictRequest,
    ClassificationPredictResponse,
)
from backend.schemas.common import ErrorResponse

router = APIRouter(prefix="/predict", tags=["Inference"])


@router.post(
    "/classification",
    response_model=ClassificationPredictResponse,
    responses={
        422: {"model": ErrorResponse, "description": "Invalid geographical input or category."},
        503: {"model": ErrorResponse, "description": "Model artifact unavailable or service busy."},
    },
    summary="Predict forest cover type from 10 measurements + Wilderness_Area + Soil_Type",
)
async def predict_classification(
    payload: ClassificationPredictRequest,
    request: Request,
) -> ClassificationPredictResponse:
    service = request.app.state.prediction_service
    return await anyio.to_thread.run_sync(service.predict_classification, payload)
