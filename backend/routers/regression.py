"""Inference endpoint for A1 Beijing air-pollution PM2.5 regression."""

from __future__ import annotations

import anyio
from fastapi import APIRouter, Request

from backend.schemas.common import ErrorResponse
from backend.schemas.regression import RegressionPredictRequest, RegressionPredictResponse

router = APIRouter(prefix="/predict", tags=["Inference"])


@router.post(
    "/regression",
    response_model=RegressionPredictResponse,
    responses={
        422: {"model": ErrorResponse, "description": "Invalid observation record or history."},
        503: {"model": ErrorResponse, "description": "Model artifact unavailable or service busy."},
    },
    summary="Predict one-hour-ahead PM2.5 (ug/m^3) from a raw record + 168-hour history",
)
async def predict_regression(
    payload: RegressionPredictRequest,
    request: Request,
) -> RegressionPredictResponse:
    service = request.app.state.prediction_service
    return await anyio.to_thread.run_sync(service.predict_regression, payload)
