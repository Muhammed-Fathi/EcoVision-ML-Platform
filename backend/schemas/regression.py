"""Request and response schemas for A1 air-pollution regression endpoints."""

from __future__ import annotations

import math
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.regression import features as reg_features

StationName = Literal[
    "Aotizhongxin",
    "Changping",
    "Dingling",
    "Dongsi",
    "Guanyuan",
    "Gucheng",
    "Huairou",
    "Nongzhanguan",
    "Shunyi",
    "Tiantan",
    "Wanliu",
    "Wanshouxigong",
]

WindDirection = Literal[
    "N",
    "NNE",
    "NE",
    "ENE",
    "E",
    "ESE",
    "SE",
    "SSE",
    "S",
    "SSW",
    "SW",
    "WSW",
    "W",
    "WNW",
    "NW",
    "NNW",
]


def _check_finite_number_or_none(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a numeric value or null, not boolean.")
    if not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a numeric value or null.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite (NaN/Inf are not allowed).")
    return number


class RegressionHistoryItem(BaseModel):
    """One trailing hourly observation strictly before issuance time t."""

    model_config = ConfigDict(extra="forbid")

    timestamp: str = Field(
        ...,
        min_length=1,
        description=(
            "Hourly timestamp in Beijing local time (UTC+8), or ISO-8601 with offset "
            "(converted to UTC+8). Must land exactly on the hour."
        ),
    )
    pm25: float | None = Field(
        ...,
        description="Observed PM2.5 concentration (ug/m^3), or explicit null if missing.",
    )
    pm10: float | None = Field(
        ...,
        description="Observed PM10 concentration (ug/m^3), or explicit null if missing.",
    )

    @field_validator("pm25", "pm10", mode="before")
    @classmethod
    def validate_numeric(cls, value: Any, info) -> float | None:
        return _check_finite_number_or_none(value, info.field_name)


class RegressionPredictRequest(BaseModel):
    """A1 raw observation record contract (a1_raw_observation_record_v1)."""

    model_config = ConfigDict(extra="forbid")

    station: StationName = Field(..., description="Monitoring station identifier (12 Beijing sites).")
    timestamp: str = Field(
        ...,
        min_length=1,
        description=(
            "Forecast issuance timestamp t in Beijing local time (UTC+8), format "
            "'YYYY-MM-DD HH:MM:SS' or ISO-8601. Target is PM2.5 at t + 1 hour."
        ),
    )
    pm25: float | None = Field(..., description="PM2.5 at t (ug/m^3), nullable.")
    pm10: float | None = Field(..., description="PM10 at t (ug/m^3), nullable.")
    so2: float | None = Field(..., description="SO2 at t (ug/m^3), nullable.")
    no2: float | None = Field(..., description="NO2 at t (ug/m^3), nullable.")
    co: float | None = Field(..., description="CO at t (ug/m^3), nullable.")
    o3: float | None = Field(..., description="O3 at t (ug/m^3), nullable.")
    temp: float | None = Field(..., description="Temperature at t (degrees Celsius), nullable.")
    pres: float | None = Field(..., description="Atmospheric pressure at t (hPa), nullable.")
    dewp: float | None = Field(..., description="Dew point temperature at t (degrees Celsius), nullable.")
    rain: float | None = Field(..., description="Precipitation at t (mm), nullable.")
    wspm: float | None = Field(..., description="Wind speed at t (m/s), nullable.")
    wd: WindDirection | None = Field(
        ...,
        description="Wind direction compass category at t (16 valid values or null).",
    )
    history: list[RegressionHistoryItem] = Field(
        ...,
        min_length=reg_features.HISTORY_HOURS,
        max_length=reg_features.HISTORY_HOURS,
        description=(
            "Exactly 168 consecutive hourly records strictly before t (oldest first, "
            "ending at t - 1h). No missing hours or future records are permitted."
        ),
    )

    @field_validator(
        "pm25", "pm10", "so2", "no2", "co", "o3",
        "temp", "pres", "dewp", "rain", "wspm",
        mode="before",
    )
    @classmethod
    def validate_measurements(cls, value: Any, info) -> float | None:
        return _check_finite_number_or_none(value, info.field_name)


class RegressionPredictResponse(BaseModel):
    project: Literal["regression"] = "regression"
    model_name: str
    station: str
    issuance_timestamp: str
    forecast_timestamp: str
    timezone: str = reg_features.BEIJING_TZ_NAME
    horizon_hours: int = 1
    prediction: float
    predictions: list[float]
    units: str = "ug/m^3"
    n: int
    history_hours_used: int = reg_features.HISTORY_HOURS
    artifact_sha256: str
    elapsed_ms: float
    timing_note: str
