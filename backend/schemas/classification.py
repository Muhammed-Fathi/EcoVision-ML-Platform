"""Request and response schemas for A2 forest-cover classification endpoints."""

from __future__ import annotations

import math
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


def _check_finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a numeric value, not boolean.")
    if not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a numeric value.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite (NaN/Inf are not allowed).")
    return number


class ClassificationPredictRequest(BaseModel):
    """A2 user-facing geographical input contract (encoded to 54 features by A2 module).

    Note: Observed training-data ranges are exposed through
    ``GET /api/v1/models/classification/schema`` as guidance. Exact semantic and
    range enforcement is performed by ``src.classification.features.encode_user_record``
    using ``models/classification/metadata.json -> input_schema.continuous_feature_ranges``.
    """

    model_config = ConfigDict(extra="forbid")

    Elevation: float = Field(..., description="Elevation in meters (training range guidance: 1859–3858).")
    Aspect: float = Field(..., description="Aspect in degrees azimuth (training range guidance: 0–360).")
    Slope: float = Field(..., description="Slope in degrees (training range guidance: 0–66).")
    Horizontal_Distance_To_Hydrology: float = Field(
        ..., description="Horizontal distance to nearest surface water features in meters."
    )
    Vertical_Distance_To_Hydrology: float = Field(
        ..., description="Vertical distance to nearest surface water features in meters."
    )
    Horizontal_Distance_To_Roadways: float = Field(
        ..., description="Horizontal distance to nearest roadway in meters."
    )
    Hillshade_9am: float = Field(..., description="Hillshade index at 9am, summer solstice (0–255).")
    Hillshade_Noon: float = Field(..., description="Hillshade index at noon, summer solstice (0–255).")
    Hillshade_3pm: float = Field(..., description="Hillshade index at 3pm, summer solstice (0–255).")
    Horizontal_Distance_To_Fire_Points: float = Field(
        ..., description="Horizontal distance to nearest wildfire ignition points in meters."
    )
    Wilderness_Area: int | str = Field(
        ...,
        description="Wilderness area identifier (integer 1–4) or documented area name.",
    )
    Soil_Type: int | str = Field(
        ...,
        description="Soil type identifier (integer 1–40) or documented USFS soil type name.",
    )

    @field_validator(
        "Elevation",
        "Aspect",
        "Slope",
        "Horizontal_Distance_To_Hydrology",
        "Vertical_Distance_To_Hydrology",
        "Horizontal_Distance_To_Roadways",
        "Hillshade_9am",
        "Hillshade_Noon",
        "Hillshade_3pm",
        "Horizontal_Distance_To_Fire_Points",
        mode="before",
    )
    @classmethod
    def validate_continuous(cls, value: Any, info) -> float:
        return _check_finite_number(value, info.field_name)

    @field_validator("Wilderness_Area", "Soil_Type", mode="before")
    @classmethod
    def reject_bool_choice(cls, value: Any, info) -> int | str:
        if isinstance(value, bool):
            raise ValueError(f"{info.field_name} must be an integer ID or documented name, not boolean.")
        if isinstance(value, float):
            if math.isfinite(value) and value.is_integer():
                return int(value)
            raise ValueError(f"{info.field_name} must be an integer ID or documented name.")
        if not isinstance(value, (int, str)):
            raise ValueError(f"{info.field_name} must be an integer ID or documented name.")
        if isinstance(value, str) and not value.strip():
            raise ValueError(f"{info.field_name} must not be empty.")
        return value


class ClassificationValidationInfo(BaseModel):
    encoding_used: str = "user_facing_to_54_features"
    encoder: str = "src.classification.features.encode_user_record"
    encoded_feature_count: int = 54
    continuous_ranges_source: str = "models/classification/metadata.json#input_schema.continuous_feature_ranges"
    wilderness_area_id: int
    wilderness_area_name: str
    soil_type_id: int
    soil_type_name: str


class ClassificationPredictResponse(BaseModel):
    project: Literal["classification"] = "classification"
    model_name: str
    predicted_class_id: int | None
    predicted_label: str
    predictions: list[str]
    n: int
    probabilities: dict[str, float] | None = Field(
        default=None,
        description="Per-class probabilities from model.predict_proba() aligned to model.classes_, when available.",
    )
    probabilities_note: str
    validation: ClassificationValidationInfo
    artifact_sha256: str
    elapsed_ms: float
    timing_note: str
