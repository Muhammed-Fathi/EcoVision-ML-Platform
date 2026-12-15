"""Response schemas for A3 plant-disease image classification endpoints."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class ImagePredictionItem(BaseModel):
    class_id: int | None = None
    class_name: str | None = None
    label: str
    plant: str | None = None
    disease: str | None = None
    is_healthy: bool | None = None
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Raw predicted-class probability from predict_proba() when available, otherwise null.",
    )


class ImageMetadataInfo(BaseModel):
    format: str
    width: int
    height: int
    size_bytes: int


class ImagePreprocessingInfo(BaseModel):
    image_size: list[int]
    color_mode: str
    feature_extraction: str
    feature_dimension: int


class ImageUncertaintyValidationSummary(BaseModel):
    selected_threshold: float
    total_validation_count: int
    baseline_validation_accuracy: float
    accepted_count: int
    abstained_count: int
    accepted_correct: int
    accepted_incorrect: int
    coverage: float
    abstention_rate: float
    accepted_subset_accuracy: float
    selective_risk: float


class ImageUncertaintyAssessment(BaseModel):
    mode: Literal["disabled", "experimental"]
    policy_active: bool
    production_activation_authorized: Literal[False] = False
    candidate_policy_file_enabled: bool | None = None
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    decision: Literal[
        "not_evaluated",
        "accepted_prediction",
        "abstained_low_confidence",
        "abstained_invalid_score",
    ]
    abstained: bool
    suppress_diagnosis: bool
    score_status: Literal["valid", "missing", "invalid"]
    reason: str
    message: str
    supported_plants: list[str]
    supported_class_count: int
    policy_binding_sha256: str | None = None
    policy_schema_version: str | None = None
    validation_summary: ImageUncertaintyValidationSummary | None = None


class ImageUncertaintyPolicySchema(BaseModel):
    mode: Literal["disabled", "experimental"]
    experimental_enabled: bool
    policy_active: bool
    binding_valid: bool
    status: Literal["DISABLED_BY_DEFAULT", "EXPERIMENTAL_ACTIVE", "INVALID_POLICY_BINDING"]
    production_activation_authorized: Literal[False] = False
    candidate_policy_file_enabled: bool | None = None
    threshold: float | None = None
    candidate_threshold: float
    policy_binding_sha256: str | None = None
    policy_schema_version: str | None = None
    binding_errors: list[str] = Field(default_factory=list)
    supported_plants: list[str] = Field(default_factory=list)
    supported_class_count: int
    validation_summary: ImageUncertaintyValidationSummary | None = None
    scientific_disclosures: list[str] = Field(default_factory=list)


class ImagePredictResponse(BaseModel):
    project: Literal["images"] = "images"
    model_name: str
    prediction: ImagePredictionItem
    predictions: list[ImagePredictionItem]
    n: int
    image_info: ImageMetadataInfo
    preprocessing: ImagePreprocessingInfo
    confidence_note: str
    field_limitation: str
    artifact_sha256: str
    elapsed_ms: float
    timing_note: str
    uncertainty: ImageUncertaintyAssessment | None = None
