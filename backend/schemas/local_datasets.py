"""Pydantic schemas for opt-in, allowlisted local dataset browsing (CP04).

Security invariants:
- No schema ever exposes absolute local filesystem paths.
- Ground-truth labels/targets are strictly separated from model input payloads
  and from model predictions/evaluation metadata.
- Unknown split membership is explicitly represented as ``"unknown"``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from backend.schemas.classification import ClassificationPredictRequest
from backend.schemas.images import ImagePredictResponse
from backend.schemas.regression import RegressionPredictRequest

SplitLabel = Literal["train", "validation", "test", "unknown"]
AvailabilityReason = Literal[
    "ready",
    "disabled",
    "not_configured",
    "directory_not_found",
    "file_not_found",
    "invalid_layout",
    "symlink_rejected",
    "no_valid_records",
]


class LocalImageClassSummary(BaseModel):
    class_name: str
    plant: str
    disease: str
    label: str
    is_healthy: bool
    count: int


class LocalPlantGroupSummary(BaseModel):
    plant: str
    count: int
    classes: list[LocalImageClassSummary]


class LocalImageDatasetStatus(BaseModel):
    dataset: Literal["images"] = "images"
    dataset_name: str = "PlantVillage (raw/color)"
    enabled: bool
    configured: bool
    available: bool
    reason: AvailabilityReason
    config_env_var: str = "ECOVISION_LOCAL_PLANT_DATASET_DIR"
    message: str
    total_records: int = 0
    plant_count: int = 0
    class_count: int = 0
    splits_summary: dict[str, int] = Field(default_factory=dict)
    split_manifest_loaded: bool = False
    plants: list[LocalPlantGroupSummary] = Field(default_factory=list)
    browser_note: str = (
        "Browsers cannot force a native OS file picker to open an arbitrary local "
        "directory. This workspace uses a server-side allowlisted browser restricted "
        "to localhost access when explicitly configured."
    )


class LocalImageRecordSummary(BaseModel):
    record_id: str
    filename: str
    display_label: str
    class_name: str
    plant: str
    disease: str
    is_healthy: bool
    split: SplitLabel
    thumbnail_url: str


class LocalImageRecordsPage(BaseModel):
    items: list[LocalImageRecordSummary]
    offset: int
    limit: int
    total: int
    has_more: bool
    plant_filter: str | None = None
    class_filter: str | None = None
    split_filter: SplitLabel | None = None


class LocalImageRecordDetail(BaseModel):
    record: LocalImageRecordSummary
    position_in_scope: int
    total_in_scope: int
    prev_record_id: str | None = None
    next_record_id: str | None = None


class LocalImageSourceInfo(BaseModel):
    type: Literal["local_dataset"] = "local_dataset"
    dataset_name: str = "PlantVillage (local)"
    record_id: str
    display_label: str
    split: SplitLabel
    split_note: str


class LocalImageGroundTruth(BaseModel):
    class_name: str
    plant: str
    disease: str
    label: str
    is_healthy: bool


class LocalImageEvaluation(BaseModel):
    status: Literal["evaluated_match", "evaluated_mismatch", "withheld_abstained", "unavailable"]
    correct: bool | None = None
    note: str


class LocalImagePredictResponse(BaseModel):
    source: LocalImageSourceInfo
    ground_truth: LocalImageGroundTruth
    evaluation: LocalImageEvaluation
    prediction_response: ImagePredictResponse


class LocalAirQualityStationInfo(BaseModel):
    station: str
    total_rows: int
    valid_sequence_count: int
    observed_target_count: int
    first_valid_timestamp: str | None = None
    last_valid_timestamp: str | None = None
    split_counts: dict[str, int] = Field(default_factory=dict)


class LocalAirQualityStatus(BaseModel):
    dataset: Literal["regression"] = "regression"
    dataset_name: str = "Beijing Multi-Site Air Quality (PRSA)"
    enabled: bool
    configured: bool
    available: bool
    reason: AvailabilityReason
    config_env_var: str = "ECOVISION_LOCAL_AIR_QUALITY_DIR"
    message: str
    station_count: int = 0
    stations: list[LocalAirQualityStationInfo] = Field(default_factory=list)
    split_boundaries_loaded: bool = False
    historical_only_note: str = (
        "Historical archive testing only (2013–2017 Beijing stations). This model "
        "does not perform real-time forecasting and never receives t+1h target values."
    )


class LocalAirQualitySequenceResponse(BaseModel):
    source_type: Literal["local_dataset"] = "local_dataset"
    dataset_name: str = "Beijing Multi-Site Air Quality (local)"
    record_id: str
    station: str
    issuance_timestamp: str
    target_timestamp: str
    split: SplitLabel
    split_note: str
    actual_next_hour_pm25: float | None = None
    has_observed_target: bool
    prev_timestamp: str | None = None
    next_timestamp: str | None = None
    input: RegressionPredictRequest


class LocalForestClassCount(BaseModel):
    class_id: int
    label: str
    count: int


class LocalForestDatasetStatus(BaseModel):
    dataset: Literal["classification"] = "classification"
    dataset_name: str = "UCI Covertype"
    enabled: bool
    configured: bool
    available: bool
    reason: AvailabilityReason
    config_env_var: str = "ECOVISION_LOCAL_FOREST_DATA_PATH"
    message: str
    total_records: int = 0
    class_counts: list[LocalForestClassCount] = Field(default_factory=list)
    split_note: str = (
        "Per-row Covertype split manifest is not committed in this repository. "
        "Split membership is explicitly reported as unknown rather than inferred."
    )


class LocalForestGroundTruth(BaseModel):
    class_id: int
    label: str


class LocalForestRecordResponse(BaseModel):
    source_type: Literal["local_dataset"] = "local_dataset"
    dataset_name: str = "UCI Covertype (local)"
    record_id: int
    split: SplitLabel = "unknown"
    split_note: str
    position_in_scope: int
    total_in_scope: int
    prev_record_id: int | None = None
    next_record_id: int | None = None
    cover_type_filter: int | None = None
    ground_truth: LocalForestGroundTruth
    input: ClassificationPredictRequest
