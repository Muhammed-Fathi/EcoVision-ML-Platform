"""Common Pydantic schemas and structured API error types."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

from backend.config import ProjectId


class ErrorDetail(BaseModel):
    code: str = Field(..., description="Stable machine-readable error code.")
    message: str = Field(..., description="Safe human-readable error message.")
    details: Any | None = Field(
        default=None,
        description="Optional structured details (for example, field validation errors).",
    )


class ErrorResponse(BaseModel):
    error: ErrorDetail


class ApiError(Exception):
    """Base structured HTTP error translated by FastAPI exception handlers."""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        details: Any | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details


class NotFoundError(ApiError):
    def __init__(self, message: str, *, code: str = "NOT_FOUND", details: Any | None = None) -> None:
        super().__init__(status_code=404, code=code, message=message, details=details)


class ValidationApiError(ApiError):
    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR", details: Any | None = None) -> None:
        super().__init__(status_code=422, code=code, message=message, details=details)


class PayloadTooLargeError(ApiError):
    def __init__(self, message: str, *, details: Any | None = None) -> None:
        super().__init__(status_code=413, code="PAYLOAD_TOO_LARGE", message=message, details=details)


class UnsupportedMediaTypeError(ApiError):
    def __init__(self, message: str, *, details: Any | None = None) -> None:
        super().__init__(
            status_code=415,
            code="UNSUPPORTED_MEDIA_TYPE",
            message=message,
            details=details,
        )


class ArtifactUnavailableError(ApiError):
    def __init__(
        self,
        message: str,
        *,
        code: str = "ARTIFACT_UNAVAILABLE",
        details: Any | None = None,
    ) -> None:
        super().__init__(status_code=503, code=code, message=message, details=details)


class ServiceBusyError(ApiError):
    def __init__(self, message: str, *, details: Any | None = None) -> None:
        super().__init__(status_code=503, code="SERVICE_BUSY", message=message, details=details)


class PathSecurityError(ApiError):
    def __init__(self, message: str) -> None:
        super().__init__(status_code=400, code="INVALID_ASSET_NAME", message=message)


class HealthLiveResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str = "ecovision-backend"
    api_version: str


class ProjectReadiness(BaseModel):
    project: ProjectId
    ready: bool
    status: str
    model_exists: bool
    metadata_exists: bool
    metadata_valid: bool
    expected_sha256: str
    actual_sha256: str | None = None
    sha256_match: bool | None = None
    expected_size_bytes: int
    actual_size_bytes: int | None = None
    size_match: bool | None = None
    artifact_path: str
    metadata_path: str
    model_name: str | None = None
    model_class: str | None = None
    task_type: str | None = None
    verified_at_utc: str | None = None
    verification_duration_ms: float | None = None
    errors: list[str] = Field(default_factory=list)


class HealthReadyResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    ready: bool
    api_version: str
    inference_loading_mode: str = (
        "per_request_joblib_load (existing src.*.inference modules reload the artifact on each predict call)"
    )
    max_concurrent_inferences: int
    projects: dict[ProjectId, ProjectReadiness]


class FigureAsset(BaseModel):
    asset_id: str
    filename: str
    url: str
    size_bytes: int
    media_type: str = "image/png"


class ModelSummary(BaseModel):
    project: ProjectId
    phase: str
    title: str
    task_type: str | None
    model_name: str | None
    model_class: str | None
    ready: bool
    artifact_status: str
    required_model_families: int
    evaluated_model_families: int
    selection_metric: str
    artifact_path: str
    artifact_sha256_expected: str
    artifact_size_bytes_expected: int
    headline_validation_metrics: dict[str, Any]
    headline_test_metrics: dict[str, Any]


class ModelsListResponse(BaseModel):
    total_projects: int
    total_required_model_families: int
    total_evaluated_model_families: int
    models: list[ModelSummary]


class ModelDetailResponse(BaseModel):
    project: ProjectId
    phase: str
    title: str
    task_type: str
    model_name: str
    model_library: str | None = None
    model_class: str | None = None
    target: str
    random_state: int | None = None
    training_notebook: str | None = None
    trained_at: str | None = None
    training_source_revision: str | None = None
    artifact_publication_revision: str | None = None
    dataset_manifest: str | None = None
    feature_count: int | None = None
    class_count: int | None = None
    selected_hyperparameters: dict[str, Any] | None = None
    selection_metric: str
    has_predict_proba: bool | None = None
    confidence_policy: str | None = None
    artifact: ProjectReadiness
    validation_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    notes: str | None = None
    limitations: list[str]
    figures: list[FigureAsset]


class ModelSchemaResponse(BaseModel):
    project: ProjectId
    task_type: str
    model_name: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    extra: dict[str, Any] = Field(default_factory=dict)


class ModelMetricsResponse(BaseModel):
    project: ProjectId
    model_name: str
    selection_metric: str
    validation: dict[str, Any]
    test: dict[str, Any]
    additional_populations: dict[str, Any] = Field(default_factory=dict)
    reference_baselines: dict[str, Any] = Field(default_factory=dict)
    cross_check: dict[str, Any]
    limitations: list[str]


class ModelComparisonResponse(BaseModel):
    project: ProjectId
    phase: str
    required_model_families: int
    evaluated_model_families: int
    selected_model: str | None
    selection_metric: str
    models: list[dict[str, Any]]
    reference_baselines: list[dict[str, Any]] = Field(default_factory=list)
    source_file: str
    notes: list[str] = Field(default_factory=list)


class DatasetSummary(BaseModel):
    project: ProjectId
    phase: str
    dataset_name: str
    source_url: str | None
    license: str | None
    record_count_before: int | None
    record_count_after: int | None
    train_count: int | None
    validation_count: int | None
    test_count: int | None
    split_strategy: str | None


class DatasetsListResponse(BaseModel):
    total_datasets: int
    datasets: list[DatasetSummary]


class DatasetDetailResponse(BaseModel):
    project: ProjectId
    phase: str
    dataset_name: str
    source_url: str | None
    license: str | None
    attribution: dict[str, Any]
    acquisition: dict[str, Any]
    counts: dict[str, Any]
    preprocessing_summary: list[Any]
    split_strategy: str | None
    manifest_summary: dict[str, Any]
    limitations: list[str]
    figures: list[FigureAsset]


class DatasetQualityResponse(BaseModel):
    project: ProjectId
    source_file: str
    dataset_name: str | None
    source_url: str | None
    record_count_before: int | None
    record_count_after: int | None
    missing_values_before: Any
    missing_values_after: Any
    duplicate_count_before: Any
    duplicate_count_after: Any
    steps: list[Any]
    notes: Any
    details: dict[str, Any]


class DatasetSplitsResponse(BaseModel):
    project: ProjectId
    source_file: str
    strategy: str | None
    random_state: int | None
    train_count: int | None
    validation_count: int | None
    test_count: int | None
    total_count: int | None
    details: dict[str, Any]
    grouping_audit_summary: dict[str, Any] | None = None
    limitations: list[str]


class DatasetExamplesResponse(BaseModel):
    project: ProjectId
    source_file: str
    count: int
    examples: list[dict[str, Any]]
    notes: list[str] = Field(default_factory=list)
