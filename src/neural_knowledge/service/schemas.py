"""Pydantic models for the CP00 v1 neural-knowledge REST contract."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Decision = Literal["supported", "uncertain", "unavailable"]
ScoreType = Literal["softmax_uncalibrated", "temperature_scaled_softmax"]
ServiceState = Literal["disabled", "missing", "invalid", "limited", "ready"]


class NeuralPrediction(BaseModel):
    class_id: int = Field(ge=0)
    class_name: str
    score: float = Field(ge=0.0, le=1.0)
    score_type: ScoreType


class SimilarCase(BaseModel):
    case_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    class_id: int = Field(ge=0)
    class_name: str
    cosine_similarity: float = Field(ge=-1.0, le=1.0)
    thumbnail_url: str | None = None


class Explanation(BaseModel):
    method: Literal["Grad-CAM"] = "Grad-CAM"
    status: Literal["ok", "unavailable"]
    overlay_png_base64: str | None = None
    reason: str | None = None


class Reasoning(BaseModel):
    reasons: list[str]
    applied_rules: list[str]


class NeuralPredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    schema_version: Literal["1.0"] = "1.0"
    model_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    decision: Decision
    prediction: NeuralPrediction | None
    similar_cases: list[SimilarCase]
    knowledge: dict[str, Any] | None
    explanation: Explanation
    reasoning: Reasoning
    limitations: list[str]


class ComponentStatus(BaseModel):
    status: Literal["ok", "missing", "invalid", "not_checked"]
    detail: str


class NeuralComponentsStatus(BaseModel):
    model: ComponentStatus
    case_index: ComponentStatus
    policy: ComponentStatus
    facts: ComponentStatus
    attribution: ComponentStatus


class NeuralStatusResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    schema_version: Literal["1.0"] = "1.0"
    experimental: Literal[True] = True
    enabled: bool
    state: ServiceState
    can_predict: bool
    model_sha256: str | None
    score_type: ScoreType | None
    max_upload_bytes: int
    thumbnails_available: bool
    components: NeuralComponentsStatus
    limitations: list[str]
