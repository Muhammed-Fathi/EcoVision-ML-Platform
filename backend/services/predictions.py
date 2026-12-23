"""Inference orchestration service delegating to accepted src.*.inference modules.

Design invariants:
- Never reimplements preprocessing, feature engineering, or one-hot encoding.
- Never caches/monkeypatches loaded Joblib artifacts inside existing inference modules.
- Guards CPU/RAM-intensive inference calls with a bounded semaphore and timeout.
- Validates uploaded image bytes strictly (bounded read, empty check, format allowlist,
  pixel budget, decompression-bomb protection, corrupt payload rejection).
- Records actual end-to-end call timings including per-request artifact loading.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import io
import threading
import time
from typing import Any, Callable
import warnings

import anyio
from fastapi import UploadFile
from PIL import Image

from backend.config import (
    ALLOWED_IMAGE_FORMATS,
    ALLOWED_IMAGE_MIME_TYPES,
    Settings,
)
from backend.schemas.classification import (
    ClassificationPredictRequest,
    ClassificationPredictResponse,
    ClassificationValidationInfo,
)
from backend.schemas.common import (
    ArtifactUnavailableError,
    PayloadTooLargeError,
    ServiceBusyError,
    UnsupportedMediaTypeError,
    ValidationApiError,
)
from backend.schemas.images import (
    ImageMetadataInfo,
    ImagePredictResponse,
    ImagePredictionItem,
    ImagePreprocessingInfo,
)
from backend.schemas.regression import RegressionPredictRequest, RegressionPredictResponse
from backend.services.artifacts import ArtifactRegistry
from backend.services.uncertainty import (
    evaluate_confidence_decision,
    extract_supported_class_count,
    extract_supported_plants,
    require_valid_policy_if_enabled,
    validate_uncertainty_policy_binding,
)
from src.classification import features as clf_features
from src.classification import inference as clf_inference
from src.images import inference as img_inference
from src.regression import features as reg_features
from src.regression import inference as reg_inference

_UPLOAD_CHUNK_BYTES = 64 * 1024  # 64 KiB bounded read chunks

IMAGE_CONFIDENCE_NOTE = (
    "Confidence is the raw predicted-class probability from model.predict_proba() "
    "aligned to model.classes_ when available (null otherwise). Decision scores are "
    "never converted into probabilities. Probabilities are NOT calibrated certainty."
)

IMAGE_FIELD_LIMITATION = (
    "Evaluated on laboratory-style PlantVillage images with controlled backgrounds "
    "and lighting. This model is NOT independently validated for real agricultural "
    "field conditions."
)

CLASSIFICATION_PROBA_NOTE = (
    "Per-class probabilities come directly from model.predict_proba() aligned to "
    "model.classes_ when available (null otherwise). Probabilities are NOT calibrated "
    "certainty."
)


@dataclass(frozen=True)
class ValidatedImageUpload:
    raw_bytes: bytes
    image_format: str
    width: int
    height: int
    size_bytes: int


class PredictionService:
    """Thread-safe prediction coordinator with bounded concurrency."""

    def __init__(self, registry: ArtifactRegistry, settings: Settings) -> None:
        self.registry = registry
        self.settings = settings
        self._semaphore = threading.BoundedSemaphore(settings.max_concurrent_inferences)

    @property
    def inference_slot(self) -> threading.BoundedSemaphore:
        """Public shared inference-concurrency slot (CP05A conflict G).

        Other in-process services (for example the experimental neural
        knowledge service) acquire this slot instead of reaching for the
        private ``_semaphore``. Acquiring/releasing it counts against the same
        ``max_concurrent_inferences`` limit as classical inference.
        """
        return self._semaphore

    def _run_guarded(self, fn: Callable[[], dict[str, Any]]) -> tuple[dict[str, Any], float]:
        acquired = self._semaphore.acquire(timeout=self.settings.inference_timeout_seconds)
        if not acquired:
            raise ServiceBusyError(
                "Inference service is busy handling another request. Please retry shortly.",
                details={"max_concurrent_inferences": self.settings.max_concurrent_inferences},
            )
        t0 = time.perf_counter()
        try:
            result = fn()
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return result, elapsed_ms
        except FileNotFoundError as exc:
            raise ArtifactUnavailableError(
                "Required model artifact or metadata file is unavailable.",
                details={"reason": str(exc)},
            ) from exc
        except (ValueError, TypeError) as exc:
            raise ValidationApiError(str(exc), code="INVALID_INPUT") from exc
        finally:
            self._semaphore.release()

    def predict_regression(self, request: RegressionPredictRequest) -> RegressionPredictResponse:
        paths, _metadata, readiness = self.registry.require_ready("regression")
        payload = request.model_dump(mode="python")

        # Parse issuance timestamp using the existing A1 Beijing-time normalizer
        # so issuance/forecast timestamps match model feature construction exactly.
        try:
            issuance_dt = reg_features._to_beijing_naive(payload["timestamp"], field="timestamp")
        except (ValueError, TypeError) as exc:
            raise ValidationApiError(str(exc), code="INVALID_TIMESTAMP") from exc
        forecast_dt = issuance_dt + timedelta(hours=1)

        raw_result, elapsed_ms = self._run_guarded(
            lambda: reg_inference.predict(
                payload,
                model_path=paths.model_path,
                metadata_path=paths.metadata_path,
            )
        )
        preds = [float(v) for v in raw_result["predictions"]]
        return RegressionPredictResponse(
            model_name=raw_result["model_name"],
            station=payload["station"],
            issuance_timestamp=issuance_dt.strftime("%Y-%m-%d %H:%M:%S"),
            forecast_timestamp=forecast_dt.strftime("%Y-%m-%d %H:%M:%S"),
            timezone=reg_features.BEIJING_TZ_NAME,
            horizon_hours=1,
            prediction=preds[0],
            predictions=preds,
            units="ug/m^3",
            n=int(raw_result["n"]),
            history_hours_used=reg_features.HISTORY_HOURS,
            artifact_sha256=readiness.actual_sha256 or readiness.expected_sha256,
            elapsed_ms=elapsed_ms,
            timing_note=(
                "Includes per-request Joblib artifact load and causal feature engineering "
                "inside src.regression.inference.predict."
            ),
        )

    def predict_classification(
        self, request: ClassificationPredictRequest
    ) -> ClassificationPredictResponse:
        paths, metadata, readiness = self.registry.require_ready("classification")
        payload = request.model_dump(mode="python")

        # Resolve wilderness/soil labels using the existing A2 choice resolver.
        try:
            wa_id = clf_features._resolve_choice(
                payload["Wilderness_Area"],
                clf_features.WILDERNESS_AREA_NAMES,
                "Wilderness_Area",
            )
            soil_id = clf_features._resolve_choice(
                payload["Soil_Type"],
                clf_features.SOIL_TYPE_NAMES,
                "Soil_Type",
            )
        except (ValueError, TypeError) as exc:
            raise ValidationApiError(str(exc), code="INVALID_CATEGORICAL_CHOICE") from exc

        raw_result, elapsed_ms = self._run_guarded(
            lambda: clf_inference.predict(
                payload,
                model_path=paths.model_path,
                metadata_path=paths.metadata_path,
            )
        )
        predicted_labels = [str(label) for label in raw_result["predictions"]]
        predicted_label = predicted_labels[0]

        # Derive actual class ID strictly from metadata's authoritative class_label_map.
        class_id: int | None = None
        label_map = metadata.get("class_label_map")
        if isinstance(label_map, dict):
            reverse = {str(lbl): key for key, lbl in label_map.items()}
            raw_id = reverse.get(predicted_label)
            if raw_id is not None:
                try:
                    class_id = int(raw_id)
                except (TypeError, ValueError):
                    class_id = None

        probabilities: dict[str, float] | None = None
        if "probabilities" in raw_result and raw_result["probabilities"]:
            probabilities = {
                str(k): float(v) for k, v in raw_result["probabilities"][0].items()
            }

        return ClassificationPredictResponse(
            model_name=raw_result["model_name"],
            predicted_class_id=class_id,
            predicted_label=predicted_label,
            predictions=predicted_labels,
            n=int(raw_result["n"]),
            probabilities=probabilities,
            probabilities_note=CLASSIFICATION_PROBA_NOTE,
            validation=ClassificationValidationInfo(
                encoding_used="user_facing_to_54_features",
                encoder="src.classification.features.encode_user_record",
                encoded_feature_count=len(metadata.get("feature_names", [])),
                continuous_ranges_source=(
                    "models/classification/metadata.json#input_schema.continuous_feature_ranges"
                ),
                wilderness_area_id=wa_id,
                wilderness_area_name=clf_features.WILDERNESS_AREA_NAMES[wa_id],
                soil_type_id=soil_id,
                soil_type_name=clf_features.SOIL_TYPE_NAMES[soil_id],
            ),
            artifact_sha256=readiness.actual_sha256 or readiness.expected_sha256,
            elapsed_ms=elapsed_ms,
            timing_note=(
                "Includes per-request Joblib artifact load and explicit 54-feature encoding "
                "inside src.classification.inference.predict."
            ),
        )

    async def read_and_validate_image_upload(self, upload: UploadFile) -> ValidatedImageUpload:
        """Read uploaded bytes with strict upper bounds and validate image integrity."""
        content_type = (upload.content_type or "").split(";", 1)[0].strip().lower()
        if content_type and content_type not in ALLOWED_IMAGE_MIME_TYPES:
            raise UnsupportedMediaTypeError(
                f"Unsupported upload content type {content_type!r}. "
                f"Upload a leaf image (JPEG, PNG, WEBP, BMP, or TIFF).",
                details={"allowed_content_types": sorted(ALLOWED_IMAGE_MIME_TYPES)},
            )

        max_bytes = self.settings.max_image_upload_bytes
        chunks: list[bytes] = []
        total = 0
        try:
            while True:
                chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise PayloadTooLargeError(
                        f"Uploaded image exceeds the API upload limit of {max_bytes} bytes "
                        f"({max_bytes // (1024 * 1024)} MiB).",
                        details={"max_upload_bytes": max_bytes},
                    )
                chunks.append(chunk)
        finally:
            await upload.close()

        raw_bytes = b"".join(chunks)
        if not raw_bytes:
            raise ValidationApiError(
                "Uploaded image file is empty (0 bytes).",
                code="EMPTY_UPLOAD",
            )

        # Run Pillow verification and full decode off the async event loop.
        return await anyio.to_thread.run_sync(self.validate_image_bytes, raw_bytes)

    def validate_image_bytes(self, raw_bytes: bytes) -> ValidatedImageUpload:
        """Validate image format, pixel budget, decompression bombs, and decodability."""
        max_pixels = self.settings.max_image_pixels
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    fmt = (img.format or "").upper()
                    width, height = img.size
                    if width <= 0 or height <= 0:
                        raise ValidationApiError(
                            f"Image has invalid dimensions {width}x{height}.",
                            code="CORRUPT_IMAGE",
                        )
                    if width * height > max_pixels:
                        raise PayloadTooLargeError(
                            f"Image dimensions {width}x{height} ({width * height} pixels) "
                            f"exceed the configured limit of {max_pixels} pixels.",
                            details={"max_image_pixels": max_pixels, "width": width, "height": height},
                        )
                    if fmt not in ALLOWED_IMAGE_FORMATS:
                        raise UnsupportedMediaTypeError(
                            f"Unsupported image format {fmt or 'UNKNOWN'!r}. "
                            f"Allowed formats: {sorted(ALLOWED_IMAGE_FORMATS)}.",
                            details={"allowed_formats": sorted(ALLOWED_IMAGE_FORMATS)},
                        )
                    img.verify()

                # Full decode pass catches truncated/corrupt pixel streams that verify() may miss.
                with Image.open(io.BytesIO(raw_bytes)) as img_decode:
                    img_decode.convert("RGB").load()
        except (PayloadTooLargeError, UnsupportedMediaTypeError, ValidationApiError):
            raise
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise PayloadTooLargeError(
                "Image rejected by decompression-bomb protection (decoded pixel count is too large).",
                details={"max_image_pixels": max_pixels},
            ) from exc
        except Exception as exc:
            raise ValidationApiError(
                "Uploaded bytes could not be decoded as a valid image.",
                code="CORRUPT_IMAGE",
            ) from exc

        return ValidatedImageUpload(
            raw_bytes=raw_bytes,
            image_format=fmt,
            width=width,
            height=height,
            size_bytes=len(raw_bytes),
        )

    def predict_images(self, validated: ValidatedImageUpload) -> ImagePredictResponse:
        paths, metadata, readiness = self.registry.require_ready("images")
        input_schema = metadata.get("input_schema", {})

        # Validate experimental uncertainty policy binding before running inference.
        # In default disabled mode this is a zero-I/O no-op returning policy_active=False.
        binding = validate_uncertainty_policy_binding(
            settings=self.settings,
            metadata=metadata,
            model_path=paths.model_path,
            metadata_path=paths.metadata_path,
            actual_model_sha256=readiness.actual_sha256,
            actual_model_size_bytes=readiness.actual_size_bytes,
        )
        require_valid_policy_if_enabled(binding)

        raw_result, elapsed_ms = self._run_guarded(
            lambda: img_inference.predict(
                validated.raw_bytes,
                model_path=paths.model_path,
                metadata_path=paths.metadata_path,
            )
        )

        supported_plants = extract_supported_plants(metadata)
        supported_class_count = extract_supported_class_count(metadata)
        items: list[ImagePredictionItem] = []
        primary_uncertainty = None
        for idx, entry in enumerate(raw_result["predictions"]):
            raw_conf = entry.get("confidence")
            sanitized_conf, assessment = evaluate_confidence_decision(
                raw_confidence=raw_conf,
                binding=binding,
                supported_plants=supported_plants,
                supported_class_count=supported_class_count,
            )
            if idx == 0:
                primary_uncertainty = assessment
            items.append(
                ImagePredictionItem(
                    class_id=entry.get("class_id"),
                    class_name=entry.get("class_name"),
                    label=str(entry["label"]),
                    plant=entry.get("plant"),
                    disease=entry.get("disease"),
                    is_healthy=entry.get("is_healthy"),
                    confidence=sanitized_conf,
                )
            )

        return ImagePredictResponse(
            model_name=raw_result["model_name"],
            prediction=items[0],
            predictions=items,
            n=int(raw_result["n"]),
            image_info=ImageMetadataInfo(
                format=validated.image_format,
                width=validated.width,
                height=validated.height,
                size_bytes=validated.size_bytes,
            ),
            preprocessing=ImagePreprocessingInfo(
                image_size=[int(v) for v in input_schema.get("image_size", [64, 64])],
                color_mode=str(input_schema.get("color_mode", "RGB")),
                feature_extraction=str(input_schema.get("feature_extraction", "hog_color_texture")),
                feature_dimension=int(input_schema.get("feature_dimension", 1808)),
            ),
            confidence_note=IMAGE_CONFIDENCE_NOTE,
            field_limitation=IMAGE_FIELD_LIMITATION,
            artifact_sha256=readiness.actual_sha256 or readiness.expected_sha256,
            elapsed_ms=elapsed_ms,
            timing_note=(
                "Includes per-request Joblib artifact load and 1808-d HOG/HSV/LBP/gray-stats "
                "feature extraction inside src.images.inference.predict."
            ),
            uncertainty=primary_uncertainty,
        )
