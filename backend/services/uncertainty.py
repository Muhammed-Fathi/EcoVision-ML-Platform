"""Isolated, reversible A5.1 CP03 image uncertainty presentation governance.

Design invariants:
- Disabled by default (``Settings.experimental_image_uncertainty_enabled=False``).
- Never modifies, retrains, or replaces any model artifact or CP01/CP02 evidence file.
- Never mutates ``uncertainty_policy_candidate.json`` (keeps ``"enabled": false`` and
  ``"status": "CANDIDATE_PENDING_CENTRAL_REVIEW"`` intact on disk).
- Binds experimental activation strictly to the verified CP02 model, metadata,
  feature configuration, validation split digest, validation report, and
  per-example predictions CSV SHA-256 identities.
- Uses ONLY the qualified global scalar threshold (``0.20``). Rejects
  class-specific thresholds, threshold drift, missing/corrupt bindings, and
  non-validation provenance safely.
- Treats raw Random Forest vote fractions strictly as uncalibrated scores — never
  as calibrated disease probabilities or validated out-of-distribution (OOD)
  detection.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from backend.config import (
    PROJECT_SPECS,
    Settings,
)
from backend.schemas.common import ArtifactUnavailableError
from backend.schemas.images import (
    ImageUncertaintyAssessment,
    ImageUncertaintyPolicySchema,
    ImageUncertaintyValidationSummary,
)
from src.images import features as img_features

POLICY_SCHEMA_VERSION = "a5.1-uncertainty-policy-v1"
EXPECTED_EVALUATOR_VERSION = "a5.1-image-confidence-evaluator-v1"
EXPECTED_POLICY_STATUS = "CANDIDATE_PENDING_CENTRAL_REVIEW"
EXPECTED_THRESHOLD_STATUS = "FEASIBLE_THRESHOLD_SELECTED"
QUALIFIED_GLOBAL_THRESHOLD = 0.20

_FORBIDDEN_THRESHOLD_KEYS: frozenset[str] = frozenset(
    {
        "class_thresholds",
        "per_class_thresholds",
        "class_specific_thresholds",
        "class_threshold_overrides",
    }
)

_HASH_CHUNK_BYTES = 1024 * 1024

SCIENTIFIC_UNCERTAINTY_DISCLOSURES: tuple[str, ...] = (
    "Baseline validation accuracy is 80.92% (3,430/4,239). At global threshold 0.20, "
    "accepted-subset validation accuracy is 91.78% (2,903/3,163) with 74.62% coverage, "
    "25.38% abstention (1,076/4,239), and 260 accepted incorrect predictions. 91.78% is "
    "NOT universal disease classification accuracy.",
    "True-class limitations at t=0.20: 17/38 classes reach >=90% accepted accuracy, "
    "21/38 fall below 90%, 12/38 have <50% coverage, and 14/38 have small samples "
    "(support or accepted <30). Severe weak classes include Apple___Apple_scab (0/8), "
    "Apple___Cedar_apple_rust (0/2), Potato___healthy (0/1), Raspberry___healthy (2/7), "
    "Tomato___Early_blight (5/16), Corn Gray leaf spot (6/19), and Potato___Late_blight (2/6).",
    "Predicted-class limitations at t=0.20 (precision side): 3/38 classes have zero accepted "
    "predictions (Apple___Apple_scab, Apple___Cedar_apple_rust, Potato___healthy); 5/38 "
    "fall below 90% precision (Corn Northern Leaf Blight 82.81%, Soybean healthy 84.63%, "
    "Apple healthy 85.86%, Tomato Spider mites 86.32%, Tomato TYLCV 88.60%); 12/30 "
    "classes >=90% precision have fewer than 30 accepted predictions.",
    "Validation-based model selection previously chose random_forest over linear_svc and "
    "knn on this same 4,239-image validation partition.",
    "Prior CP03 and R1 runs exposed the held-out test partition (11,532 images); held-out "
    "test results are not independent external validation.",
    "PlantVillage consists of laboratory single-leaf images; inferred R2 sequence IDs are "
    "not verified physical leaf IDs.",
    "Scores are uncalibrated Random Forest vote fractions, NOT calibrated disease "
    "probabilities. The 0.20 threshold is a selective-prediction heuristic only — NOT "
    "validated out-of-distribution (OOD) detection or unsupported-species detection.",
    "Experimental uncertainty presentation is disabled by default; production policy "
    "activation is NOT authorized.",
)

# Exact CP02 verified aggregate metrics (immutable reference summary when policy loads).
VERIFIED_CP02_SUMMARY = ImageUncertaintyValidationSummary(
    selected_threshold=0.20,
    total_validation_count=4239,
    baseline_validation_accuracy=0.8091531021467328,
    accepted_count=3163,
    abstained_count=1076,
    accepted_correct=2903,
    accepted_incorrect=260,
    coverage=0.746167,
    abstention_rate=0.253833,
    accepted_subset_accuracy=0.9178,
    selective_risk=0.0822,
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _is_non_bool_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def is_valid_probability_score(value: Any) -> bool:
    """Return True strictly for finite non-boolean numeric scores within [0.0, 1.0]."""
    if not _is_finite_number(value):
        return False
    score = float(value)
    return 0.0 <= score <= 1.0


def extract_supported_plants(metadata: dict[str, Any]) -> tuple[str, ...]:
    """Derive sorted human-readable plant names strictly from model metadata."""
    class_details = metadata.get("class_details")
    if isinstance(class_details, dict) and class_details:
        plants = {
            str(entry["plant"]).strip()
            for entry in class_details.values()
            if isinstance(entry, dict) and isinstance(entry.get("plant"), str) and entry["plant"].strip()
        }
        if plants:
            return tuple(sorted(plants))
    class_names = metadata.get("class_names")
    if isinstance(class_names, list) and class_names:
        plants = {str(name).split("___", 1)[0].strip() for name in class_names if str(name).strip()}
        return tuple(sorted(plants))
    return ()


def extract_supported_class_count(metadata: dict[str, Any]) -> int:
    class_names = metadata.get("class_names")
    return len(class_names) if isinstance(class_names, list) else 0


@dataclass(frozen=True)
class LoadedPolicyBinding:
    """Immutable result of validating the experimental CP02 uncertainty policy binding."""

    experimental_enabled: bool
    policy_active: bool
    binding_valid: bool
    status: str
    threshold: float | None
    policy_path: Path
    policy_sha256: str | None
    policy_schema_version: str | None
    candidate_policy_file_enabled: bool | None
    candidate_policy_status: str | None
    validation_summary: ImageUncertaintyValidationSummary | None
    errors: tuple[str, ...]


def validate_uncertainty_policy_binding(
    *,
    settings: Settings,
    metadata: dict[str, Any],
    model_path: Path,
    metadata_path: Path,
    actual_model_sha256: str | None,
    actual_model_size_bytes: int | None,
) -> LoadedPolicyBinding:
    """Validate CP02 uncertainty policy JSON and all cryptographic/evidence bindings.

    When ``settings.experimental_image_uncertainty_enabled`` is ``False``,
    returns an inactive disabled binding without activating thresholding.
    When ``True``, every cryptographic hash, schema field, global scalar
    threshold rule, validation-only provenance flag, and sibling CP02 evidence
    file digest must match exactly; otherwise ``binding_valid=False`` and
    ``policy_active=False``.
    """
    policy_path = settings.resolved_image_uncertainty_policy_path
    spec = PROJECT_SPECS["images"]

    if not settings.experimental_image_uncertainty_enabled:
        return LoadedPolicyBinding(
            experimental_enabled=False,
            policy_active=False,
            binding_valid=True,
            status="DISABLED_BY_DEFAULT",
            threshold=None,
            policy_path=policy_path,
            policy_sha256=None,
            policy_schema_version=None,
            candidate_policy_file_enabled=False,
            candidate_policy_status=EXPECTED_POLICY_STATUS,
            validation_summary=VERIFIED_CP02_SUMMARY,
            errors=(),
        )

    errors: list[str] = []
    if not policy_path.is_file():
        return LoadedPolicyBinding(
            experimental_enabled=True,
            policy_active=False,
            binding_valid=False,
            status="INVALID_POLICY_BINDING",
            threshold=None,
            policy_path=policy_path,
            policy_sha256=None,
            policy_schema_version=None,
            candidate_policy_file_enabled=None,
            candidate_policy_status=None,
            validation_summary=None,
            errors=(f"Uncertainty policy file not found: {policy_path.name}",),
        )

    try:
        policy_bytes = policy_path.read_bytes()
        policy_sha256 = hashlib.sha256(policy_bytes).hexdigest()
        policy = json.loads(policy_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return LoadedPolicyBinding(
            experimental_enabled=True,
            policy_active=False,
            binding_valid=False,
            status="INVALID_POLICY_BINDING",
            threshold=None,
            policy_path=policy_path,
            policy_sha256=None,
            policy_schema_version=None,
            candidate_policy_file_enabled=None,
            candidate_policy_status=None,
            validation_summary=None,
            errors=(f"Uncertainty policy JSON could not be read or parsed: {exc}",),
        )

    if not isinstance(policy, dict):
        return LoadedPolicyBinding(
            experimental_enabled=True,
            policy_active=False,
            binding_valid=False,
            status="INVALID_POLICY_BINDING",
            threshold=None,
            policy_path=policy_path,
            policy_sha256=policy_sha256,
            policy_schema_version=None,
            candidate_policy_file_enabled=None,
            candidate_policy_status=None,
            validation_summary=None,
            errors=("Uncertainty policy JSON root must be an object/dict.",),
        )

    # 1. Governance & schema fields (candidate file must remain disabled on disk).
    schema_version = policy.get("schema_version")
    if schema_version != POLICY_SCHEMA_VERSION:
        errors.append(
            f"Unsupported policy schema_version {schema_version!r} (expected {POLICY_SCHEMA_VERSION!r})."
        )

    cand_status = policy.get("status")
    if cand_status != EXPECTED_POLICY_STATUS:
        errors.append(
            f"Unexpected candidate policy status {cand_status!r} (expected {EXPECTED_POLICY_STATUS!r})."
        )

    cand_enabled = policy.get("enabled")
    if cand_enabled is not False:
        errors.append(
            "Candidate policy file must keep 'enabled': false on disk; runtime experimental "
            "mode is controlled solely by ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED."
        )

    if policy.get("threshold_status") != EXPECTED_THRESHOLD_STATUS:
        errors.append(
            f"Unexpected threshold_status {policy.get('threshold_status')!r} "
            f"(expected {EXPECTED_THRESHOLD_STATUS!r})."
        )

    if policy.get("evaluator_version") != EXPECTED_EVALUATOR_VERSION:
        errors.append(
            f"Unexpected evaluator_version {policy.get('evaluator_version')!r} "
            f"(expected {EXPECTED_EVALUATOR_VERSION!r})."
        )

    forbidden_found = sorted(_FORBIDDEN_THRESHOLD_KEYS.intersection(policy.keys()))
    if forbidden_found:
        errors.append(f"Class-specific threshold keys are prohibited: {forbidden_found}.")

    raw_threshold = policy.get("selected_threshold")
    threshold: float | None = None
    if not is_valid_probability_score(raw_threshold):
        errors.append(
            f"Invalid selected_threshold {raw_threshold!r}: expected finite number in [0.0, 1.0]."
        )
    else:
        threshold = float(raw_threshold)
        if not math.isclose(threshold, QUALIFIED_GLOBAL_THRESHOLD, abs_tol=1e-12):
            errors.append(
                f"Unauthorized threshold {threshold!r}: only qualified global threshold "
                f"{QUALIFIED_GLOBAL_THRESHOLD:.2f} is authorized in CP03."
            )

    # 2. Model artifact & metadata bindings.
    policy_model_sha = str(policy.get("model_sha256", "")).lower()
    if policy_model_sha != spec.expected_artifact_sha256.lower():
        errors.append("Policy model_sha256 does not match the accepted A3 model hash.")
    if actual_model_sha256 is None or policy_model_sha != actual_model_sha256.lower():
        errors.append("Policy model_sha256 does not match the live verified model artifact.")
    if not _is_non_bool_int(policy.get("model_size_bytes")) or (
        policy.get("model_size_bytes") != spec.expected_artifact_size_bytes
    ):
        errors.append("Policy model_size_bytes does not match the accepted A3 model size.")
    if actual_model_size_bytes is None or policy.get("model_size_bytes") != actual_model_size_bytes:
        errors.append("Policy model_size_bytes does not match the live verified model artifact.")

    try:
        actual_metadata_sha256 = _sha256_file(metadata_path)
    except OSError as exc:
        actual_metadata_sha256 = ""
        errors.append(f"Failed to read metadata file for policy binding verification: {exc}")

    policy_metadata_sha = str(policy.get("metadata_sha256", "")).lower()
    if not actual_metadata_sha256 or policy_metadata_sha != actual_metadata_sha256.lower():
        errors.append("Policy metadata_sha256 does not match models/images/metadata.json.")

    # 3. Feature config binding derived directly from accepted metadata via src.images.features.
    try:
        expected_feature_cfg_sha = img_features.config_from_metadata(metadata).config_sha256()
    except (ValueError, TypeError) as exc:
        expected_feature_cfg_sha = ""
        errors.append(f"Failed to compute feature_config_sha256 from metadata: {exc}")

    policy_feature_sha = str(policy.get("feature_config_sha256", "")).lower()
    if not expected_feature_cfg_sha or policy_feature_sha != expected_feature_cfg_sha.lower():
        errors.append("Policy feature_config_sha256 does not match model feature configuration.")

    # 4. Validation split identity binding against results/images/split_summary.json.
    split_summary_path = settings.repo_root / "results" / "images" / "split_summary.json"
    if not split_summary_path.is_file():
        errors.append("results/images/split_summary.json is missing for split binding check.")
    else:
        try:
            split_summary = json.loads(split_summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            split_summary = {}
            errors.append(f"Failed to parse results/images/split_summary.json: {exc}")
        expected_split_digest = str(split_summary.get("split_assignment_digest_sha256", "")).lower()
        expected_val_count = split_summary.get("validation_count")
        policy_split_digest = str(policy.get("validation_split_digest_sha256", "")).lower()
        if not expected_split_digest or policy_split_digest != expected_split_digest:
            errors.append("Policy validation_split_digest_sha256 does not match split_summary.json.")
        if not _is_non_bool_int(policy.get("validation_count")) or (
            policy.get("validation_count") != expected_val_count
        ):
            errors.append("Policy validation_count does not match split_summary.json.")

    # 5. Sibling CP02 validation evidence file bindings (report JSON + predictions CSV).
    report_path = policy_path.parent / "validation_confidence_report.json"
    preds_path = policy_path.parent / "validation_predictions.csv"
    policy_report_sha = str(policy.get("risk_coverage_report_sha256", "")).lower()
    policy_preds_sha = str(policy.get("validation_predictions_csv_sha256", "")).lower()
    summary: ImageUncertaintyValidationSummary | None = None

    if not report_path.is_file():
        errors.append("Bound validation_confidence_report.json is missing alongside policy file.")
    else:
        try:
            actual_report_sha = _sha256_file(report_path)
            if policy_report_sha != actual_report_sha.lower():
                errors.append(
                    "Policy risk_coverage_report_sha256 does not match validation_confidence_report.json."
                )
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if not isinstance(report, dict):
                raise ValueError("Report root must be an object.")
            prov = report.get("provenance")
            selected = report.get("selected")
            parity = report.get("baseline_metric_parity")
            if not isinstance(prov, dict) or not isinstance(selected, dict) or not isinstance(parity, dict):
                raise ValueError("Report missing provenance, selected, or baseline_metric_parity object.")
            if report.get("status") != EXPECTED_THRESHOLD_STATUS:
                errors.append("Report status does not match FEASIBLE_THRESHOLD_SELECTED.")
            if report.get("evaluator_version") != EXPECTED_EVALUATOR_VERSION:
                errors.append("Report evaluator_version does not match expected version.")
            if prov.get("partition_used") != "validation_only" or prov.get("test_partition_used") is not False:
                errors.append("Report provenance must confirm validation_only with test_partition_used=false.")
            if parity.get("checked") is not True:
                errors.append("Report baseline_metric_parity.checked must be true.")
            for p_key, r_val in (
                ("model_sha256", prov.get("model_sha256")),
                ("metadata_sha256", prov.get("metadata_sha256")),
                ("feature_config_sha256", prov.get("feature_config_sha256")),
                ("validation_split_digest_sha256", prov.get("split_assignment_sha256")),
                ("validation_predictions_csv_sha256", report.get("validation_predictions_csv_sha256")),
            ):
                if str(policy.get(p_key, "")).lower() != str(r_val or "").lower():
                    errors.append(f"Report provenance mismatch for {p_key}.")
            if prov.get("validation_count") != policy.get("validation_count"):
                errors.append("Report provenance validation_count disagrees with policy.")

            policy_sel = policy.get("validation_metrics_at_selected")
            if not isinstance(policy_sel, dict):
                errors.append("Policy missing validation_metrics_at_selected object.")
            else:
                for field_name in (
                    "threshold",
                    "total_count",
                    "accepted_count",
                    "abstained_count",
                    "accepted_correct",
                    "accepted_incorrect",
                    "coverage",
                    "accepted_accuracy",
                    "selective_risk",
                ):
                    if policy_sel.get(field_name) != selected.get(field_name):
                        errors.append(
                            f"Policy validation_metrics_at_selected.{field_name} disagrees with report."
                        )
                baseline_acc = (parity.get("computed") or {}).get("accuracy")
                if (
                    _is_non_bool_int(selected.get("total_count"))
                    and _is_non_bool_int(selected.get("accepted_count"))
                    and _is_non_bool_int(selected.get("abstained_count"))
                    and _is_non_bool_int(selected.get("accepted_correct"))
                    and _is_non_bool_int(selected.get("accepted_incorrect"))
                    and _is_finite_number(baseline_acc)
                    and _is_finite_number(selected.get("coverage"))
                    and _is_finite_number(selected.get("accepted_accuracy"))
                    and _is_finite_number(selected.get("selective_risk"))
                    and threshold is not None
                ):
                    total_n = int(selected["total_count"])
                    abstained_n = int(selected["abstained_count"])
                    summary = ImageUncertaintyValidationSummary(
                        selected_threshold=threshold,
                        total_validation_count=total_n,
                        baseline_validation_accuracy=float(baseline_acc),
                        accepted_count=int(selected["accepted_count"]),
                        abstained_count=abstained_n,
                        accepted_correct=int(selected["accepted_correct"]),
                        accepted_incorrect=int(selected["accepted_incorrect"]),
                        coverage=float(selected["coverage"]),
                        abstention_rate=round(abstained_n / total_n, 6) if total_n > 0 else 0.0,
                        accepted_subset_accuracy=float(selected["accepted_accuracy"]),
                        selective_risk=float(selected["selective_risk"]),
                    )
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"Bound validation_confidence_report.json invalid: {exc}")

    if not preds_path.is_file():
        errors.append("Bound validation_predictions.csv is missing alongside policy file.")
    else:
        try:
            actual_preds_sha = _sha256_file(preds_path)
            if policy_preds_sha != actual_preds_sha.lower():
                errors.append(
                    "Policy validation_predictions_csv_sha256 does not match validation_predictions.csv."
                )
        except OSError as exc:
            errors.append(f"Failed to hash validation_predictions.csv: {exc}")

    # Double-check live model file exists (defensive consistency check).
    if not model_path.is_file():
        errors.append("Model artifact file missing during policy binding verification.")

    if errors:
        return LoadedPolicyBinding(
            experimental_enabled=True,
            policy_active=False,
            binding_valid=False,
            status="INVALID_POLICY_BINDING",
            threshold=None,
            policy_path=policy_path,
            policy_sha256=policy_sha256,
            policy_schema_version=schema_version if isinstance(schema_version, str) else None,
            candidate_policy_file_enabled=cand_enabled if isinstance(cand_enabled, bool) else None,
            candidate_policy_status=cand_status if isinstance(cand_status, str) else None,
            validation_summary=None,
            errors=tuple(errors),
        )

    return LoadedPolicyBinding(
        experimental_enabled=True,
        policy_active=True,
        binding_valid=True,
        status="EXPERIMENTAL_ACTIVE",
        threshold=threshold,
        policy_path=policy_path,
        policy_sha256=policy_sha256,
        policy_schema_version=POLICY_SCHEMA_VERSION,
        candidate_policy_file_enabled=False,
        candidate_policy_status=EXPECTED_POLICY_STATUS,
        validation_summary=summary,
        errors=(),
    )


def require_valid_policy_if_enabled(binding: LoadedPolicyBinding) -> None:
    """Fail closed with HTTP 503 if experimental mode is enabled with invalid bindings."""
    if binding.experimental_enabled and not binding.binding_valid:
        raise ArtifactUnavailableError(
            "Experimental image uncertainty policy binding failed verification; "
            "prediction refused to avoid emitting an unguarded result.",
            code="POLICY_BINDING_INVALID",
            details={
                "policy_status": binding.status,
                "errors": list(binding.errors),
                "production_activation_authorized": False,
            },
        )


def evaluate_confidence_decision(
    *,
    raw_confidence: Any,
    binding: LoadedPolicyBinding,
    supported_plants: tuple[str, ...],
    supported_class_count: int,
) -> tuple[float | None, ImageUncertaintyAssessment]:
    """Evaluate a raw predicted confidence value under the validated binding.

    Returns ``(sanitized_confidence, uncertainty_assessment)``.
    Malformed, NaN, infinite, boolean, or out-of-range scores are ALWAYS
    sanitized to ``None`` so invalid numeric payloads never leak as confident
    results or crash JSON serialization.
    """
    if raw_confidence is None:
        sanitized_conf: float | None = None
        score_status = "missing"
    elif is_valid_probability_score(raw_confidence):
        sanitized_conf = float(raw_confidence)
        score_status = "valid"
    else:
        sanitized_conf = None
        score_status = "invalid"

    plants_list = list(supported_plants)

    if not binding.experimental_enabled:
        return (
            sanitized_conf,
            ImageUncertaintyAssessment(
                mode="disabled",
                policy_active=False,
                production_activation_authorized=False,
                candidate_policy_file_enabled=False,
                threshold=None,
                decision="not_evaluated",
                abstained=False,
                suppress_diagnosis=False,
                score_status=score_status,
                reason="policy_disabled_by_default",
                message=(
                    "Experimental uncertainty thresholding is disabled by default. "
                    "Raw uncalibrated model output is shown without abstention."
                ),
                supported_plants=plants_list,
                supported_class_count=supported_class_count,
                policy_binding_sha256=None,
                policy_schema_version=None,
                validation_summary=VERIFIED_CP02_SUMMARY,
            ),
        )

    require_valid_policy_if_enabled(binding)
    assert binding.threshold is not None
    threshold = binding.threshold

    if score_status == "missing":
        return (
            None,
            ImageUncertaintyAssessment(
                mode="experimental",
                policy_active=True,
                production_activation_authorized=False,
                candidate_policy_file_enabled=False,
                threshold=threshold,
                decision="abstained_invalid_score",
                abstained=True,
                suppress_diagnosis=True,
                score_status="missing",
                reason="missing_confidence_score",
                message=(
                    "Result withheld: model did not provide a raw confidence score. "
                    "No definitive plant disease diagnosis is issued."
                ),
                supported_plants=plants_list,
                supported_class_count=supported_class_count,
                policy_binding_sha256=binding.policy_sha256,
                policy_schema_version=binding.policy_schema_version,
                validation_summary=binding.validation_summary,
            ),
        )

    if score_status == "invalid":
        return (
            None,
            ImageUncertaintyAssessment(
                mode="experimental",
                policy_active=True,
                production_activation_authorized=False,
                candidate_policy_file_enabled=False,
                threshold=threshold,
                decision="abstained_invalid_score",
                abstained=True,
                suppress_diagnosis=True,
                score_status="invalid",
                reason="invalid_confidence_score",
                message=(
                    "Result withheld: raw model score was malformed, non-finite, or outside "
                    "[0, 1]. No definitive plant disease diagnosis is issued."
                ),
                supported_plants=plants_list,
                supported_class_count=supported_class_count,
                policy_binding_sha256=binding.policy_sha256,
                policy_schema_version=binding.policy_schema_version,
                validation_summary=binding.validation_summary,
            ),
        )

    assert sanitized_conf is not None
    if sanitized_conf < threshold:
        return (
            sanitized_conf,
            ImageUncertaintyAssessment(
                mode="experimental",
                policy_active=True,
                production_activation_authorized=False,
                candidate_policy_file_enabled=False,
                threshold=threshold,
                decision="abstained_low_confidence",
                abstained=True,
                suppress_diagnosis=True,
                score_status="valid",
                reason="score_below_threshold",
                message=(
                    f"Uncertain result: raw score ({sanitized_conf:.4f}) is below the "
                    f"experimental global threshold ({threshold:.2f}). No definitive "
                    "disease diagnosis is issued. Raw scores are uncalibrated and this "
                    "check does not prove out-of-distribution or unsupported-species detection."
                ),
                supported_plants=plants_list,
                supported_class_count=supported_class_count,
                policy_binding_sha256=binding.policy_sha256,
                policy_schema_version=binding.policy_schema_version,
                validation_summary=binding.validation_summary,
            ),
        )

    return (
        sanitized_conf,
        ImageUncertaintyAssessment(
            mode="experimental",
            policy_active=True,
            production_activation_authorized=False,
            candidate_policy_file_enabled=False,
            threshold=threshold,
            decision="accepted_prediction",
            abstained=False,
            suppress_diagnosis=False,
            score_status="valid",
            reason="score_at_or_above_threshold",
            message=(
                f"Experimental selective prediction: raw score ({sanitized_conf:.4f}) is at "
                f"or above the experimental global threshold ({threshold:.2f}). Accepted "
                "predictions are NOT guaranteed correct (260/3,163 accepted validation "
                "images were incorrect), scores are NOT calibrated probabilities, and "
                "unsupported species or field imagery are not validated."
            ),
            supported_plants=plants_list,
            supported_class_count=supported_class_count,
            policy_binding_sha256=binding.policy_sha256,
            policy_schema_version=binding.policy_schema_version,
            validation_summary=binding.validation_summary,
        ),
    )


def build_policy_schema(
    *,
    binding: LoadedPolicyBinding,
    metadata: dict[str, Any],
) -> ImageUncertaintyPolicySchema:
    """Build the read-only uncertainty policy summary exposed on /models/images/schema."""
    return ImageUncertaintyPolicySchema(
        mode="experimental" if binding.experimental_enabled else "disabled",
        experimental_enabled=binding.experimental_enabled,
        policy_active=binding.policy_active,
        binding_valid=binding.binding_valid,
        status=binding.status,
        production_activation_authorized=False,
        candidate_policy_file_enabled=binding.candidate_policy_file_enabled,
        threshold=binding.threshold,
        candidate_threshold=QUALIFIED_GLOBAL_THRESHOLD,
        policy_binding_sha256=binding.policy_sha256,
        policy_schema_version=binding.policy_schema_version,
        binding_errors=list(binding.errors),
        supported_plants=list(extract_supported_plants(metadata)),
        supported_class_count=extract_supported_class_count(metadata),
        validation_summary=binding.validation_summary,
        scientific_disclosures=list(SCIENTIFIC_UNCERTAINTY_DISCLOSURES),
    )
