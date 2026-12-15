"""Read-only A3 validation confidence qualification & threshold sweep (A5.1 CP02).

Scientific invariants:
- Strictly read-only: NEVER trains, refits, tunes, or modifies any model, metadata,
  dataset, notebook, or tracked result file.
- Loads the frozen accepted model artifact ONCE and evaluates the accepted
  validation partition (4,239 images) in bounded batches via predict_proba().
- NEVER reads the held-out test partition for threshold selection.
- Verifies SHA-256 and size of model and metadata, feature_config digest,
  split_assignment digest, class mapping, exact validation count, and full-
  validation baseline metric parity against metadata.json before reporting any
  threshold recommendation.
- Prefers a cryptographically bound existing feature cache (with optional raw-
  image spot-checks including NTFS-vs-POSIX sort-divergent Cherry classes), and
  falls back to extracting features from raw validation images via the exact
  accepted src.images.features.extract_features implementation.
- Applies the predeclared validation-only risk/coverage rule verbatim:
    Select the threshold in {0.00, 0.05, ..., 0.95} achieving the greatest
    validation coverage among thresholds with accepted-subset accuracy >= 0.90
    and overall coverage >= 0.50. Break equal-coverage ties by preferring the
    lower threshold. Otherwise report NO_FEASIBLE_THRESHOLD.
- Outputs a CANDIDATE policy file marked pending central review; never alters
  backend outputs or auto-activates a threshold in the frontend.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

EVALUATOR_VERSION = "a5.1-image-confidence-evaluator-v1"

EXPECTED_MODEL_SHA256 = "fa520efffc1e9f701a4572f822b594e9c6c03812885b47767652c971ff7e7f13"
EXPECTED_MODEL_SIZE_BYTES = 90_406_263
EXPECTED_METADATA_SHA256 = "c8934aa31947ea58dc1f575b191768d39c1f619cb057633d918ac2bf3e64d9f0"
EXPECTED_SPLIT_DIGEST_SHA256 = "63878c9fc1f62e5a5f55e531e76140152eeceb009df8b9d1c7216b78c0fd9f87"
EXPECTED_FEATURE_CONFIG_SHA256 = "395274c56cadd26f2535297c7ae7af870c1633e6a634757dc9583e66bf198f02"
EXPECTED_SOURCE_REVISION = "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a"
EXPECTED_INVENTORY_DIGEST_SHA256 = "2ffd30e9502df7518ccf0481c6f6aa82ac8f478a538c8a27e48967abef7300ae"
EXPECTED_VALIDATION_COUNT = 4239
EXPECTED_ELIGIBLE_COUNT = 54284

PREDECLARED_THRESHOLDS: tuple[float, ...] = tuple(round(i * 0.05, 2) for i in range(20))
TARGET_MIN_ACCURACY = 0.90
TARGET_MIN_COVERAGE = 0.50
DECISION_RULE_TEXT = (
    "Select the threshold in 0.00..0.95 (step 0.05) achieving the greatest validation "
    "coverage among thresholds with accepted-subset accuracy >= 0.90 and overall "
    "coverage >= 0.50. If multiple thresholds have equal coverage, prefer the lower "
    "threshold. If no threshold meets both targets, report NO_FEASIBLE_THRESHOLD."
)

# Ensure repo imports work when invoked directly (`python scripts/qualify_image_confidence.py`).
_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_DEFAULT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEFAULT_REPO_ROOT))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> dict[str, float | None]:
    """Two-sided Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return {"lower": None, "upper": None}
    if successes < 0 or successes > total:
        raise ValueError(f"Invalid binomial counts: successes={successes}, total={total}.")
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return {
        "lower": round(max(0.0, center - margin), 6),
        "upper": round(min(1.0, center + margin), 6),
    }


def load_split_records(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Split manifest not found: {csv_path}")
    records: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required_cols = {"relative_path", "class_name", "leaf_group", "split", "cv_fold", "in_tuning_subset"}
        missing = required_cols - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Split manifest {csv_path} missing columns: {sorted(missing)}")
        for row in reader:
            records.append(
                {
                    "relative_path": row["relative_path"],
                    "class_name": row["class_name"],
                    "leaf_group": row["leaf_group"],
                    "group_source": row.get("group_source", ""),
                    "sequence_key": row.get("sequence_key", ""),
                    "split": row["split"],
                    "cv_fold": int(row["cv_fold"]),
                    "in_tuning_subset": str(row["in_tuning_subset"]).strip().lower() == "true",
                    "official_test_member": str(row.get("official_test_member", "false")).strip().lower() == "true",
                }
            )
    return records


def verify_split_records(
    records: Sequence[dict[str, Any]],
    *,
    expected_digest: str | None,
    expected_eligible_count: int | None,
    expected_validation_count: int | None,
    expected_class_names: Sequence[str],
) -> tuple[str, list[int]]:
    from src.images.dataset import split_assignment_digest

    if expected_eligible_count is not None and len(records) != expected_eligible_count:
        raise ValueError(
            f"Split manifest row count mismatch: got {len(records)}, expected {expected_eligible_count}."
        )
    rel_paths = [r["relative_path"] for r in records]
    if len(set(rel_paths)) != len(rel_paths):
        raise ValueError("Split manifest contains duplicate relative_path entries.")

    digest = split_assignment_digest(records)
    if expected_digest is not None and digest != expected_digest:
        raise ValueError(
            f"Split assignment digest mismatch: got {digest}, expected {expected_digest}."
        )

    valid_splits = {"train", "validation", "test"}
    bad_splits = sorted({r["split"] for r in records} - valid_splits)
    if bad_splits:
        raise ValueError(f"Unexpected split names in manifest: {bad_splits}")

    val_indices = [i for i, r in enumerate(records) if r["split"] == "validation"]
    if not val_indices:
        raise ValueError("Validation partition is empty.")
    if expected_validation_count is not None and len(val_indices) != expected_validation_count:
        raise ValueError(
            f"Validation partition count mismatch: got {len(val_indices)}, "
            f"expected {expected_validation_count}."
        )

    # Guard against accidental test/train substitution.
    if any(records[i]["split"] != "validation" for i in val_indices):
        raise AssertionError("Non-validation row entered validation indices.")

    allowed_classes = set(expected_class_names)
    unknown_classes = sorted({records[i]["class_name"] for i in val_indices} - allowed_classes)
    if unknown_classes:
        raise ValueError(
            f"Validation manifest contains classes absent from metadata.class_names: {unknown_classes}"
        )

    return digest, val_indices


def verify_model_and_metadata(
    *,
    model_path: Path,
    metadata_path: Path,
    strict_hashes: bool,
) -> tuple[dict[str, Any], str, int, str]:
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    model_size = model_path.stat().st_size
    model_sha = sha256_file(model_path)
    meta_sha = sha256_file(metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    if strict_hashes:
        if model_sha != EXPECTED_MODEL_SHA256:
            raise ValueError(
                f"Model SHA-256 mismatch: got {model_sha}, expected {EXPECTED_MODEL_SHA256}."
            )
        if model_size != EXPECTED_MODEL_SIZE_BYTES:
            raise ValueError(
                f"Model size mismatch: got {model_size} B, expected {EXPECTED_MODEL_SIZE_BYTES} B."
            )
        if meta_sha != EXPECTED_METADATA_SHA256:
            raise ValueError(
                f"Metadata SHA-256 mismatch: got {meta_sha}, expected {EXPECTED_METADATA_SHA256}."
            )
    else:
        recorded_sha = metadata.get("artifact_sha256")
        if recorded_sha and recorded_sha != model_sha:
            raise ValueError(
                f"Model SHA-256 {model_sha} does not match metadata artifact_sha256 {recorded_sha}."
            )

    if metadata.get("project") != "images":
        raise ValueError(f"Metadata project must be 'images'; got {metadata.get('project')!r}.")
    class_names = metadata.get("class_names")
    if not isinstance(class_names, list) or not class_names:
        raise ValueError("Metadata must provide a non-empty ordered 'class_names' list.")
    if len(set(class_names)) != len(class_names):
        raise ValueError("Metadata 'class_names' contains duplicate entries.")

    from src.images.features import config_from_metadata

    cfg = config_from_metadata(metadata)
    cfg_sha = cfg.config_sha256()
    if strict_hashes and cfg_sha != EXPECTED_FEATURE_CONFIG_SHA256:
        raise ValueError(
            f"Feature config SHA-256 mismatch: got {cfg_sha}, expected {EXPECTED_FEATURE_CONFIG_SHA256}."
        )
    declared_cfg_sha = metadata.get("feature_extraction", {}).get("config_sha256")
    if declared_cfg_sha and declared_cfg_sha != cfg_sha:
        raise ValueError(
            f"Computed feature config SHA-256 {cfg_sha} disagrees with metadata {declared_cfg_sha}."
        )

    return metadata, model_sha, model_size, meta_sha


def _select_spot_check_positions(records: Sequence[dict[str, Any]], val_indices: Sequence[int], limit: int) -> list[int]:
    """Select validation indices covering edge positions and NTFS/POSIX sort-divergent classes."""
    if limit <= 0 or not val_indices:
        return []
    chosen: list[int] = []
    seen: set[int] = set()

    def add(idx: int) -> None:
        if idx not in seen and len(chosen) < limit:
            seen.add(idx)
            chosen.append(idx)

    # First prioritize Cherry classes where NTFS case-insensitive sorting differs from ASCII sorting.
    for target_cls in (
        "Cherry_(including_sour)___healthy",
        "Cherry_(including_sour)___Powdery_mildew",
    ):
        matches = [idx for idx in val_indices if records[idx]["class_name"] == target_cls]
        for idx in matches[:2]:
            add(idx)

    # Spread remaining budget deterministically across the validation index list.
    remaining = limit - len(chosen)
    if remaining > 0:
        step = max(1, len(val_indices) // remaining)
        for pos in range(0, len(val_indices), step):
            add(val_indices[pos])
        add(val_indices[-1])

    return chosen


def _spot_check_cache_alignment(
    *,
    cached_matrix: np.ndarray,
    records: Sequence[dict[str, Any]],
    val_indices: Sequence[int],
    raw_data_dir: Path,
    feature_config: Any,
    spot_check_count: int,
) -> tuple[bool, dict[str, Any]]:
    from src.images.features import extract_features

    positions = _select_spot_check_positions(records, val_indices, spot_check_count)
    if not positions:
        return True, {"checked": 0, "skipped": True, "reason": "spot_check_count=0"}

    checked = 0
    max_abs_diff = 0.0
    mismatches: list[dict[str, Any]] = []
    for row_idx in positions:
        rel_path = records[row_idx]["relative_path"]
        img_path = raw_data_dir / Path(*rel_path.split("/"))
        if not img_path.exists():
            return False, {
                "checked": checked,
                "missing_image": str(img_path),
                "relative_path": rel_path,
            }
        fresh = extract_features(img_path, feature_config)
        cached_row = np.asarray(cached_matrix[row_idx], dtype=np.float32)
        diff = float(np.max(np.abs(fresh - cached_row)))
        max_abs_diff = max(max_abs_diff, diff)
        checked += 1
        if not np.allclose(fresh, cached_row, rtol=1e-5, atol=1e-5):
            mismatches.append({"row_idx": row_idx, "relative_path": rel_path, "max_abs_diff": diff})

    return (
        len(mismatches) == 0,
        {
            "checked": checked,
            "max_abs_diff": max_abs_diff,
            "mismatches": mismatches,
            "classes_checked": sorted({records[i]["class_name"] for i in positions}),
        },
    )


def load_validation_features(
    *,
    records: Sequence[dict[str, Any]],
    val_indices: Sequence[int],
    alt_records: Sequence[dict[str, Any]] | None,
    alt_val_indices: Sequence[int] | None,
    split_manifest_label: str,
    alt_manifest_label: str | None,
    manifest: dict[str, Any],
    feature_config: Any,
    feature_cache_dir: Path | None,
    raw_data_dir: Path | None,
    spot_check_count: int,
    require_cache: bool,
    n_workers: int,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Load validation feature rows from a verified cache, or extract directly from raw images."""
    from src.images.cache import binding_sha256, build_cache_binding, cache_paths, load_feature_cache
    from src.images.features import feature_dimension
    from src.images.pipeline import extract_feature_matrix

    dim = feature_dimension(feature_config)
    provenance: dict[str, Any] = {
        "source": None,
        "cache_dir": str(feature_cache_dir) if feature_cache_dir else None,
        "raw_data_dir": str(raw_data_dir) if raw_data_dir else None,
        "binding_sha256": None,
        "cache_binding_verified": False,
        "row_order_manifest": None,
        "spot_check": None,
        "fallback_reason": None,
    }

    cache_attempt_error: str | None = None
    if feature_cache_dir is not None:
        binding = build_cache_binding(manifest=manifest, feature_config=feature_config, records=list(records))
        b_sha = binding_sha256(binding)
        paths = cache_paths(feature_cache_dir, binding)
        provenance["binding_sha256"] = b_sha
        provenance["expected_cache_file"] = paths["features"].name

        loaded = load_feature_cache(feature_cache_dir, binding, mmap_mode="r")
        if loaded is None:
            cache_attempt_error = f"Cache missing or binding mismatch at {paths['features']}"
        else:
            cached_matrix, cache_meta = loaded
            if cached_matrix.shape != (len(records), dim):
                cache_attempt_error = (
                    f"Cache shape mismatch: got {cached_matrix.shape}, expected {(len(records), dim)}"
                )
            else:
                candidates: list[tuple[str, Sequence[dict[str, Any]], Sequence[int]]] = [
                    (split_manifest_label, records, val_indices)
                ]
                if alt_records is not None and alt_val_indices is not None and alt_manifest_label:
                    candidates.append((alt_manifest_label, alt_records, alt_val_indices))

                if raw_data_dir is not None and raw_data_dir.exists() and spot_check_count > 0:
                    matched = None
                    spot_logs: list[dict[str, Any]] = []
                    for label, cand_records, cand_val_idx in candidates:
                        ok, spot = _spot_check_cache_alignment(
                            cached_matrix=cached_matrix,
                            records=cand_records,
                            val_indices=cand_val_idx,
                            raw_data_dir=raw_data_dir,
                            feature_config=feature_config,
                            spot_check_count=spot_check_count,
                        )
                        spot_logs.append({"manifest": label, "ok": ok, **spot})
                        if ok:
                            matched = (label, cand_records, cand_val_idx, spot)
                            break
                    if matched is not None:
                        label, cand_records, cand_val_idx, spot = matched
                        X_val = np.asarray(cached_matrix[list(cand_val_idx)], dtype=np.float32)
                        if not np.all(np.isfinite(X_val)):
                            raise ValueError("Cached validation feature matrix contains non-finite values.")
                        provenance.update(
                            {
                                "source": "verified_feature_cache",
                                "cache_binding_verified": True,
                                "row_order_manifest": label,
                                "cache_meta_n_records": cache_meta.get("n_records"),
                                "spot_check": {"status": "PASS", **spot, "attempts": spot_logs},
                            }
                        )
                        val_records = [cand_records[i] for i in cand_val_idx]
                        return X_val, val_records, provenance
                    cache_attempt_error = f"Raw-image spot-check failed for all manifest orders: {spot_logs}"
                else:
                    X_val = np.asarray(cached_matrix[list(val_indices)], dtype=np.float32)
                    if not np.all(np.isfinite(X_val)):
                        raise ValueError("Cached validation feature matrix contains non-finite values.")
                    provenance.update(
                        {
                            "source": "verified_feature_cache_no_raw_spot_check",
                            "cache_binding_verified": True,
                            "row_order_manifest": split_manifest_label,
                            "cache_meta_n_records": cache_meta.get("n_records"),
                            "spot_check": {
                                "status": "SKIPPED_NO_RAW_DATA_DIR",
                                "note": "Row alignment will still be verified via full-validation baseline metric parity.",
                            },
                        }
                    )
                    val_records = [records[i] for i in val_indices]
                    return X_val, val_records, provenance

    if require_cache:
        raise RuntimeError(cache_attempt_error or "Feature cache required but --feature-cache-dir was not supplied.")

    if raw_data_dir is None or not raw_data_dir.exists():
        raise FileNotFoundError(
            "Neither a valid feature cache nor an accessible --raw-data-dir is available. "
            f"Cache check: {cache_attempt_error}; raw_data_dir: {raw_data_dir}"
        )

    provenance["fallback_reason"] = cache_attempt_error or "No --feature-cache-dir provided"
    val_records = [records[i] for i in val_indices]
    rel_paths = [r["relative_path"] for r in val_records]
    for rel in rel_paths:
        p = raw_data_dir / Path(*rel.split("/"))
        if not p.exists():
            raise FileNotFoundError(f"Missing raw validation image: {p}")

    started = time.perf_counter()
    X_val = extract_feature_matrix(
        raw_data_dir,
        rel_paths,
        feature_config,
        n_workers=n_workers,
        progress=True,
    )
    elapsed = time.perf_counter() - started
    if not np.all(np.isfinite(X_val)):
        raise ValueError("Extracted validation features contain non-finite values.")
    provenance.update(
        {
            "source": "direct_raw_image_extraction",
            "extraction_seconds": round(elapsed, 3),
            "row_order_manifest": split_manifest_label,
        }
    )
    return X_val, val_records, provenance


def validate_confidence_array(confidences: np.ndarray) -> np.ndarray:
    arr = np.asarray(confidences, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D confidence array, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError("Confidence array is empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Confidence array contains non-finite values (NaN/Inf).")
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError("Confidence array contains values outside [0.0, 1.0].")
    return arr


def run_batch_inference(
    *,
    model_path: Path,
    X_val: np.ndarray,
    expected_class_names: Sequence[str],
    batch_size: int = 256,
) -> tuple[list[str], np.ndarray, float]:
    """Load the frozen model ONCE and run bounded batch predict/predict_proba."""
    import joblib

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    t0 = time.perf_counter()
    model = joblib.load(model_path)
    if not hasattr(model, "classes_"):
        raise ValueError("Loaded model does not expose classes_.")
    if not hasattr(model, "predict_proba"):
        raise ValueError("Loaded model does not expose predict_proba(); cannot perform confidence sweep.")

    model_classes = list(model.classes_)
    expected_list = list(expected_class_names)
    expected_set = set(expected_list)

    # Resolve model.classes_ entries to canonical class_name strings explicitly.
    resolved_names: list[str] = []
    for cls in model_classes:
        if isinstance(cls, (int, np.integer)) and not isinstance(cls, bool):
            idx = int(cls)
            if idx < 0 or idx >= len(expected_list):
                raise ValueError(f"Model class index {idx} out of range for metadata.class_names.")
            resolved_names.append(expected_list[idx])
        else:
            name = str(cls)
            if name not in expected_set:
                raise ValueError(f"Model class {name!r} absent from metadata.class_names.")
            resolved_names.append(name)

    if len(set(resolved_names)) != len(resolved_names):
        raise ValueError("Resolved model classes contain duplicates.")
    if set(resolved_names) != expected_set:
        missing = sorted(expected_set - set(resolved_names))
        raise ValueError(f"Model classes missing metadata classes: {missing}")

    class_val_to_col = {cls: col for col, cls in enumerate(model_classes)}
    class_val_to_name = {cls: name for cls, name in zip(model_classes, resolved_names)}

    n = int(X_val.shape[0])
    pred_names: list[str] = []
    confidences = np.empty(n, dtype=np.float64)

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        chunk = X_val[start:end]
        raw_preds = model.predict(chunk)
        probs = np.asarray(model.predict_proba(chunk), dtype=np.float64)
        if probs.shape != (end - start, len(model_classes)):
            raise ValueError(
                f"Unexpected predict_proba shape {probs.shape}; expected {(end - start, len(model_classes))}."
            )
        if not np.all(np.isfinite(probs)):
            raise ValueError("predict_proba produced non-finite values (NaN/Inf).")
        if np.any(probs < 0.0) or np.any(probs > 1.0):
            raise ValueError("predict_proba produced values outside [0.0, 1.0].")
        row_sums = probs.sum(axis=1)
        if not np.all(np.isclose(row_sums, 1.0, atol=1e-5)):
            raise ValueError("predict_proba rows do not sum to 1 within tolerance 1e-5.")

        for offset, pred_val in enumerate(raw_preds):
            if pred_val not in class_val_to_col:
                raise ValueError(f"Predicted class {pred_val!r} absent from model.classes_.")
            pred_names.append(class_val_to_name[pred_val])
            confidences[start + offset] = float(probs[offset, class_val_to_col[pred_val]])

    validate_confidence_array(confidences)
    elapsed = time.perf_counter() - t0
    return pred_names, confidences, elapsed


def verify_baseline_metrics(
    *,
    y_true: Sequence[str],
    y_pred: Sequence[str],
    expected_metrics: dict[str, Any] | None,
    tolerance: float = 1e-9,
) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score

    computed = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    if not expected_metrics:
        return {"checked": False, "computed": computed}

    diffs: dict[str, float] = {}
    for key, computed_val in computed.items():
        if key in expected_metrics and expected_metrics[key] is not None:
            diff = abs(computed_val - float(expected_metrics[key]))
            diffs[key] = diff
            if diff > tolerance:
                raise ValueError(
                    f"Validation baseline metric mismatch on '{key}': computed={computed_val:.12f}, "
                    f"expected={float(expected_metrics[key]):.12f}, diff={diff:.3e} > tol={tolerance:.1e}. "
                    "Aborting threshold selection due to suspected feature/row misalignment."
                )
    return {"checked": True, "tolerance": tolerance, "computed": computed, "max_abs_diff": max(diffs.values(), default=0.0), "diffs": diffs}


def compute_threshold_row(
    *,
    threshold: float,
    correct: np.ndarray,
    confidences: np.ndarray,
    min_accuracy: float = TARGET_MIN_ACCURACY,
    min_coverage: float = TARGET_MIN_COVERAGE,
) -> dict[str, Any]:
    total = int(confidences.size)
    if total == 0:
        raise ValueError("Cannot evaluate threshold on empty sample array.")
    accepted_mask = confidences >= threshold
    accepted_count = int(np.sum(accepted_mask))
    abstained_count = total - accepted_count
    accepted_correct = int(np.sum(correct[accepted_mask]))
    accepted_incorrect = accepted_count - accepted_correct
    withheld_correct = int(np.sum(correct[~accepted_mask]))
    withheld_incorrect = abstained_count - withheld_correct
    coverage = accepted_count / total

    if accepted_count == 0:
        accepted_accuracy: float | None = None
        selective_risk: float | None = None
        meets_accuracy = False
    else:
        accepted_accuracy = accepted_correct / accepted_count
        selective_risk = accepted_incorrect / accepted_count
        meets_accuracy = accepted_accuracy >= min_accuracy

    meets_coverage = coverage >= min_coverage
    return {
        "threshold": round(float(threshold), 2),
        "total_count": total,
        "accepted_count": accepted_count,
        "abstained_count": abstained_count,
        "coverage": round(coverage, 6),
        "coverage_ci95": wilson_interval(accepted_count, total),
        "accepted_correct": accepted_correct,
        "accepted_incorrect": accepted_incorrect,
        "withheld_correct": withheld_correct,
        "withheld_incorrect": withheld_incorrect,
        "accepted_accuracy": None if accepted_accuracy is None else round(accepted_accuracy, 6),
        "accepted_accuracy_status": "undefined_zero_accepted" if accepted_accuracy is None else "defined",
        "accepted_accuracy_ci95": wilson_interval(accepted_correct, accepted_count),
        "selective_risk": None if selective_risk is None else round(selective_risk, 6),
        "selective_risk_ci95": wilson_interval(accepted_incorrect, accepted_count),
        "meets_accuracy_target": bool(meets_accuracy),
        "meets_coverage_target": bool(meets_coverage),
        "feasible": bool(meets_accuracy and meets_coverage),
    }


def compute_per_class_rows(
    *,
    threshold: float,
    y_true: Sequence[str],
    correct: np.ndarray,
    confidences: np.ndarray,
    class_names: Sequence[str],
) -> list[dict[str, Any]]:
    y_arr = np.asarray(y_true)
    rows: list[dict[str, Any]] = []
    for cls in class_names:
        cls_mask = y_arr == cls
        support = int(np.sum(cls_mask))
        if support == 0:
            rows.append(
                {
                    "threshold": round(float(threshold), 2),
                    "class_name": cls,
                    "support": 0,
                    "accepted_count": 0,
                    "abstained_count": 0,
                    "coverage": None,
                    "coverage_ci95_lower": None,
                    "coverage_ci95_upper": None,
                    "accepted_correct": 0,
                    "accepted_incorrect": 0,
                    "accepted_accuracy": None,
                    "accepted_accuracy_ci95_lower": None,
                    "accepted_accuracy_ci95_upper": None,
                    "selective_risk": None,
                    "small_sample_flag": True,
                }
            )
            continue
        acc_mask = cls_mask & (confidences >= threshold)
        accepted = int(np.sum(acc_mask))
        abstained = support - accepted
        acc_correct = int(np.sum(correct[acc_mask]))
        acc_incorrect = accepted - acc_correct
        cov_ci = wilson_interval(accepted, support)
        acc_ci = wilson_interval(acc_correct, accepted)
        rows.append(
            {
                "threshold": round(float(threshold), 2),
                "class_name": cls,
                "support": support,
                "accepted_count": accepted,
                "abstained_count": abstained,
                "coverage": round(accepted / support, 6),
                "coverage_ci95_lower": cov_ci["lower"],
                "coverage_ci95_upper": cov_ci["upper"],
                "accepted_correct": acc_correct,
                "accepted_incorrect": acc_incorrect,
                "accepted_accuracy": None if accepted == 0 else round(acc_correct / accepted, 6),
                "accepted_accuracy_ci95_lower": acc_ci["lower"],
                "accepted_accuracy_ci95_upper": acc_ci["upper"],
                "selective_risk": None if accepted == 0 else round(acc_incorrect / accepted, 6),
                "small_sample_flag": bool(support < 30 or accepted < 30),
            }
        )
    return rows


def evaluate_thresholds(
    *,
    y_true: Sequence[str],
    y_pred: Sequence[str],
    confidences: np.ndarray,
    class_names: Sequence[str],
    thresholds: Sequence[float] = PREDECLARED_THRESHOLDS,
    min_accuracy: float = TARGET_MIN_ACCURACY,
    min_coverage: float = TARGET_MIN_COVERAGE,
) -> dict[str, Any]:
    """Run the predeclared risk/coverage sweep and select threshold (or NO_FEASIBLE_THRESHOLD)."""
    if len(y_true) != len(y_pred) or len(y_true) != int(confidences.size):
        raise ValueError("y_true, y_pred, and confidences lengths must match.")
    conf = validate_confidence_array(confidences)
    correct = np.asarray([t == p for t, p in zip(y_true, y_pred)], dtype=bool)

    sweep: list[dict[str, Any]] = []
    for t in thresholds:
        sweep.append(
            compute_threshold_row(
                threshold=t,
                correct=correct,
                confidences=conf,
                min_accuracy=min_accuracy,
                min_coverage=min_coverage,
            )
        )

    feasible = [row for row in sweep if row["feasible"]]
    if not feasible:
        selected_row = None
        status = "NO_FEASIBLE_THRESHOLD"
        per_class_selected = compute_per_class_rows(
            threshold=0.0,
            y_true=y_true,
            correct=correct,
            confidences=conf,
            class_names=class_names,
        )
    else:
        # Greatest coverage; break equal-coverage ties by preferring the lower threshold.
        selected_row = sorted(
            feasible,
            key=lambda r: (-int(r["accepted_count"]), float(r["threshold"])),
        )[0]
        status = "FEASIBLE_THRESHOLD_SELECTED"
        per_class_selected = compute_per_class_rows(
            threshold=float(selected_row["threshold"]),
            y_true=y_true,
            correct=correct,
            confidences=conf,
            class_names=class_names,
        )

    per_class_all: list[dict[str, Any]] = []
    for t in thresholds:
        per_class_all.extend(
            compute_per_class_rows(
                threshold=t,
                y_true=y_true,
                correct=correct,
                confidences=conf,
                class_names=class_names,
            )
        )

    return {
        "decision_rule": DECISION_RULE_TEXT,
        "targets": {
            "min_accepted_accuracy": min_accuracy,
            "min_overall_coverage": min_coverage,
            "thresholds_evaluated": [round(float(t), 2) for t in thresholds],
        },
        "status": status,
        "selected": selected_row,
        "threshold_sweep": sweep,
        "per_class_selected_threshold": 0.0 if selected_row is None else selected_row["threshold"],
        "per_class_selected": per_class_selected,
        "per_class_all": per_class_all,
    }


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(
    *,
    output_dir: Path,
    report: dict[str, Any],
    per_class_all: Sequence[dict[str, Any]],
    prediction_rows: Sequence[dict[str, Any]],
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Per-example predictions CSV (local evidence record; hash bound inside JSON report).
    pred_csv = output_dir / "validation_predictions.csv"
    _write_csv(
        pred_csv,
        prediction_rows,
        ["relative_path", "true_class", "predicted_class", "raw_confidence", "correct"],
    )
    preds_sha = sha256_file(pred_csv)

    # 2. Threshold sweep CSV (20 rows).
    sweep_flat = []
    for row in report["threshold_sweep"]:
        sweep_flat.append(
            {
                "threshold": row["threshold"],
                "total_count": row["total_count"],
                "accepted_count": row["accepted_count"],
                "abstained_count": row["abstained_count"],
                "coverage": row["coverage"],
                "coverage_ci95_lower": row["coverage_ci95"]["lower"],
                "coverage_ci95_upper": row["coverage_ci95"]["upper"],
                "accepted_correct": row["accepted_correct"],
                "accepted_incorrect": row["accepted_incorrect"],
                "withheld_correct": row["withheld_correct"],
                "withheld_incorrect": row["withheld_incorrect"],
                "accepted_accuracy": row["accepted_accuracy"],
                "accepted_accuracy_status": row["accepted_accuracy_status"],
                "accepted_accuracy_ci95_lower": row["accepted_accuracy_ci95"]["lower"],
                "accepted_accuracy_ci95_upper": row["accepted_accuracy_ci95"]["upper"],
                "selective_risk": row["selective_risk"],
                "selective_risk_ci95_lower": row["selective_risk_ci95"]["lower"],
                "selective_risk_ci95_upper": row["selective_risk_ci95"]["upper"],
                "meets_accuracy_target": row["meets_accuracy_target"],
                "meets_coverage_target": row["meets_coverage_target"],
                "feasible": row["feasible"],
            }
        )
    sweep_csv = output_dir / "threshold_sweep.csv"
    _write_csv(sweep_csv, sweep_flat, list(sweep_flat[0].keys()))

    # 3. Per-class CSVs.
    pc_fields = [
        "threshold",
        "class_name",
        "support",
        "accepted_count",
        "abstained_count",
        "coverage",
        "coverage_ci95_lower",
        "coverage_ci95_upper",
        "accepted_correct",
        "accepted_incorrect",
        "accepted_accuracy",
        "accepted_accuracy_ci95_lower",
        "accepted_accuracy_ci95_upper",
        "selective_risk",
        "small_sample_flag",
    ]
    pc_sel_csv = output_dir / "per_class_coverage_selected.csv"
    _write_csv(pc_sel_csv, report["per_class_selected"], pc_fields)
    pc_all_csv = output_dir / "per_class_coverage_all_thresholds.csv"
    _write_csv(pc_all_csv, per_class_all, pc_fields)

    # 4. Main machine-readable JSON report.
    report_with_pred_hash = {
        **report,
        "validation_predictions_csv_sha256": preds_sha,
    }
    report_json = output_dir / "validation_confidence_report.json"
    report_json.write_text(json.dumps(report_with_pred_hash, indent=2) + "\n", encoding="utf-8")
    report_sha = sha256_file(report_json)

    # 5. Candidate versioned policy JSON (NOT auto-activated in frontend).
    selected = report["selected"]
    candidate_policy = {
        "schema_version": "a5.1-uncertainty-policy-v1",
        "status": "CANDIDATE_PENDING_CENTRAL_REVIEW",
        "enabled": False,
        "threshold_status": report["status"],
        "selected_threshold": None if selected is None else selected["threshold"],
        "decision_rule": report["decision_rule"],
        "targets": report["targets"],
        "model_sha256": report["provenance"]["model_sha256"],
        "model_size_bytes": report["provenance"]["model_size_bytes"],
        "metadata_sha256": report["provenance"]["metadata_sha256"],
        "feature_config_sha256": report["provenance"]["feature_config_sha256"],
        "validation_split_digest_sha256": report["provenance"]["split_assignment_sha256"],
        "validation_count": report["provenance"]["validation_count"],
        "evaluator_version": EVALUATOR_VERSION,
        "risk_coverage_report_sha256": report_sha,
        "validation_predictions_csv_sha256": preds_sha,
        "validation_metrics_at_selected": selected,
        "disclosures": report["disclosures"],
    }
    policy_json = output_dir / "uncertainty_policy_candidate.json"
    policy_json.write_text(json.dumps(candidate_policy, indent=2) + "\n", encoding="utf-8")

    return {
        "validation_confidence_report_json": str(report_json),
        "threshold_sweep_csv": str(sweep_csv),
        "per_class_coverage_selected_csv": str(pc_sel_csv),
        "per_class_coverage_all_thresholds_csv": str(pc_all_csv),
        "validation_predictions_csv": str(pred_csv),
        "uncertainty_policy_candidate_json": str(policy_json),
        "report_sha256": report_sha,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only A5.1 validation confidence sweep for the frozen A3 PlantVillage model."
    )
    parser.add_argument("--repo-root", type=Path, default=_DEFAULT_REPO_ROOT)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--metadata-path", type=Path, default=None)
    parser.add_argument("--manifest-path", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--alt-split-manifest", type=Path, default=None)
    parser.add_argument("--raw-data-dir", type=Path, default=None)
    parser.add_argument("--feature-cache-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("data/plant_disease/a5_1_qualification"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-workers", type=int, default=1)
    parser.add_argument("--spot-check-count", type=int, default=16)
    parser.add_argument("--require-cache", action="store_true")
    parser.add_argument("--baseline-tol", type=float, default=1e-9)
    parser.add_argument(
        "--allow-custom-artifacts",
        action="store_true",
        help="Testing only: relax hardcoded accepted A3 SHA-256 and count constants.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    model_path = (args.model_path or repo_root / "models/images/best_model.joblib").resolve()
    metadata_path = (args.metadata_path or repo_root / "models/images/metadata.json").resolve()
    manifest_path = (args.manifest_path or repo_root / "data/plant_disease/manifest.json").resolve()
    split_manifest_path = (args.split_manifest or repo_root / "results/images/split_manifest.csv").resolve()
    alt_split_manifest_path = (
        args.alt_split_manifest
        if args.alt_split_manifest is not None
        else repo_root / "results/images/r2_preparation/split_manifest.csv"
    )
    if alt_split_manifest_path is not None:
        alt_split_manifest_path = alt_split_manifest_path.resolve()
    raw_data_dir = args.raw_data_dir.resolve() if args.raw_data_dir else None
    feature_cache_dir = args.feature_cache_dir.resolve() if args.feature_cache_dir else None
    output_dir = args.output_dir.resolve()
    strict = not bool(args.allow_custom_artifacts)

    print(f"=== EcoVision A5.1 Image Confidence Evaluator ({EVALUATOR_VERSION}) ===")
    metadata, model_sha, model_size, meta_sha = verify_model_and_metadata(
        model_path=model_path,
        metadata_path=metadata_path,
        strict_hashes=strict,
    )
    print(f"[OK] Model SHA-256 verified: {model_sha} ({model_size} B)")
    print(f"[OK] Metadata SHA-256 verified: {meta_sha}")

    if not manifest_path.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if strict:
        src_rev = manifest.get("acquisition", {}).get("source_revision")
        inv_sha = manifest.get("integrity", {}).get("inventory_digest_sha256")
        if src_rev != EXPECTED_SOURCE_REVISION:
            raise ValueError(f"Manifest source_revision mismatch: {src_rev!r}")
        if inv_sha != EXPECTED_INVENTORY_DIGEST_SHA256:
            raise ValueError(f"Manifest inventory digest mismatch: {inv_sha!r}")

    from src.images.features import config_from_metadata

    feature_config = config_from_metadata(metadata)
    class_names: list[str] = list(metadata["class_names"])

    records = load_split_records(split_manifest_path)
    split_digest, val_indices = verify_split_records(
        records,
        expected_digest=EXPECTED_SPLIT_DIGEST_SHA256 if strict else None,
        expected_eligible_count=EXPECTED_ELIGIBLE_COUNT if strict else None,
        expected_validation_count=EXPECTED_VALIDATION_COUNT if strict else None,
        expected_class_names=class_names,
    )
    print(f"[OK] Split manifest verified: {len(records)} eligible, {len(val_indices)} validation, digest={split_digest}")

    alt_records: list[dict[str, Any]] | None = None
    alt_val_indices: list[int] | None = None
    alt_label: str | None = None
    if alt_split_manifest_path and alt_split_manifest_path.exists() and alt_split_manifest_path != split_manifest_path:
        alt_records = load_split_records(alt_split_manifest_path)
        _, alt_val_indices = verify_split_records(
            alt_records,
            expected_digest=split_digest,
            expected_eligible_count=len(records),
            expected_validation_count=len(val_indices),
            expected_class_names=class_names,
        )
        alt_label = str(alt_split_manifest_path)

    X_val, val_records, feature_prov = load_validation_features(
        records=records,
        val_indices=val_indices,
        alt_records=alt_records,
        alt_val_indices=alt_val_indices,
        split_manifest_label=str(split_manifest_path),
        alt_manifest_label=alt_label,
        manifest=manifest,
        feature_config=feature_config,
        feature_cache_dir=feature_cache_dir,
        raw_data_dir=raw_data_dir,
        spot_check_count=args.spot_check_count,
        require_cache=args.require_cache,
        n_workers=args.n_workers,
    )
    print(f"[OK] Validation features loaded via: {feature_prov['source']} (shape={X_val.shape})")

    y_true = [r["class_name"] for r in val_records]
    y_pred, confidences, infer_seconds = run_batch_inference(
        model_path=model_path,
        X_val=X_val,
        expected_class_names=class_names,
        batch_size=args.batch_size,
    )
    print(f"[OK] Batch inference completed once in {infer_seconds:.2f}s (n={len(y_pred)})")

    expected_val_metrics = metadata.get("metrics", {}).get("validation") if strict else None
    parity = verify_baseline_metrics(
        y_true=y_true,
        y_pred=y_pred,
        expected_metrics=expected_val_metrics,
        tolerance=args.baseline_tol,
    )
    if parity["checked"]:
        print(f"[OK] Baseline validation metric parity verified (max_abs_diff={parity['max_abs_diff']:.3e})")

    analysis = evaluate_thresholds(
        y_true=y_true,
        y_pred=y_pred,
        confidences=confidences,
        class_names=class_names,
    )
    prediction_rows = [
        {
            "relative_path": r["relative_path"],
            "true_class": t,
            "predicted_class": p,
            "raw_confidence": f"{float(c):.17g}",
            "correct": bool(t == p),
        }
        for r, t, p, c in zip(val_records, y_true, y_pred, confidences)
    ]

    report = {
        "evaluator_version": EVALUATOR_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "model_path": str(model_path),
            "model_sha256": model_sha,
            "model_size_bytes": model_size,
            "metadata_path": str(metadata_path),
            "metadata_sha256": meta_sha,
            "manifest_path": str(manifest_path),
            "feature_config_sha256": feature_config.config_sha256(),
            "split_assignment_sha256": split_digest,
            "validation_count": len(val_records),
            "eligible_count": len(records),
            "partition_used": "validation_only",
            "test_partition_used": False,
            "feature_provenance": feature_prov,
            "inference_seconds": round(infer_seconds, 3),
            "batch_size": args.batch_size,
            "strict_accepted_hashes": strict,
        },
        "baseline_metric_parity": parity,
        "decision_rule": analysis["decision_rule"],
        "targets": analysis["targets"],
        "status": analysis["status"],
        "selected": analysis["selected"],
        "threshold_sweep": analysis["threshold_sweep"],
        "per_class_selected_threshold": analysis["per_class_selected_threshold"],
        "per_class_selected": analysis["per_class_selected"],
        "disclosures": [
            "Validation-based model selection previously chose random_forest over linear_svc and knn on this same 4,239-image validation partition.",
            "Prior CP03 and R1 runs exposed the held-out test partition (11,532 images); test results are not independent external validation.",
            "No held-out test scores and no owner external-image examples were used for threshold selection.",
            "PlantVillage consists of laboratory single-leaf images; inferred R2 sequence IDs are not verified physical leaf IDs.",
            "The selected threshold is a selective-prediction heuristic only — not probability calibration and not validated out-of-distribution (OOD) detection.",
            "Targets (>= 90% accepted-subset accuracy and >= 50% coverage) are project-specific operating targets, not guarantees of real-world performance.",
        ],
    }

    written = write_outputs(
        output_dir=output_dir,
        report=report,
        per_class_all=analysis["per_class_all"],
        prediction_rows=prediction_rows,
    )
    print(f"[RESULT] status={analysis['status']} selected={analysis['selected']}")
    print(f"[WRITTEN] {json.dumps(written, indent=2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
