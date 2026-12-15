"""Focused deterministic tests for scripts/qualify_image_confidence.py (A5.1 CP02)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from PIL import Image
from sklearn.ensemble import RandomForestClassifier

from scripts import qualify_image_confidence as qic
from src.images.cache import build_cache_binding, save_feature_cache
from src.images.dataset import split_assignment_digest
from src.images.features import DEFAULT_FEATURE_CONFIG, build_input_schema, extract_features


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_synthetic_fixture(tmp_path: Path) -> dict[str, Path]:
    """Build a minimal deterministic 2-class synthetic fixture (zero accepted data touched)."""
    raw_dir = tmp_path / "raw_color"
    cache_dir = tmp_path / "feature_cache"
    out_dir = tmp_path / "output"
    classes = ["Apple___Apple_scab", "Tomato___healthy"]
    for c in classes:
        (raw_dir / c).mkdir(parents=True)

    # Create 4 train + 4 validation images (distinct solid colors so RF separates them cleanly).
    records: list[dict] = []
    X_rows: list[np.ndarray] = []
    y_rows: list[str] = []
    for cls_idx, cls in enumerate(classes):
        base_color = (200, 40, 40) if cls_idx == 0 else (30, 180, 40)
        for j in range(4):
            split = "train" if j < 2 else "validation"
            name = f"{cls}/img_{j}.png"
            img_path = raw_dir / cls / f"img_{j}.png"
            color = (base_color[0] + j * 5, base_color[1] + j * 3, base_color[2])
            Image.new("RGB", (64, 64), color=color).save(img_path, format="PNG")
            records.append(
                {
                    "relative_path": name,
                    "class_name": cls,
                    "leaf_group": f"grp_{cls}_{j}",
                    "group_source": "synthetic",
                    "sequence_key": "",
                    "split": split,
                    "cv_fold": 0 if split == "train" else -1,
                    "in_tuning_subset": False,
                    "official_test_member": False,
                }
            )
            X_rows.append(extract_features(img_path, DEFAULT_FEATURE_CONFIG))
            y_rows.append(cls)

    X = np.stack(X_rows, axis=0)
    y = np.asarray(y_rows)
    train_mask = np.asarray([r["split"] == "train" for r in records])

    clf = RandomForestClassifier(n_estimators=10, random_state=42)
    clf.fit(X[train_mask], y[train_mask])
    model_path = tmp_path / "best_model.joblib"
    joblib.dump(clf, model_path)

    metadata = {
        "project": "images",
        "task_type": "image_classification",
        "model_name": "SyntheticRF",
        "class_names": classes,
        "artifact_sha256": _sha256(model_path),
        "input_schema": build_input_schema(DEFAULT_FEATURE_CONFIG),
        "feature_extraction": {"config_sha256": DEFAULT_FEATURE_CONFIG.config_sha256()},
    }
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    manifest = {
        "acquisition": {"source_revision": "synthetic-rev"},
        "integrity": {"inventory_digest_sha256": "synthetic-inv"},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    split_path = tmp_path / "split_manifest.csv"
    with split_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "relative_path",
                "class_name",
                "leaf_group",
                "group_source",
                "sequence_key",
                "split",
                "cv_fold",
                "in_tuning_subset",
                "official_test_member",
            ],
        )
        writer.writeheader()
        writer.writerows(records)

    binding = build_cache_binding(manifest=manifest, feature_config=DEFAULT_FEATURE_CONFIG, records=records)
    save_feature_cache(cache_dir, binding, X, {"n_records": len(records)})

    return {
        "raw_dir": raw_dir,
        "cache_dir": cache_dir,
        "out_dir": out_dir,
        "model_path": model_path,
        "meta_path": meta_path,
        "manifest_path": manifest_path,
        "split_path": split_path,
        "alt_split_path": tmp_path / "no_alt.csv",
    }


def test_threshold_boundaries_and_zero_accepted_undefined() -> None:
    y_true = ["A", "A", "B", "B"]
    y_pred = ["A", "B", "B", "B"]  # 3/4 correct
    conf = np.array([0.49, 0.50, 0.50, 0.90], dtype=np.float64)

    res = qic.evaluate_thresholds(
        y_true=y_true,
        y_pred=y_pred,
        confidences=conf,
        class_names=["A", "B"],
        thresholds=(0.49, 0.50, 0.90, 0.95),
    )
    by_t = {r["threshold"]: r for r in res["threshold_sweep"]}

    assert by_t[0.49]["accepted_count"] == 4  # includes 0.49 (< boundary check)
    assert by_t[0.50]["accepted_count"] == 3  # includes exact equality 0.50
    assert by_t[0.50]["accepted_correct"] == 2
    assert by_t[0.50]["accepted_incorrect"] == 1
    assert by_t[0.50]["withheld_correct"] == 1
    assert by_t[0.50]["withheld_incorrect"] == 0
    assert by_t[0.90]["accepted_count"] == 1
    assert by_t[0.90]["accepted_accuracy"] == 1.0
    assert by_t[0.90]["selective_risk"] == 0.0
    # Zero accepted MUST be undefined (None), never 1.0.
    assert by_t[0.95]["accepted_count"] == 0
    assert by_t[0.95]["accepted_accuracy"] is None
    assert by_t[0.95]["accepted_accuracy_status"] == "undefined_zero_accepted"
    assert by_t[0.95]["selective_risk"] is None
    assert by_t[0.95]["feasible"] is False


def test_predeclared_rule_picks_max_coverage_and_breaks_ties_lower() -> None:
    y_true = ["A", "A", "A", "A", "A", "B", "B", "B", "B", "B"]
    y_pred = ["A", "A", "A", "A", "B", "B", "B", "B", "B", "B"]
    # 9/10 correct; only index 4 wrong with confidence 0.45.
    conf = np.array([0.80, 0.80, 0.80, 0.80, 0.45, 0.60, 0.60, 0.60, 0.60, 0.60])
    # At 0.50 and 0.55 both have 9 accepted (90% cov, 100% acc) -> tie breaks to lower (0.50).
    res = qic.evaluate_thresholds(
        y_true=y_true,
        y_pred=y_pred,
        confidences=conf,
        class_names=["A", "B"],
        thresholds=(0.40, 0.50, 0.55, 0.70),
    )
    assert res["status"] == "FEASIBLE_THRESHOLD_SELECTED"
    assert res["selected"]["threshold"] == 0.40  # 10/10 = 100% cov, 9/10 = 90.0% acc

    # Now make accuracy 8/10 at 0.40 (fails 90%), leaving 0.50 and 0.55 tied at 9/10 cov.
    y_pred2 = ["A", "A", "A", "B", "B", "B", "B", "B", "B", "B"]
    conf2 = np.array([0.80, 0.80, 0.80, 0.45, 0.45, 0.60, 0.60, 0.60, 0.60, 0.60])
    res2 = qic.evaluate_thresholds(
        y_true=y_true,
        y_pred=y_pred2,
        confidences=conf2,
        class_names=["A", "B"],
        thresholds=(0.40, 0.50, 0.55, 0.70),
    )
    assert res2["status"] == "FEASIBLE_THRESHOLD_SELECTED"
    assert res2["selected"]["threshold"] == 0.50  # tie with 0.55 broken to lower threshold


def test_no_feasible_threshold_reported_explicitly() -> None:
    y_true = ["A", "A", "B", "B"]
    y_pred = ["B", "B", "A", "A"]  # 0% accurate everywhere
    conf = np.array([0.80, 0.80, 0.80, 0.80])
    res = qic.evaluate_thresholds(
        y_true=y_true,
        y_pred=y_pred,
        confidences=conf,
        class_names=["A", "B"],
    )
    assert res["status"] == "NO_FEASIBLE_THRESHOLD"
    assert res["selected"] is None


@pytest.mark.parametrize("bad_values", [[np.nan, 0.5], [np.inf, 0.5], [-0.01, 0.5], [1.01, 0.5]])
def test_invalid_confidences_rejected(bad_values: list[float]) -> None:
    with pytest.raises(ValueError):
        qic.evaluate_thresholds(
            y_true=["A", "B"],
            y_pred=["A", "B"],
            confidences=np.array(bad_values, dtype=np.float64),
            class_names=["A", "B"],
        )


def test_wilson_interval_bounds_and_zero_total() -> None:
    assert qic.wilson_interval(0, 0) == {"lower": None, "upper": None}
    ci = qic.wilson_interval(90, 100)
    assert ci["lower"] is not None and ci["upper"] is not None
    assert 0.0 <= ci["lower"] < 0.90 < ci["upper"] <= 1.0


def test_strict_hash_and_split_mismatch_guards(tmp_path: Path) -> None:
    fx = _write_synthetic_fixture(tmp_path)
    with pytest.raises(ValueError, match="Model SHA-256 mismatch"):
        qic.verify_model_and_metadata(
            model_path=fx["model_path"],
            metadata_path=fx["meta_path"],
            strict_hashes=True,
        )

    records = qic.load_split_records(fx["split_path"])
    with pytest.raises(ValueError, match="digest mismatch"):
        qic.verify_split_records(
            records,
            expected_digest="0" * 64,
            expected_eligible_count=len(records),
            expected_validation_count=4,
            expected_class_names=["Apple___Apple_scab", "Tomato___healthy"],
        )


def test_end_to_end_synthetic_cache_hit_and_raw_fallback(tmp_path: Path) -> None:
    fx = _write_synthetic_fixture(tmp_path)

    # 1. Cache-hit run with raw-image spot check.
    exit_code = qic.main(
        [
            "--model-path", str(fx["model_path"]),
            "--metadata-path", str(fx["meta_path"]),
            "--manifest-path", str(fx["manifest_path"]),
            "--split-manifest", str(fx["split_path"]),
            "--alt-split-manifest", str(fx["alt_split_path"]),
            "--raw-data-dir", str(fx["raw_dir"]),
            "--feature-cache-dir", str(fx["cache_dir"]),
            "--output-dir", str(fx["out_dir"]),
            "--allow-custom-artifacts",
            "--spot-check-count", "4",
        ]
    )
    assert exit_code == 0
    report = json.loads((fx["out_dir"] / "validation_confidence_report.json").read_text(encoding="utf-8"))
    policy = json.loads((fx["out_dir"] / "uncertainty_policy_candidate.json").read_text(encoding="utf-8"))

    assert report["provenance"]["feature_provenance"]["source"] == "verified_feature_cache"
    assert report["provenance"]["feature_provenance"]["spot_check"]["status"] == "PASS"
    assert report["provenance"]["test_partition_used"] is False
    assert len(report["threshold_sweep"]) == 20
    assert policy["status"] == "CANDIDATE_PENDING_CENTRAL_REVIEW"
    assert policy["enabled"] is False
    assert (fx["out_dir"] / "threshold_sweep.csv").exists()
    assert (fx["out_dir"] / "per_class_coverage_selected.csv").exists()
    assert (fx["out_dir"] / "per_class_coverage_all_thresholds.csv").exists()
    assert (fx["out_dir"] / "validation_predictions.csv").exists()

    # 2. Corrupt cache row -> spot-check catches misalignment & falls back cleanly to raw extraction.
    npy_file = next(fx["cache_dir"].glob("features_*.npy"))
    arr = np.load(npy_file)
    arr[2] = arr[2] + 999.0  # corrupt a validation row
    np.save(npy_file, arr)

    out_dir_2 = tmp_path / "output_fallback"
    exit_code_2 = qic.main(
        [
            "--model-path", str(fx["model_path"]),
            "--metadata-path", str(fx["meta_path"]),
            "--manifest-path", str(fx["manifest_path"]),
            "--split-manifest", str(fx["split_path"]),
            "--alt-split-manifest", str(fx["alt_split_path"]),
            "--raw-data-dir", str(fx["raw_dir"]),
            "--feature-cache-dir", str(fx["cache_dir"]),
            "--output-dir", str(out_dir_2),
            "--allow-custom-artifacts",
            "--spot-check-count", "4",
        ]
    )
    assert exit_code_2 == 0
    rep2 = json.loads((out_dir_2 / "validation_confidence_report.json").read_text(encoding="utf-8"))
    assert rep2["provenance"]["feature_provenance"]["source"] == "direct_raw_image_extraction"
    assert rep2["validation_predictions_csv_sha256"] == report["validation_predictions_csv_sha256"]
    assert split_assignment_digest(qic.load_split_records(fx["split_path"])) == report["provenance"]["split_assignment_sha256"]
