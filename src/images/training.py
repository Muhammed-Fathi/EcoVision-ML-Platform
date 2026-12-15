"""A3 model tuning, finalist fitting, selection and artifact export helpers.

The notebook calls these functions so that the exact executed workflow is
reusable and unit-testable:

1. :data:`TUNING_GRIDS` -- the explicit candidate grid for the three required
   model families (LinearSVC, RandomForestClassifier, KNeighborsClassifier).
   Grid size is bounded by the runtime benchmarks documented in
   ``docs/evidence/A3/CP02/data_preparation_evidence.txt``.
2. :func:`run_tuning` -- group-safe cross-validation over the tuning subset
   (inside ``train_fit`` only) with macro-F1 selection.
3. :func:`fit_finalist` -- fits one tuned finalist on ``train_fit``.
4. :func:`select_winner` -- deterministic selection rule across families
   based on the held-in ``validation`` partition (never the test partition).
5. :func:`export_model_artifact` -- writes ``best_model.joblib`` and returns
   its SHA-256 and byte size.
6. :func:`build_metadata` -- builds the contract ``metadata.json`` payload.
7. :func:`fresh_process_parity` -- loads the exported artifact in a brand-new
   Python process through ``src.images.inference.predict`` and compares the
   predictions with the in-process result.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .dataset import RANDOM_STATE
from .features import DEFAULT_FEATURE_CONFIG, FeatureConfig, build_input_schema
from .models import (
    TuningResult,
    build_knn_pipeline,
    build_linear_svc_pipeline,
    build_random_forest_pipeline,
    tune_model_family,
)

N_JOBS = max(1, min(2, os.cpu_count() or 1))

FAMILY_ORDER = ("linear_svc", "random_forest", "knn")

FAMILY_DISPLAY = {
    "linear_svc": "LinearSVC (StandardScaler -> PCA(256) -> LinearSVC)",
    "random_forest": "RandomForestClassifier (full 1808-d feature vector)",
    "knn": "KNeighborsClassifier (StandardScaler -> KNN)",
}

# Candidate grids. Sizes are bounded by the measured per-fit timings so the
# complete tuning pass fits the 2-vCPU sandbox budget (see CP02 evidence).
TUNING_GRIDS: dict[str, list[dict[str, Any]]] = {
    "linear_svc": [
        {"C": 0.005, "class_weight": None},
        {"C": 0.005, "class_weight": "balanced"},
        {"C": 0.01, "class_weight": None},
        {"C": 0.01, "class_weight": "balanced"},
        {"C": 0.02, "class_weight": None},
        {"C": 0.02, "class_weight": "balanced"},
    ],
    "random_forest": [
        {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1},
        {"n_estimators": 200, "max_depth": 24, "min_samples_leaf": 1},
        {"n_estimators": 100, "max_depth": 24, "min_samples_leaf": 1},
        {"n_estimators": 100, "max_depth": 16, "min_samples_leaf": 2},
        {"n_estimators": 200, "max_depth": 18, "min_samples_leaf": 5},
        {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 3},
    ],
    "knn": [
        {"n_neighbors": 3, "weights": "distance", "metric": "euclidean"},
        {"n_neighbors": 5, "weights": "distance", "metric": "euclidean"},
        {"n_neighbors": 9, "weights": "distance", "metric": "euclidean"},
        {"n_neighbors": 5, "weights": "uniform", "metric": "euclidean"},
        # manhattan is ~27x slower per query at full dimension (measured in the
        # CP02 benchmark: 61 s vs 2.3 s for 3,675 queries); included once to
        # cover the metric hyper-parameter while keeping the tuning bounded.
        {"n_neighbors": 5, "weights": "distance", "metric": "manhattan"},
    ],
}

SELECTION_RULE = (
    "Highest validation macro_f1; ties broken by higher validation accuracy, "
    "then model family name (A->Z). The held-out test partition is never used "
    "for selection."
)


def builder_for(family: str):
    """Return the estimator builder for a model family with fixed runtime settings."""
    if family == "linear_svc":
        return lambda **params: build_linear_svc_pipeline(**params)
    if family == "random_forest":
        return lambda **params: build_random_forest_pipeline(n_jobs=N_JOBS, **params)
    if family == "knn":
        return lambda **params: build_knn_pipeline(n_jobs=N_JOBS, **params)
    raise ValueError(f"Unknown model family: {family!r}. Expected one of {FAMILY_ORDER}.")


# --------------------------------------------------------------------------
# Tuning
# --------------------------------------------------------------------------


def run_tuning(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    families: Sequence[str] = FAMILY_ORDER,
    grids: dict[str, list[dict[str, Any]]] | None = None,
    max_folds: int | None = None,
    verbose: bool = True,
) -> dict[str, TuningResult]:
    """Tune every requested family with group-safe CV and macro-F1 selection."""
    active_grids = grids or TUNING_GRIDS
    results: dict[str, TuningResult] = {}
    for family in families:
        if verbose:
            print(f"=== Tuning {family} ({len(active_grids[family])} candidates) ===", flush=True)
        results[family] = tune_model_family(
            family=family,
            builder=builder_for(family),
            candidates=active_grids[family],
            X=X,
            y=y,
            folds=folds,
            max_folds=max_folds,
            verbose=verbose,
        )
    return results


def tuning_result_rows(results: dict[str, TuningResult]) -> list[dict[str, Any]]:
    """Flatten tuning results into rows for ``results/images/tuning_results.csv``."""
    rows: list[dict[str, Any]] = []
    for family in FAMILY_ORDER:
        if family not in results:
            continue
        result = results[family]
        best_index = None
        best_score = float("-inf")
        for index, candidate in enumerate(result.candidates):
            if candidate["cv_macro_f1_mean"] > best_score:
                best_score = candidate["cv_macro_f1_mean"]
                best_index = index
        for index, candidate in enumerate(result.candidates):
            rows.append(
                {
                    "model_family": family,
                    "model_display_name": FAMILY_DISPLAY[family],
                    "candidate_index": index,
                    "params_json": json.dumps(candidate["params"], sort_keys=True),
                    "cv_macro_f1_mean": round(float(candidate["cv_macro_f1_mean"]), 6),
                    "cv_macro_f1_std": round(float(candidate["cv_macro_f1_std"]), 6),
                    "cv_fold_scores_json": json.dumps(candidate["cv_fold_scores"]),
                    "cv_fold_seconds_json": json.dumps(candidate["cv_fold_seconds"]),
                    "cv_total_seconds": float(candidate["cv_total_seconds"]),
                    "is_selected": bool(index == best_index),
                }
            )
    return rows


# --------------------------------------------------------------------------
# Finalists and selection
# --------------------------------------------------------------------------


def fit_finalist(family: str, params: dict[str, Any], X_train: np.ndarray, y_train: np.ndarray):
    """Fit one tuned finalist on ``train_fit``; return (estimator, fit_seconds)."""
    estimator = builder_for(family)(**params)
    started = time.time()
    estimator.fit(X_train, y_train)
    return estimator, round(time.time() - started, 2)


def predict_with_timing(estimator, X: np.ndarray) -> tuple[np.ndarray, float]:
    """Predict with wall-clock timing; return (predictions, seconds)."""
    started = time.time()
    predictions = estimator.predict(X)
    return np.asarray(predictions), round(time.time() - started, 3)


def select_winner(validation_metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Apply the deterministic selection rule to validation metrics per family."""
    if not validation_metrics:
        raise ValueError("validation_metrics is empty.")
    missing = [f for f in validation_metrics if "macro_f1" not in validation_metrics[f] or "accuracy" not in validation_metrics[f]]
    if missing:
        raise ValueError(f"validation_metrics entries missing macro_f1/accuracy: {missing}")

    def sort_key(family: str):
        metrics = validation_metrics[family]
        return (-float(metrics["macro_f1"]), -float(metrics["accuracy"]), family)

    ranking = sorted(validation_metrics, key=sort_key)
    return {
        "rule": SELECTION_RULE,
        "selected_family": ranking[0],
        "ranking": ranking,
        "validation_macro_f1": {
            family: float(validation_metrics[family]["macro_f1"]) for family in ranking
        },
        "validation_accuracy": {
            family: float(validation_metrics[family]["accuracy"]) for family in ranking
        },
    }


def per_class_metrics(
    y_true: Sequence[str], y_pred: Sequence[str], class_names: Sequence[str]
) -> list[dict[str, Any]]:
    """Per-class precision / recall / F1 / support in ``class_names`` order."""
    from sklearn.metrics import precision_recall_fscore_support

    precision, recall, f1, support = precision_recall_fscore_support(
        np.asarray(y_true),
        np.asarray(y_pred),
        labels=list(class_names),
        zero_division=0,
    )
    return [
        {
            "class_name": str(name),
            "support": int(count),
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
        }
        for name, count, p, r, f in zip(class_names, support, precision, recall, f1)
    ]


# --------------------------------------------------------------------------
# Class tables and metadata
# --------------------------------------------------------------------------


def build_class_tables(manifest: dict[str, Any]) -> dict[str, Any]:
    """Derive sorted class names, readable labels and per-class details from the manifest."""
    class_metadata = manifest.get("class_metadata")
    if not isinstance(class_metadata, dict) or not class_metadata:
        raise ValueError("Manifest is missing 'class_metadata'; cannot build class tables.")
    class_names = sorted(class_metadata)
    class_label_map: dict[str, str] = {}
    class_details: dict[str, dict[str, Any]] = {}
    for class_id, name in enumerate(class_names):
        meta = class_metadata[name]
        plant = str(meta["species"])
        is_healthy = bool(meta["is_healthy"])
        condition = "healthy" if is_healthy else str(meta["condition_readable"])
        label = f"{plant} | {condition}"
        class_label_map[name] = label
        class_details[name] = {
            "class_id": class_id,
            "class_name": name,
            "label": label,
            "plant": plant,
            "disease": condition,
            "is_healthy": is_healthy,
        }
    return {
        "class_names": class_names,
        "class_label_map": class_label_map,
        "class_details": class_details,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return repr(value)


def describe_model(model: Any) -> dict[str, Any]:
    """Describe a fitted pipeline/estimator as JSON-safe metadata."""
    from sklearn.pipeline import Pipeline

    if isinstance(model, Pipeline):
        steps = []
        for step_name, step in model.steps:
            steps.append(
                {
                    "step": step_name,
                    "estimator_class": f"{type(step).__module__}.{type(step).__name__}",
                    "params": _json_safe(step.get_params(deep=False)),
                }
            )
        final = model.steps[-1][1]
        return {
            "model_class": f"{type(final).__module__}.{type(final).__name__}",
            "is_pipeline": True,
            "pipeline_steps": steps,
        }
    return {
        "model_class": f"{type(model).__module__}.{type(model).__name__}",
        "is_pipeline": False,
        "pipeline_steps": [],
    }


def build_metadata(
    *,
    model: Any,
    model_family: str,
    model_name: str,
    selected_params: dict[str, Any],
    manifest: dict[str, Any],
    split_summary: dict[str, Any],
    feature_config: FeatureConfig,
    validation_metrics: dict[str, Any],
    test_metrics: dict[str, Any] | None,
    tuning_summary: dict[str, Any],
    artifact: dict[str, Any],
    trained_at: str,
    training_source_revision: str | None,
    notebook_path: str = "notebooks/03_plant_disease_classification.ipynb",
    selection: dict[str, Any] | None = None,
    notes: str | None = None,
    model_description: dict[str, Any] | None = None,
    model_has_predict_proba: bool | None = None,
) -> dict[str, Any]:
    """Build the contract ``models/images/metadata.json`` payload."""
    tables = build_class_tables(manifest)
    input_schema = build_input_schema(feature_config)
    if model is None:
        if model_description is None or model_has_predict_proba is None:
            raise ValueError("A model or its captured description and probability capability are required.")
        description = model_description
        has_predict_proba = model_has_predict_proba
    else:
        description = describe_model(model)
        has_predict_proba = hasattr(model, "predict_proba")
    acquisition = manifest.get("acquisition", {})
    integrity = manifest.get("integrity", {})

    output_schema = {
        "project": "images",
        "model_name": "<string>",
        "predictions": [
            {
                "label": "human-readable class label (class_label_map value)",
                "class_id": "integer index in metadata class_names order",
                "class_name": "raw PlantVillage folder class name",
                "plant": "species label",
                "disease": "disease condition label, or 'healthy'",
                "is_healthy": "boolean",
                "confidence": "float in [0,1] from predict_proba, or null when unavailable",
            }
        ],
        "n": "<int>",
    }

    metadata: dict[str, Any] = {
        "project": "images",
        "task_type": "image_classification",
        "model_name": model_name,
        "model_family": model_family,
        "model_library": "scikit-learn",
        "model_class": description["model_class"],
        "model_description": description,
        "artifact_path": "models/images/best_model.joblib",
        "artifact_sha256": artifact["sha256"],
        "artifact_size_bytes": artifact["size_bytes"],
        "training_notebook": notebook_path,
        "random_state": RANDOM_STATE,
        "target": "plant_disease_class",
        "class_names": tables["class_names"],
        "class_label_map": tables["class_label_map"],
        "class_details": tables["class_details"],
        "selected_hyperparameters": _json_safe(selected_params),
        "input_schema": input_schema,
        "output_schema": output_schema,
        "confidence_policy": (
            "The saved model exposes predict_proba(); confidence is the predicted class "
            "probability aligned via model.classes_."
            if has_predict_proba
            else "The saved model exposes no predict_proba() (LinearSVC decision_function only); "
            "confidence is always null. Decision-function scores are never converted into "
            "probabilities."
        ),
        "has_predict_proba": has_predict_proba,
        "metrics": {
            "selection_metric": "macro_f1",
            "validation": validation_metrics,
            "held_out_test": test_metrics,
            "tuning_cv": tuning_summary,
        },
        "selection": selection,
        "evaluation_protocol": {
            "tuning": "3-fold group-safe CV on the tuning subset (10,890 images, inside train_fit); "
            "selection metric macro_f1.",
            "validation": "Tuned finalists fitted on train_fit (38,656 images) and scored on the "
            "held-out validation subset (4,322 images).",
            "held_out_test": "The frozen winner (fitted on train_fit) is evaluated once on the "
            "held-out test partition (11,306 images) after selection is frozen. The validation "
            "and test partitions are never used for fitting.",
            "artifact": "The exported artifact is the frozen winner fitted on train_fit, i.e. "
            "exactly the model whose validation and test metrics are reported.",
        },
        "dataset": {
            "name": manifest.get("dataset_name"),
            "manifest": "data/plant_disease/manifest.json",
            "source": manifest.get("source", {}).get("official_author_repository_git"),
            "source_revision": acquisition.get("source_revision"),
            "inventory_digest_sha256": integrity.get("inventory_digest_sha256"),
            "images_total": manifest.get("counts", {}).get("images"),
            "classes": manifest.get("counts", {}).get("classes"),
            "species": manifest.get("counts", {}).get("species"),
            "license": manifest.get("license_and_attribution", {}).get("upstream_dataset_card_license"),
        },
        "splits": {
            "split_summary": "results/images/split_summary.json",
            "split_assignment_digest_sha256": split_summary.get("split_assignment_digest_sha256"),
            "counts": split_summary.get("counts"),
        },
        "feature_extraction": {
            "name": input_schema["feature_extraction"],
            "version": input_schema["feature_extraction_version"],
            "dimension": input_schema["feature_dimension"],
            "config_sha256": feature_config.config_sha256(),
        },
        "trained_at": trained_at,
        "training_source_revision": training_source_revision,
        "artifact_publication_revision": None,
        "dataset_manifest": "data/plant_disease/manifest.json",
        "result_files": {
            "model_comparison": "results/images/model_comparison.csv",
            "tuning_results": "results/images/tuning_results.csv",
            "data_quality": "results/images/data_quality.json",
            "split_summary": "results/images/split_summary.json",
            "grouping_audit": "results/images/grouping_audit.json",
            "feature_config": "results/images/feature_config.json",
            "per_class_metrics_test": "results/images/per_class_metrics_test.csv",
            "confusion_matrix_test": "results/images/confusion_matrix_test.csv",
            "error_analysis": "results/images/error_analysis.json",
            "demo_examples": "results/images/demo_examples.json",
            "handoff": "results/images/handoff.md",
        },
        "notes": notes
        or (
            "Classical-ML image classification on PlantVillage (HOG + colour histograms + "
            "texture). Leaf-group-aware split built from the authors' leaf-map metadata and "
            "official test assignment. Held-out test used once after selection freeze. "
            "Metrics describe laboratory-style PlantVillage leaf images only; no field "
            "generalisation is claimed. PlantVillage images carry dataset-specific background "
            "cues (see results/images/error_analysis.json)."
        ),
    }
    return metadata



def sha256_file(path: str | Path) -> str:
    """Hash incrementally so the artifact is not duplicated in memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def memory_snapshot() -> dict[str, Any]:
    """Best-effort platform-neutral process memory snapshot; telemetry is optional."""
    try:
        import psutil
        info = psutil.Process().memory_info()
        return {"current_rss_bytes": int(info.rss), "method": "psutil process RSS snapshot",
                "peak_working_set_bytes": int(info.peak_wset) if hasattr(info, "peak_wset") else None}
    except Exception:  # optional telemetry must never block training
        return {"current_rss_bytes": None, "method": "unavailable", "peak_working_set_bytes": None}


def parity_against_reference(image_paths, expected, *, repo_root, model_path, metadata_path):
    """Compare actual predictions captured from the fitted winner with a fresh process.

    No estimator is loaded in this parent. The reference labels and confidences
    were computed in the evaluation process on the same images before it released
    the fitted winner. The child verifies the exact artifact against metadata.
    """
    import math
    root = Path(repo_root).resolve()
    meta = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    if sha256_file(model_path) != meta.get("artifact_sha256"):
        raise ValueError("Exported artifact hash does not match metadata")
    payload = {"paths": [str(Path(p).resolve()) for p in image_paths],
               "model_path": str(Path(model_path).resolve()), "metadata_path": str(Path(metadata_path).resolve())}
    completed = subprocess.run([sys.executable, "-m", "src.images.parity_worker"],
        input=json.dumps(payload), cwd=str(root), capture_output=True, text=True, timeout=600)
    if completed.returncode:
        raise RuntimeError("Fresh-process inference failed: " + (completed.stderr or completed.stdout)[-2000:])
    result=json.loads(completed.stdout)
    actual=result["predictions"]
    if len(actual) != len(expected):
        raise ValueError("Prediction count mismatch")
    for prediction, ref in zip(actual, expected):
        if prediction.get("class_name") != ref["class_name"]:
            raise ValueError("Fresh-process class differs from fitted winner reference")
        observed=prediction.get("confidence"); target=ref.get("confidence")
        if (observed is None) != (target is None) or (observed is not None and not math.isclose(observed,target,rel_tol=1e-6,abs_tol=1e-6)):
            raise ValueError("Fresh-process confidence differs from fitted winner reference")
    return {"full_match": True, "reference": expected, "fresh_process_predictions": actual,
            "artifact_sha256": meta["artifact_sha256"], "n_images": len(actual)}


def export_model_artifact(model: Any, artifact_path: str | Path) -> dict[str, Any]:
    """Serialize the model with joblib and return path/sha256/size."""
    import joblib

    path = Path(artifact_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    digest = sha256_file(path)
    return {
        "artifact_path": str(path).replace("\\", "/"),
        "sha256": digest,
        "size_bytes": int(path.stat().st_size),
    }


def release_memory() -> None:
    """Best-effort release of unused heap pages before a memory-heavy subprocess.

    Collection is portable; malloc_trim is available on glibc only. This does
    not guarantee a memory limit and a lower-memory host may still need swap.
    """
    import gc
    gc.collect()
    # CDLL(None) is a POSIX-style lookup and raises TypeError on Windows.
    # Only Linux needs the optional glibc heap-trimming optimization.
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes
        libc = ctypes.CDLL(None)
        trim = getattr(libc, "malloc_trim", None)
        if trim is not None:
            trim(0)
    except (OSError, AttributeError):
        pass


def fresh_process_parity(
    image_paths: Sequence[str | Path],
    *,
    repo_root: str | Path | None = None,
    model_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compare in-process and fresh-process ``predict`` output for the same images."""
    from .inference import predict

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    paths = [str(p) for p in image_paths]
    kwargs: dict[str, Any] = {}
    if model_path is not None:
        kwargs["model_path"] = str(model_path)
    if metadata_path is not None:
        kwargs["metadata_path"] = str(metadata_path)
    in_process = predict(paths, **kwargs) if len(paths) > 1 else predict(paths[0], **kwargs)
    release_memory()
    started = time.time()
    script = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(root)!r})\n"
        "from src.images.inference import predict\n"
        f"payload = predict({paths!r}, **{kwargs!r})\n"
        "print(json.dumps(payload, sort_keys=True))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=600,
    )
    elapsed = round(time.time() - started, 3)
    if completed.returncode != 0:
        raise RuntimeError(
            "Fresh-process inference failed:\n" + (completed.stderr or completed.stdout)[-2000:]
        )
    fresh_process = json.loads(completed.stdout.strip().splitlines()[-1])

    def signature(result: dict[str, Any]) -> list[tuple]:
        return [
            (
                entry.get("label"),
                entry.get("class_name"),
                entry.get("class_id"),
                entry.get("plant"),
                entry.get("disease"),
                entry.get("is_healthy"),
                None if entry.get("confidence") is None else round(float(entry["confidence"]), 6),
            )
            for entry in result["predictions"]
        ]

    in_process_sig = signature(in_process)
    fresh_sig = signature(fresh_process)
    return {
        "n_images": len(paths),
        "in_process_predictions": in_process["predictions"],
        "fresh_process_predictions": fresh_process["predictions"],
        "labels_match": [e["label"] for e in in_process["predictions"]]
        == [e["label"] for e in fresh_process["predictions"]],
        "full_match": in_process_sig == fresh_sig,
        "fresh_process_seconds": elapsed,
    }
