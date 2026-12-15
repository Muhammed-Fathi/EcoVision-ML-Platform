"""Model specifications, group-aware tuning and evaluation for A3.

Three required supervised model families (classical scikit-learn only):

1. **Linear Support Vector Machine** -- ``LinearSVC`` inside a pipeline
   ``StandardScaler -> PCA -> LinearSVC``.  The PCA stage is fitted **inside**
   the pipeline on training data only; it keeps liblinear tractable on this
   CPU sandbox while retaining the most important variance directions.
2. **Random Forest Classifier** -- ``RandomForestClassifier`` on the raw
   feature vector.
3. **K-Nearest Neighbours Classifier** -- ``KNeighborsClassifier`` on the
   standardised feature vector (``StandardScaler -> KNN``).

Every estimator is a pure scikit-learn object (no notebook-local classes), so
``joblib`` artifacts are portable. Tuning uses **group-safe cross-validation**
over the tuning subset of ``train_fit`` (never the validation subset and never
the held-out test) and selects by macro F1. Finalists are trained on ``train_fit`` and compared on validation. The frozen
winner remains fitted on ``train_fit`` for the held-out test and export.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

RANDOM_STATE = 42


# --------------------------------------------------------------------------
# Metric helpers
# --------------------------------------------------------------------------


def compute_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Accuracy, balanced accuracy, macro/weighted precision, recall, F1."""
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        f1_score,
        precision_score,
        recall_score,
    )

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
    }


# --------------------------------------------------------------------------
# Pipeline builders (pure sklearn objects)
# --------------------------------------------------------------------------


def build_linear_svc_pipeline(
    *,
    C: float = 0.01,
    class_weight: str | None = "balanced",
    pca_components: int = 256,
    random_state: int = RANDOM_STATE,
    max_iter: int = 1000,
    tol: float = 1e-3,
):
    from sklearn.decomposition import PCA
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_components, svd_solver="randomized", random_state=random_state)),
            (
                "clf",
                LinearSVC(
                    C=C,
                    class_weight=class_weight,
                    random_state=random_state,
                    max_iter=max_iter,
                    tol=tol,
                ),
            ),
        ]
    )


def build_random_forest_pipeline(
    *,
    n_estimators: int = 200,
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    n_jobs: int = -1,
    random_state: int = RANDOM_STATE,
):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline

    return Pipeline(
        steps=[
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    n_jobs=n_jobs,
                    random_state=random_state,
                ),
            )
        ]
    )


def build_knn_pipeline(
    *,
    n_neighbors: int = 5,
    weights: str = "distance",
    metric: str = "euclidean",
    n_jobs: int = -1,
):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                KNeighborsClassifier(
                    n_neighbors=n_neighbors,
                    weights=weights,
                    metric=metric,
                    n_jobs=n_jobs,
                ),
            ),
        ]
    )


# --------------------------------------------------------------------------
# Group-aware tuning
# --------------------------------------------------------------------------


@dataclass
class TuningResult:
    model_family: str
    candidates: list[dict[str, Any]] = field(default_factory=list)
    best_params: dict[str, Any] = field(default_factory=dict)
    best_score: float = float("-inf")
    total_seconds: float = 0.0


def _fit_and_score_fold(
    builder,
    params: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[float, float, Any]:
    started = time.time()
    estimator = builder(**params)
    estimator.fit(X_train, y_train)
    predictions = estimator.predict(X_val)
    elapsed = time.time() - started
    metrics = compute_metrics(y_val, predictions)
    return metrics["macro_f1"], elapsed, predictions


def tune_model_family(
    *,
    family: str,
    builder,
    candidates: Sequence[dict[str, Any]],
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    max_folds: int | None = None,
    verbose: bool = True,
) -> TuningResult:
    """Evaluate candidate hyper-parameter sets with group-safe CV on ``X``/``y``.

    ``folds`` holds the precomputed group-safe CV fold id for every row of
    ``X``/``y`` (which is the group-safe tuning subset inside ``train_fit``).
    """
    result = TuningResult(model_family=family)
    started_all = time.time()
    fold_ids = sorted(set(int(f) for f in folds))
    if max_folds is not None:
        fold_ids = fold_ids[:max_folds]

    for params in candidates:
        fold_scores: list[float] = []
        fold_seconds: list[float] = []
        for fold in fold_ids:
            val_mask = folds == fold
            train_mask = ~val_mask
            macro_f1, elapsed, _ = _fit_and_score_fold(
                builder,
                params,
                X[train_mask],
                y[train_mask],
                X[val_mask],
                y[val_mask],
            )
            fold_scores.append(macro_f1)
            fold_seconds.append(elapsed)
        mean_score = float(np.mean(fold_scores))
        record = {
            "model_family": family,
            "params": dict(params),
            "cv_macro_f1_mean": mean_score,
            "cv_macro_f1_std": float(np.std(fold_scores)),
            "cv_fold_scores": [round(s, 6) for s in fold_scores],
            "cv_fold_seconds": [round(s, 2) for s in fold_seconds],
            "cv_total_seconds": round(float(sum(fold_seconds)), 2),
        }
        result.candidates.append(record)
        if verbose:
            print(
                f"  [{family}] {params} -> macro_f1={mean_score:.4f} "
                f"(folds={len(fold_ids)}, {sum(fold_seconds):.1f}s)",
                flush=True,
            )
        if mean_score > result.best_score:
            result.best_score = mean_score
            result.best_params = dict(params)

    result.total_seconds = round(time.time() - started_all, 2)
    return result
