"""Model registry, tuning and evaluation helpers for Covertype (A2).

Six approved algorithms (directive section 9) plus a majority-class reference
baseline (not counted):

1. LogisticRegression
2. GaussianNB
3. LinearSVC
4. DecisionTreeClassifier
5. RandomForestClassifier
6. HistGradientBoostingClassifier

Design rules enforced here:

* Every estimator sits in a sklearn ``Pipeline`` with its preprocessing, so
  learned preprocessing is fit on training partitions/folds only.
* Scaling (StandardScaler on the 10 continuous features) is applied for the
  distance/gradient-based algorithms (Logistic Regression, Gaussian NB,
  LinearSVC); tree-based models consume the raw features (scaling is not
  required and would be pure overhead).
* All hyper-parameter searches are bounded ``GridSearchCV`` runs with
  3-fold *group-aware stratified* CV on the training partition only
  (``random_state=42``), scored by macro F1.
* Estimator depth / iteration counts / worker counts are bounded to respect
  the CPU-only, 2-core, ~4 GB environment.
* Convergence warnings are captured and reported, never hidden.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.classification.features import CONTINUOUS_FEATURES, FEATURE_COLUMNS

RANDOM_STATE = 42
N_SEARCH_FOLDS = 3

CONTINUOUS_COLUMNS = list(CONTINUOUS_FEATURES)
INDICATOR_COLUMNS = [c for c in FEATURE_COLUMNS if c not in CONTINUOUS_COLUMNS]


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """Scale continuous features; pass binary indicators through unchanged.

    Must be instantiated fresh per pipeline so it is fit only on the data the
    pipeline sees (training partition / training fold).
    """
    return ColumnTransformer(
        transformers=[
            ("continuous", StandardScaler(), CONTINUOUS_COLUMNS),
            ("indicators", "passthrough", INDICATOR_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# --------------------------------------------------------------------------
# Model specifications
# --------------------------------------------------------------------------
@dataclass
class ModelSpec:
    name: str
    display_name: str
    build: Callable[[], Pipeline]
    grid: dict[str, list[Any]]
    search_n_jobs: int = 2
    rationale: str = ""
    notes: dict[str, Any] = field(default_factory=dict)


def _scaled(estimator) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])


def _raw(estimator) -> Pipeline:
    return Pipeline([("preprocess", "passthrough"), ("model", estimator)])


def model_specs() -> dict[str, ModelSpec]:
    """Bounded search spaces (directive section 10) for the six models."""
    specs: list[ModelSpec] = [
        ModelSpec(
            name="logistic_regression",
            display_name="Logistic Regression",
            build=lambda: _scaled(
                LogisticRegression(
                    solver="lbfgs", max_iter=500, random_state=RANDOM_STATE
                )
            ),
            grid={
                "model__C": [0.1, 1.0, 10.0],
                "model__class_weight": [None, "balanced"],
            },
            rationale=(
                "Multinomial logistic regression on scaled features: a strong "
                "linear probabilistic baseline with calibrated predict_proba."
            ),
        ),
        ModelSpec(
            name="gaussian_nb",
            display_name="Gaussian Naive Bayes",
            build=lambda: _scaled(GaussianNB()),
            grid={"model__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6]},
            search_n_jobs=2,
            rationale=(
                "Fast generative baseline; its conditional-independence "
                "assumption is deliberately naive, which makes it a useful "
                "lower reference for the ensemble methods."
            ),
        ),
        ModelSpec(
            name="linear_svc",
            display_name="Linear SVM (LinearSVC)",
            build=lambda: _scaled(
                LinearSVC(max_iter=5000, random_state=RANDOM_STATE)
            ),
            grid={
                "model__C": [0.1, 1.0],
                "model__class_weight": [None, "balanced"],
            },
            rationale=(
                "Maximum-margin linear classifier; CPU-efficient primal solver "
                "for the 54-feature dense setting. No predict_proba by design, "
                "so inference must not expose probabilities for it."
            ),
        ),
        ModelSpec(
            name="decision_tree",
            display_name="Decision Tree",
            build=lambda: _raw(
                DecisionTreeClassifier(random_state=RANDOM_STATE)
            ),
            grid={
                "model__max_depth": [10, 15, 20],
                "model__min_samples_leaf": [1, 5],
                "model__class_weight": [None, "balanced"],
            },
            search_n_jobs=2,
            rationale=(
                "Interpretable non-linear single tree with bounded depth; "
                "shows how much structure one split hierarchy can capture."
            ),
        ),
        ModelSpec(
            name="random_forest",
            display_name="Random Forest",
            build=lambda: _raw(
                RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)
            ),
            # Depth bounds calibrated by probe runs on this dataset: shallow
            # depths (<=12) underfit covertype badly (val macro F1 0.54-0.64),
            # while 20-24 reaches 0.84-0.88 with a committable compressed
            # artifact. Deeper/unbounded forests were excluded per the
            # directive's bounded-estimator-depth rule and the artifact size
            # budget.
            grid={
                "model__n_estimators": [100, 150],
                "model__max_depth": [20, 24],
                "model__min_samples_leaf": [1, 2],
            },
            # One forest fit at a time: deep forest fits peak near 1 GB RSS
            # each on 406k rows; two concurrent fits would risk OOM in the
            # ~4 GB sandbox (directive: control parallelism AND memory).
            search_n_jobs=1,
            rationale=(
                "Bagged randomized trees: robust to feature scale, handles "
                "non-linear interactions, usually strong on this dataset. "
                "Depth and leaf size are bounded to keep the artifact small "
                "and training CPU-feasible (directive: bounded estimator depth)."
            ),
        ),
        ModelSpec(
            name="hist_gradient_boosting",
            display_name="HistGradientBoosting",
            build=lambda: _raw(
                HistGradientBoostingClassifier(
                    random_state=RANDOM_STATE, min_samples_leaf=10
                )
            ),
            # Bounded grid: learning rate and leaf count are searched;
            # max_iter is fixed a priori at 300 (bounded iteration count) to
            # keep the CPU-only run within budget; min_samples_leaf=10 is a
            # fixed capacity choice (default 20 underfits this dataset).
            grid={
                "model__learning_rate": [0.1, 0.05],
                "model__max_iter": [300],
                "model__max_leaf_nodes": [63, 127],
            },
            search_n_jobs=2,
            rationale=(
                "Histogram-based gradient boosting: the modern CPU-efficient "
                "boosting implementation; typically the most accurate tabular "
                "learner when tuned within iteration/leaf bounds."
            ),
        ),
    ]
    return {spec.name: spec for spec in specs}


def build_reference_baseline() -> Pipeline:
    """Majority-class predictor (reference only — does NOT count as an ML model)."""
    from sklearn.dummy import DummyClassifier

    return Pipeline(
        [
            ("preprocess", "passthrough"),
            ("model", DummyClassifier(strategy="most_frequent",
                                      random_state=RANDOM_STATE)),
        ]
    )


# --------------------------------------------------------------------------
# Training / tuning
# --------------------------------------------------------------------------
def fit_capture_warnings(model: Pipeline, X: pd.DataFrame, y: np.ndarray,
                         fit_kwargs: dict[str, Any] | None = None
                         ) -> tuple[Pipeline, float, list[str]]:
    """Fit while capturing warnings; returns (model, fit_seconds, warnings)."""
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y, **(fit_kwargs or {}))
    elapsed = time.perf_counter() - start
    messages = [f"{w.category.__name__}: {w.message}" for w in caught]
    return model, elapsed, messages


def tune_model(
    spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    scoring: str = "f1_macro",
) -> dict[str, Any]:
    """Bounded GridSearchCV on training-only, group-aware stratified folds."""
    cv = StratifiedGroupKFold(
        n_splits=N_SEARCH_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    search = GridSearchCV(
        estimator=spec.build(),
        param_grid=spec.grid,
        scoring=scoring,
        cv=cv,
        n_jobs=spec.search_n_jobs,
        refit=True,
        return_train_score=False,
        error_score="raise",
        verbose=1,
    )
    start = time.perf_counter()
    fit_warnings: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        search.fit(X_train, y_train, groups=groups_train)
    elapsed = time.perf_counter() - start
    fit_warnings = [f"{w.category.__name__}: {w.message}" for w in caught]

    results = pd.DataFrame(search.cv_results_)
    candidates = []
    for _, row in results.iterrows():
        candidates.append(
            {
                "params": {k: v for k, v in row["params"].items()},
                "mean_test_score": float(row["mean_test_score"]),
                "std_test_score": float(row["std_test_score"]),
                "rank_test_score": int(row["rank_test_score"]),
            }
        )
    return {
        "name": spec.name,
        "display_name": spec.display_name,
        "best_params": search.best_params_,
        "best_cv_macro_f1": float(search.best_score_),
        "candidates": candidates,
        "search_seconds": elapsed,
        "n_candidates": len(candidates),
        "n_folds": N_SEARCH_FOLDS,
        "scoring": scoring,
        "warnings": fit_warnings,
        "estimator": search.best_estimator_,
    }


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def evaluate_classifier(
    model: Pipeline, X: pd.DataFrame, y: np.ndarray
) -> dict[str, float]:
    """Accuracy / balanced accuracy / macro+weighted precision-recall-F1."""
    start = time.perf_counter()
    y_pred = model.predict(X)
    predict_seconds = time.perf_counter() - start
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, y_pred)),
        "macro_precision": float(precision_score(y, y_pred, average="macro",
                                                  zero_division=0)),
        "macro_recall": float(recall_score(y, y_pred, average="macro",
                                           zero_division=0)),
        "macro_f1": float(f1_score(y, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, y_pred, average="weighted",
                                      zero_division=0)),
        "predict_seconds": predict_seconds,
    }


def per_class_report(model: Pipeline, X: pd.DataFrame, y: np.ndarray) -> dict[str, Any]:
    """Per-class precision/recall/F1/support keyed by class id string."""
    y_pred = model.predict(X)
    labels = sorted(np.unique(np.concatenate([y, y_pred])))
    precision = precision_score(y, y_pred, labels=labels, average=None,
                                zero_division=0)
    recall = recall_score(y, y_pred, labels=labels, average=None, zero_division=0)
    f1 = f1_score(y, y_pred, labels=labels, average=None, zero_division=0)
    support = [int((y == label).sum()) for label in labels]
    return {
        str(int(label)): {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "support": s,
        }
        for label, p, r, f, s in zip(labels, precision, recall, f1, support)
    }
