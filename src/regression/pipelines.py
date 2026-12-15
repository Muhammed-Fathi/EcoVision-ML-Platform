"""Model pipelines, bounded search spaces and time-aware search builders (A1).

Exactly the six required algorithms are registered here:

1. Linear Regression            (documented untuned baseline)
2. Ridge Regression
3. Linear Support Vector Regression (LinearSVR)
4. Decision Tree Regressor
5. Random Forest Regressor
6. HistGradientBoostingRegressor

Plus a persistence forecast reference (not one of the six ML algorithms).

All preprocessing (imputation, scaling, one-hot encoding) lives *inside* the
sklearn pipeline, so it is refitted on every training fold — no fold ever sees
statistics computed from its own validation window.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVR
from sklearn.tree import DecisionTreeRegressor

from .features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, STATIONS
from .splitting import RANDOM_STATE

MAX_JOBS = 2  # controlled CPU parallelism (sandbox has 2 cores)

MODEL_ORDER = [
    "linear_regression",
    "ridge",
    "linear_svr",
    "decision_tree",
    "random_forest",
    "hist_gradient_boosting",
]

MODEL_TITLES = {
    "linear_regression": "Linear Regression",
    "ridge": "Ridge Regression",
    "linear_svr": "Linear SVR",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "Hist Gradient Boosting",
}

PERSISTENCE_NAME = "persistence"


def build_preprocessor(scale: bool) -> ColumnTransformer:
    """Median imputation + optional scaling for numerics; one-hot for categoricals.

    ``fit`` happens inside the pipeline, i.e. on the training fold only.
    """
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()) if scale else ("passthrough", "passthrough"),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float32,
                    # Drop the first level of every one-hot group. Without this,
                    # station/wd/season dummies + intercept (+ season being a
                    # deterministic function of month) make the linear design
                    # matrix rank-deficient and the coefficients explode on the
                    # shorter early CV folds.
                    drop="first",
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, list(NUMERIC_FEATURES)),
            ("cat", categorical, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def build_estimator(name: str):
    """Return a fresh, bounded, resource-aware estimator for ``name``."""
    if name == "linear_regression":
        return LinearRegression(fit_intercept=True)
    if name == "ridge":
        return Ridge(alpha=10.0, random_state=RANDOM_STATE)
    if name == "linear_svr":
        return LinearSVR(
            C=1.0,
            epsilon=0.1,
            loss="squared_epsilon_insensitive",
            dual="auto",
            random_state=RANDOM_STATE,
            max_iter=5000,
        )
    if name == "decision_tree":
        return DecisionTreeRegressor(
            max_depth=16, min_samples_leaf=5, random_state=RANDOM_STATE
        )
    if name == "random_forest":
        return RandomForestRegressor(
            # Bounded defaults: the sandbox has 2 cores / 3 GB RAM. The tuned
            # configuration is selected by the search in notebook section 12.
            n_estimators=48,
            max_depth=14,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=1,  # parallelism is owned by the search object
        )
    if name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            learning_rate=0.1,
            max_iter=250,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            random_state=RANDOM_STATE,
            # Deterministic fitting: no random early-stopping hold-out inside a
            # training fold, so fold membership fully determines the fit.
            early_stopping=False,
        )
    raise KeyError(f"Unknown model {name!r}. Registered: {MODEL_ORDER}")


def build_pipeline(name: str) -> Pipeline:
    """Preprocessing + estimator as one serialisable pipeline."""
    scale = name in {"linear_regression", "ridge", "linear_svr"}
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(scale=scale)),
            ("model", build_estimator(name)),
        ]
    )


# --------------------------------------------------------------------------
# Bounded search spaces (documented in the notebook and in tuning_results.csv)
# --------------------------------------------------------------------------

SEARCH_SPACES: dict[str, dict[str, list[Any]]] = {
    "linear_regression": {},  # documented untuned baseline estimator
    "ridge": {"model__alpha": [0.1, 1.0, 10.0, 50.0, 100.0, 500.0]},
    "linear_svr": {
        "model__C": [0.1, 0.5, 1.0, 5.0],
        "model__epsilon": [0.05, 0.1, 0.5],
    },
    "decision_tree": {
        "model__max_depth": [8, 12, 16, None],
        "model__min_samples_leaf": [1, 5, 20],
    },
    "random_forest": {
        "model__n_estimators": [48, 96],
        "model__max_depth": [12, 20],
        "model__min_samples_leaf": [2, 5],
    },
    "hist_gradient_boosting": {
        "model__learning_rate": [0.05, 0.1],
        "model__max_iter": [150, 300],
        "model__max_leaf_nodes": [15, 31],
    },
}

# Randomised search keeps the resource-heavy estimators bounded.
RANDOM_SEARCH_MODELS = {"linear_svr", "random_forest"}
RANDOM_SEARCH_N_ITER = {"linear_svr": 6, "random_forest": 4}

# Random Forest is by far the most expensive estimator in this sandbox (2 cores,
# 3 GB RAM).  Its search therefore runs on a documented, leakage-safe
# chronological subset of the training partition; the *final* fit always uses
# the complete training partition.
RF_TUNING_WINDOW_DAYS = 365


def search_space_size(name: str) -> int:
    space = SEARCH_SPACES.get(name, {})
    if not space:
        return 0
    size = 1
    for values in space.values():
        size *= len(values)
    return size


def build_search(
    name: str,
    folds: Sequence[dict[str, Any]],
    n_jobs: int = MAX_JOBS,
    verbose: int = 1,
):
    """Return a time-aware GridSearchCV/RandomizedSearchCV for ``name``.

    ``folds`` come from ``splitting.time_aware_folds`` and are passed as an
    explicit list of (train_index, validation_index) pairs so that the CV
    contract is auditable rather than implicit.
    """
    cv = [(f["train_index"], f["validation_index"]) for f in folds]
    if name not in RANDOM_SEARCH_MODELS:
        return GridSearchCV(
            estimator=build_pipeline(name),
            param_grid=SEARCH_SPACES[name],
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=n_jobs,
            refit=True,
            return_train_score=False,
            verbose=verbose,
        )
    return RandomizedSearchCV(
        estimator=build_pipeline(name),
        param_distributions=SEARCH_SPACES[name],
        n_iter=RANDOM_SEARCH_N_ITER[name],
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=n_jobs,
        refit=True,
        random_state=RANDOM_STATE,
        return_train_score=False,
        verbose=verbose,
    )


def candidate_grid(name: str) -> list[dict[str, Any]]:
    """Materialise every candidate combination (for documentation/evidence)."""
    space = SEARCH_SPACES.get(name, {})
    if not space:
        return [{}]
    keys = list(space.keys())
    grids: list[dict[str, Any]] = [{}]
    for key in keys:
        grids = [dict(g, **{key: value}) for g in grids for value in space[key]]
    return grids


def select_tuning_rows(frame, name: str):
    """Return (tuning_frame, description) for the search stage of ``name``.

    Only Random Forest uses a subset: the most recent ``RF_TUNING_WINDOW_DAYS``
    of the training partition.  The subset is chronological, contains every
    station, and is strictly inside the training partition, so no validation or
    test information can enter the search.  All other models tune on the full
    training partition.
    """
    if name != "random_forest":
        return frame, "full_training_partition"
    train_end = frame["issuance_ts"].max()
    cutoff = train_end - pd.Timedelta(days=RF_TUNING_WINDOW_DAYS)
    subset = frame[frame["issuance_ts"] > cutoff].copy()
    if subset.empty:
        raise ValueError("Random Forest tuning subset is empty.")
    return subset, (
        f"chronological_subset_last_{RF_TUNING_WINDOW_DAYS}d_of_training_partition "
        f"({cutoff.isoformat()} < issuance_ts <= {train_end.isoformat()})"
    )


def persistence_predictions(frame) -> np.ndarray:
    """Persistence forecast: current PM2.5 observation at issuance time t."""
    values = frame["pm25_t"].to_numpy(dtype=np.float64)
    return values
