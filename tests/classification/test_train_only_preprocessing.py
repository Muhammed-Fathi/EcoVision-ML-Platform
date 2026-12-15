"""Train-only preprocessing tests (leakage prevention for learned transforms)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.classification.features import FEATURE_COLUMNS, TARGET_COLUMN
from src.classification.training import (
    CONTINUOUS_COLUMNS,
    build_preprocessor,
    model_specs,
)


def _synthetic(n: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = rng.normal(loc=1000, scale=300, size=(n, len(CONTINUOUS_COLUMNS)))
    # make train/test halves clearly different so leakage would be detectable
    data[n // 2 :, :] += 500
    frame = pd.DataFrame(data, columns=CONTINUOUS_COLUMNS)
    indicators = np.zeros((n, len(FEATURE_COLUMNS) - len(CONTINUOUS_COLUMNS)))
    indicators[:, 0] = 1
    indicators[:, 10] = 1
    for i, col in enumerate(
        [c for c in FEATURE_COLUMNS if c not in CONTINUOUS_COLUMNS]
    ):
        frame[col] = indicators[:, i]
    frame[TARGET_COLUMN] = rng.integers(1, 8, size=n)
    return frame


def test_scaler_statistics_come_from_training_rows_only():
    frame = _synthetic()
    train = frame.iloc[:200]
    validation = frame.iloc[200:]

    pre = build_preprocessor()
    pre.fit(train)

    scaler = pre.named_transformers_["continuous"]
    expected_train_means = train[CONTINUOUS_COLUMNS].mean().to_numpy()
    full_means = frame[CONTINUOUS_COLUMNS].mean().to_numpy()

    np.testing.assert_allclose(scaler.mean_, expected_train_means, rtol=1e-9)
    # the validation half was shifted by +500: if it had leaked into the fit,
    # the scaler means would match the full-data means instead
    assert not np.allclose(scaler.mean_, full_means, rtol=1e-6)
    # transform applies (does not refit) on unseen rows
    transformed = pre.transform(validation)
    assert transformed.shape == (len(validation), len(FEATURE_COLUMNS))


def test_every_model_pipeline_contains_fitted_preprocessing_step():
    for name, spec in model_specs().items():
        pipeline = spec.build()
        assert "preprocess" in pipeline.named_steps, name
        # param grids must be bounded and reference the model step
        assert spec.grid, name
        assert all(key.startswith("model__") for key in spec.grid), name


def test_scaled_models_scale_continuous_and_pass_indicators():
    frame = _synthetic()
    spec = model_specs()["logistic_regression"]
    pipeline = spec.build()
    pipeline.fit(frame[FEATURE_COLUMNS], frame[TARGET_COLUMN].to_numpy())

    pre = pipeline.named_steps["preprocess"]
    scaler = pre.named_transformers_["continuous"]
    assert scaler.mean_.shape == (len(CONTINUOUS_COLUMNS),)

    # indicator block must pass through byte-identical (not scaled)
    indicator_columns = [c for c in FEATURE_COLUMNS if c not in CONTINUOUS_COLUMNS]
    transformed = pre.transform(frame[FEATURE_COLUMNS])
    np.testing.assert_allclose(
        transformed[:, len(CONTINUOUS_COLUMNS):],
        frame[indicator_columns].to_numpy(dtype=float),
        rtol=0,
        atol=0,
    )


def test_tree_models_do_not_scale_features():
    frame = _synthetic()
    spec = model_specs()["random_forest"]
    pipeline = spec.build()
    pipeline.fit(frame[FEATURE_COLUMNS], frame[TARGET_COLUMN].to_numpy())
    assert pipeline.named_steps["preprocess"] == "passthrough"


def test_tuning_is_bounded():
    """Directive section 10: bounded search spaces on training-only folds."""
    from src.classification.training import N_SEARCH_FOLDS

    assert N_SEARCH_FOLDS <= 5
    for name, spec in model_specs().items():
        combos = 1
        for values in spec.grid.values():
            combos *= len(values)
        assert combos <= 12, f"{name} grid too large: {combos} candidates"
        assert spec.search_n_jobs <= 2, f"{name} must respect 2-core budget"
