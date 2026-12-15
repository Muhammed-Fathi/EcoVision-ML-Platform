"""A1 leakage guards: causality, station isolation and fold-safe preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.regression import features as F
from src.regression import pipelines as P
from src.regression import splitting as S
from src.regression import data as D


# --------------------------------------------------------------------------
# Synthetic fixture: 3 stations x 400 gap-free hourly rows
# --------------------------------------------------------------------------

def _synthetic(n_rows: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    stations = ["Alpha", "Beta", "Gamma"]
    base = pd.date_range("2020-01-01", periods=n_rows, freq="h")
    rows = []
    for station in stations:
        level = rng.normal(80, 30, size=n_rows).clip(1)
        for i, ts in enumerate(base):
            rows.append(
                {
                    "No": i + 1,
                    "year": ts.year, "month": ts.month, "day": ts.day, "hour": ts.hour,
                    "PM2.5": float(level[i]),
                    "PM10": float(level[i] * 1.4),
                    "SO2": float(rng.normal(10, 3)),
                    "NO2": float(rng.normal(30, 10)),
                    "CO": float(rng.normal(900, 200)),
                    "O3": float(rng.normal(40, 15)),
                    "TEMP": float(rng.normal(15, 10)),
                    "PRES": float(rng.normal(1010, 10)),
                    "DEWP": float(rng.normal(5, 8)),
                    "RAIN": float(rng.choice([0.0, 0.0, 0.0, 1.5])),
                    "wd": str(rng.choice(F.WIND_DIRECTIONS)),
                    "WSPM": float(rng.normal(2, 1)),
                    "station": station,
                    "issuance_ts": ts,
                }
            )
    return pd.DataFrame(rows)


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    return F.build_feature_frame(frame)


# --------------------------------------------------------------------------
# No future-derived features
# --------------------------------------------------------------------------

def test_features_are_invariant_to_future_perturbation():
    """Changing observations after time T must not change features at or before T."""
    raw = _synthetic()
    baseline = _features(raw)

    # Perturb EVERYTHING strictly after a cut point, in all stations.
    unique_hours = pd.DatetimeIndex(sorted(raw["issuance_ts"].unique()))
    cut = unique_hours[len(unique_hours) // 2]
    perturbed = raw.copy()
    future_mask = perturbed["issuance_ts"] > cut
    for column in ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]:
        perturbed.loc[future_mask, column] = perturbed.loc[future_mask, column] + 1234.5
    changed = _features(perturbed)

    columns_to_check = [
        c for c in F.FEATURE_COLUMNS
    ]
    up_to_cut = ~future_mask
    left = baseline.loc[up_to_cut, columns_to_check].reset_index(drop=True)
    right = changed.loc[up_to_cut, columns_to_check].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=0, atol=0)


def test_rolling_windows_are_trailing_not_centred():
    """A trailing window ending at t must equal the same window recomputed by hand."""
    raw = _synthetic(n_rows=60)
    feats = _features(raw)
    station = "Alpha"
    group = feats[feats["station"] == station].sort_values("issuance_ts")
    raw_station = raw[raw["station"] == station].sort_values("issuance_ts")["PM2.5"].to_numpy()

    target_row = group.iloc[40]
    window = raw_station[40 - 24 + 1: 40 + 1]
    assert len(window) == 24
    assert target_row["pm25_rollmean24"] == pytest.approx(np.mean(window), rel=1e-6)
    # A centred window would include element 41 -> must not match the feature.
    centred = raw_station[40 - 11: 40 + 13]
    assert not np.isclose(target_row["pm25_rollmean24"], np.mean(centred))


def test_lag_features_equal_within_station_shift():
    raw = _synthetic()
    feats = _features(raw)
    for station, group in feats.groupby("station"):
        group = group.sort_values("issuance_ts")
        expected = group["pm25_t"].shift(24)
        pd.testing.assert_series_equal(
            group["pm25_lag24"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
        )


# --------------------------------------------------------------------------
# Station isolation
# --------------------------------------------------------------------------

def test_station_isolation_of_lag_features():
    """Editing station B's history must not change station A's features."""
    raw = _synthetic()
    baseline = _features(raw)

    other = raw.copy()
    mask = other["station"] == "Beta"
    other.loc[mask, "PM2.5"] = other.loc[mask, "PM2.5"] * 100 + 55
    other.loc[mask, "PM10"] = other.loc[mask, "PM10"] * 100 + 55
    changed = _features(other)

    alpha = baseline["station"] == "Alpha"
    columns_to_check = [c for c in F.FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(
        baseline.loc[alpha, columns_to_check].reset_index(drop=True),
        changed.loc[alpha, columns_to_check].reset_index(drop=True),
        check_exact=False, rtol=0, atol=0,
    )


def test_no_cross_station_row_order_dependency():
    """Concatenating stations in a different order must not change features."""
    raw = _synthetic()
    shuffled = pd.concat(
        [raw[raw["station"] == s] for s in ["Gamma", "Alpha", "Beta"]],
        ignore_index=True,
    )
    a = _features(raw).sort_values(["station", "issuance_ts"]).reset_index(drop=True)
    b = _features(shuffled).sort_values(["station", "issuance_ts"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        a[F.FEATURE_COLUMNS], b[F.FEATURE_COLUMNS], check_exact=False, rtol=0, atol=0
    )


def test_history_requirement_excludes_short_history_rows():
    raw = _synthetic(n_rows=F.HISTORY_HOURS + 10)
    feats = _features(raw)
    mask = F.eligible_history_mask(feats)
    for station, group in feats.groupby("station"):
        positions = group["history_position"].to_numpy()
        assert positions.min() == 0
        assert positions.max() == F.HISTORY_HOURS + 9
        first_eligible = group.loc[mask.reindex(group.index), "history_position"].min()
        assert first_eligible == F.HISTORY_HOURS
    # Rows without full history must be excluded, never padded with invented lags.
    assert int((~mask).sum()) == 3 * F.HISTORY_HOURS


# --------------------------------------------------------------------------
# Chronological partitions and fold safety
# --------------------------------------------------------------------------

def _prepared_frame(n_rows: int = 2000) -> pd.DataFrame:
    raw = _synthetic(n_rows=n_rows)
    with_target = raw.copy()
    with_target[D.TARGET_COLUMN] = raw.groupby("station")["PM2.5"].shift(-1)
    # C01: the label's observation time is maintained explicitly, exactly as
    # data.build_target() does for the real payload.
    with_target[D.TARGET_TIMESTAMP_COLUMN] = raw.groupby("station")["issuance_ts"].shift(-1)
    feats = _features(with_target)
    feats = feats[F.eligible_history_mask(feats) & feats[D.TARGET_COLUMN].notna()].copy()
    bounds = S.chronological_boundaries(feats["issuance_ts"])
    return S.assign_split(feats, bounds), bounds


def test_partitions_are_globally_chronological():
    frame, bounds = _prepared_frame()
    train = frame[frame["split"] == "train"]
    val = frame[frame["split"] == "validation"]
    test = frame[frame["split"] == "test"]
    assert train["issuance_ts"].max() < bounds["train_end"]
    assert val["issuance_ts"].min() >= bounds["train_end"]
    assert val["issuance_ts"].max() < bounds["validation_end"]
    assert test["issuance_ts"].min() >= bounds["validation_end"]
    # Every station uses the SAME global boundaries.
    for station, group in frame.groupby("station"):
        assert group[group["split"] == "train"]["issuance_ts"].max() < bounds["train_end"]
        assert group[group["split"] == "test"]["issuance_ts"].min() >= bounds["validation_end"]


def test_partition_sizes_are_approximately_70_15_15():
    frame, _ = _prepared_frame()
    shares = frame["split"].value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.70, abs=0.02)
    assert shares["validation"] == pytest.approx(0.15, abs=0.02)
    assert shares["test"] == pytest.approx(0.15, abs=0.02)


def test_every_training_fold_ends_before_its_validation_window():
    frame, _ = _prepared_frame()
    folds = S.time_aware_folds(frame, n_splits=4)
    assert len(folds) == 4
    for fold in folds:
        assert fold["train_end"] < fold["validation_start"]
        assert fold["train_start"] <= fold["train_end"]
        assert fold["validation_start"] <= fold["validation_end"]
        # fold rows really belong to those timestamps
        sub = frame.iloc[fold["train_index"]]
        assert sub["issuance_ts"].max() <= fold["train_end"]
        sub_val = frame.iloc[fold["validation_index"]]
        assert sub_val["issuance_ts"].min() >= fold["validation_start"]


def test_validation_and_test_rows_never_appear_in_any_fold():
    frame, _ = _prepared_frame()
    folds = S.time_aware_folds(frame, n_splits=3)
    held_out_positions = set(np.arange(len(frame))[frame["split"].to_numpy() != "train"])
    for fold in folds:
        assert set(fold["train_index"].tolist()).isdisjoint(held_out_positions)
        assert set(fold["validation_index"].tolist()).isdisjoint(held_out_positions)


# --------------------------------------------------------------------------
# Fold-safe preprocessing
# --------------------------------------------------------------------------

def test_preprocessor_is_refit_on_each_fold_only():
    """Imputer/scaler statistics must come from the fold's training rows only."""
    frame, _ = _prepared_frame(n_rows=1200)
    folds = S.time_aware_folds(frame, n_splits=3)
    fold = folds[0]
    train_rows = frame.iloc[fold["train_index"]]
    val_rows = frame.iloc[fold["validation_index"]]

    pipe = P.build_pipeline("ridge")
    pipe.fit(train_rows[F.FEATURE_COLUMNS], train_rows[D.TARGET_COLUMN])
    fitted_median = pipe.named_steps["preprocess"].named_transformers_["num"][
        "imputer"
    ].statistics_

    expected = train_rows[F.NUMERIC_FEATURES].median().to_numpy(dtype=np.float64)
    np.testing.assert_allclose(np.asarray(fitted_median, dtype=float), expected, rtol=1e-6)

    # The same statistic computed from the WHOLE frame (train+validation) must
    # differ — otherwise the test would be vacuous.
    all_median = frame[F.NUMERIC_FEATURES].median().to_numpy(dtype=np.float64)
    assert not np.allclose(np.asarray(fitted_median, dtype=float), all_median), (
        "fixture too small: fold median equals full-frame median, test is vacuous"
    )

    # Scaling statistics likewise come from the fold training rows only.
    scaler = pipe.named_steps["preprocess"].named_transformers_["num"]["scaler"]
    expected_mean = train_rows[F.NUMERIC_FEATURES].mean().to_numpy(dtype=np.float64)
    np.testing.assert_allclose(scaler.mean_, expected_mean, rtol=1e-5)

    # And the fitted pipeline must produce predictions on the validation rows
    # without refitting (no leakage at predict time).
    preds = pipe.predict(val_rows[F.FEATURE_COLUMNS])
    assert np.isfinite(preds).all()
    assert len(preds) == len(val_rows)


def test_one_hot_encoder_ignores_unseen_categories_in_validation():
    frame, _ = _prepared_frame(n_rows=800)
    folds = S.time_aware_folds(frame, n_splits=3)
    fold = folds[0]
    train_rows = frame.iloc[fold["train_index"]]
    val_rows = frame.iloc[fold["validation_index"]].copy()
    # Inject an unseen station into the validation window.
    val_rows = pd.concat(
        [val_rows, train_rows.iloc[[0]].assign(station="UNSEEN_STATION")],
        ignore_index=True,
    )
    pipe = P.build_pipeline("ridge")
    pipe.fit(train_rows[F.FEATURE_COLUMNS], train_rows[D.TARGET_COLUMN])
    preds = pipe.predict(val_rows[F.FEATURE_COLUMNS])
    assert np.isfinite(preds).all()
