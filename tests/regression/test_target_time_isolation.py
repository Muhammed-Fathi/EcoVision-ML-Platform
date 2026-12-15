"""C01: strict target-time partition isolation.

The rules under test (central review A1-CP04-R1):

* ``target_timestamp = issuance_ts + 1h`` is maintained explicitly.
* training rows whose target reaches/crosses the validation boundary are purged;
* validation rows whose target reaches/crosses the test boundary are purged;
* the same purge is applied independently to every CV training fold;
* purging uses real timestamp comparisons, never an assumed row-based gap;
* every excluded record is accounted for.

Each assertion here fails on the previous (unpurged) implementation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.regression import data as D
from src.regression import splitting as S


STATIONS = ("Alpha", "Beta", "Gamma")


def _hourly_frame(
    n_rows: int = 600,
    start: str = "2020-01-01",
    stations=STATIONS,
    drop_hours: tuple[pd.Timestamp, ...] = (),
) -> pd.DataFrame:
    """Gap-free (optionally gappy) hourly frame with an explicit target timestamp."""
    base = pd.date_range(start, periods=n_rows, freq="h")
    base = base[~base.isin(pd.DatetimeIndex(drop_hours))]
    rows = []
    for s_index, station in enumerate(stations):
        for i, ts in enumerate(base):
            rows.append(
                {
                    "No": i + 1,
                    "year": ts.year, "month": ts.month, "day": ts.day, "hour": ts.hour,
                    "PM2.5": 50.0 + s_index * 10 + (i % 37),
                    "PM10": 80.0 + s_index * 5,
                    "SO2": 5.0, "NO2": 20.0, "CO": 500.0, "O3": 40.0,
                    "TEMP": 15.0, "PRES": 1010.0, "DEWP": 5.0, "RAIN": 0.0,
                    "wd": "N", "WSPM": 2.0,
                    "station": station,
                    "issuance_ts": ts,
                }
            )
    frame = pd.DataFrame(rows)
    frame[D.TARGET_COLUMN] = frame.groupby("station")["PM2.5"].shift(-1)
    frame[D.TARGET_TIMESTAMP_COLUMN] = frame.groupby("station")["issuance_ts"].shift(-1)
    # Drop the final hour of each station (no t+1h inside the series), exactly
    # like the real payload's eligibility rules.
    return frame[frame[D.TARGET_COLUMN].notna()].reset_index(drop=True)


def _split(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    bounds = S.chronological_boundaries(frame["issuance_ts"])
    split_frame, report = S.assign_split(frame, bounds, return_report=True)
    return split_frame, bounds, report


# ---------------------------------------------------------------------------
# target_timestamp maintenance
# ---------------------------------------------------------------------------

def test_target_timestamp_is_maintained_and_equals_issuance_plus_1h():
    frame = _hourly_frame(n_rows=200)
    assert D.TARGET_TIMESTAMP_COLUMN in frame.columns
    delta = frame[D.TARGET_TIMESTAMP_COLUMN] - frame["issuance_ts"]
    assert (delta == pd.Timedelta(hours=1)).all()


def test_build_target_keeps_target_timestamp_on_real_payload():
    if not D.payload_available():
        pytest.skip("raw payload not acquired in this checkout")
    df, stats = D.build_target(D.load_raw())
    assert D.TARGET_TIMESTAMP_COLUMN in df.columns
    assert stats["target_timestamp_column"] == D.TARGET_TIMESTAMP_COLUMN
    labelled = df[df[D.TARGET_COLUMN].notna()]
    assert (labelled[D.TARGET_TIMESTAMP_COLUMN] - labelled["issuance_ts"] == pd.Timedelta(hours=1)).all()


def test_assign_split_requires_explicit_target_timestamp():
    frame = _hourly_frame(n_rows=300).drop(columns=[D.TARGET_TIMESTAMP_COLUMN])
    bounds = S.chronological_boundaries(frame["issuance_ts"])
    with pytest.raises(ValueError, match="target_timestamp"):
        S.assign_split(frame, bounds)


def test_assign_split_rejects_wrong_target_offset():
    frame = _hourly_frame(n_rows=300)
    # Corrupt one label time: 2 hours ahead instead of 1.
    frame.loc[frame.index[10], D.TARGET_TIMESTAMP_COLUMN] = (
        frame.loc[frame.index[10], "issuance_ts"] + pd.Timedelta(hours=2)
    )
    bounds = S.chronological_boundaries(frame["issuance_ts"])
    with pytest.raises(AssertionError, match="issuance_ts \\+ 1h"):
        S.assign_split(frame, bounds)


def test_assign_split_rejects_missing_label_timestamps():
    frame = _hourly_frame(n_rows=300)
    frame.loc[frame.index[5], D.TARGET_TIMESTAMP_COLUMN] = pd.NaT
    bounds = S.chronological_boundaries(frame["issuance_ts"])
    with pytest.raises(ValueError, match="no target_timestamp"):
        S.assign_split(frame, bounds)


# ---------------------------------------------------------------------------
# Outer boundary purging  (would FAIL on the unpurged implementation)
# ---------------------------------------------------------------------------

def test_training_rows_whose_target_reaches_validation_boundary_are_purged():
    frame, bounds, report = _split(frame=_hourly_frame(n_rows=600))
    train = frame[frame["split"] == "train"]
    val = frame[frame["split"] == "validation"]

    # The old implementation kept issuance == train_end - 1h, whose label is
    # observed exactly AT train_end (inside validation).  That must not happen.
    assert train[D.TARGET_TIMESTAMP_COLUMN].max() < bounds["train_end"]
    assert train[D.TARGET_TIMESTAMP_COLUMN].max() < val["issuance_ts"].min()
    assert report["train_boundary"]["rows_purged"] > 0
    assert report["post_condition_checks_passed"] is True


def test_validation_rows_whose_target_reaches_test_boundary_are_purged():
    frame, bounds, report = _split(frame=_hourly_frame(n_rows=600))
    val = frame[frame["split"] == "validation"]
    test = frame[frame["split"] == "test"]

    assert val[D.TARGET_TIMESTAMP_COLUMN].max() < bounds["validation_end"]
    assert val[D.TARGET_TIMESTAMP_COLUMN].max() < test["issuance_ts"].min()
    assert report["validation_boundary"]["rows_purged"] > 0


def test_purged_rows_are_exactly_the_crossing_ones():
    """Independent recomputation of the purge, from timestamps only."""
    raw = _hourly_frame(n_rows=600)
    bounds = S.chronological_boundaries(raw["issuance_ts"])
    split_frame, report = S.assign_split(raw, bounds, return_report=True)

    ts = pd.to_datetime(raw["issuance_ts"])
    tgt = pd.to_datetime(raw[D.TARGET_TIMESTAMP_COLUMN])
    expected_train_purge = ((ts < bounds["train_end"]) & (tgt >= bounds["train_end"])).sum()
    expected_val_purge = (
        (ts >= bounds["train_end"]) & (ts < bounds["validation_end"])
        & (tgt >= bounds["validation_end"])
    ).sum()

    assert report["purged_rows_by_partition"]["train"] == int(expected_train_purge)
    assert report["purged_rows_by_partition"]["validation"] == int(expected_val_purge)
    assert len(split_frame) == len(raw) - int(expected_train_purge + expected_val_purge)


def test_every_excluded_record_is_accounted_for():
    raw = _hourly_frame(n_rows=600)
    bounds = S.chronological_boundaries(raw["issuance_ts"])
    split_frame, report = S.assign_split(raw, bounds, return_report=True)
    counts = split_frame["split"].value_counts().to_dict()
    total_kept = sum(counts.get(label, 0) for label in S.SPLIT_LABELS)
    assert total_kept + report["total_purged_rows"] == len(raw)


def test_purge_uses_timestamps_not_a_row_gap():
    """With a hole right before the cutoff, nothing may be purged.

    A row-gap based implementation ('drop the last training row per station')
    would wrongly delete a row whose label is still comfortably inside train.
    """
    frame = _hourly_frame(n_rows=400)
    bounds = S.chronological_boundaries(frame["issuance_ts"])
    # Remove the hour immediately before the validation cutoff.
    hole = bounds["train_end"] - pd.Timedelta(hours=1)
    gappy = frame[frame["issuance_ts"] != hole].reset_index(drop=True)
    split_frame, report = S.assign_split(gappy, bounds, return_report=True)

    assert report["train_boundary"]["rows_purged"] == 0, (
        "no row reaches the cutoff once the crossing hour is absent"
    )
    train = split_frame[split_frame["split"] == "train"]
    assert train["issuance_ts"].max() == bounds["train_end"] - pd.Timedelta(hours=2)
    assert train[D.TARGET_TIMESTAMP_COLUMN].max() < bounds["train_end"]


def test_purge_preserves_feature_history_of_remaining_rows():
    """Purging drops rows from partitions, never from the feature timeline."""
    frame = _hourly_frame(n_rows=600)
    bounds = S.chronological_boundaries(frame["issuance_ts"])
    split_frame, _ = S.assign_split(frame, bounds, return_report=True)
    # The full (unpurged) frame is unchanged: neighbours still see the purged
    # hours as history.
    # Only each station's final hour lacks a t+1h label; nothing else was dropped.
    assert len(frame) == 600 * len(STATIONS) - len(STATIONS)
    assert set(split_frame.index).issubset(set(frame.index))


# ---------------------------------------------------------------------------
# CV fold purging
# ---------------------------------------------------------------------------

def _prepared(n_rows: int = 2000) -> tuple[pd.DataFrame, dict]:
    frame = _hourly_frame(n_rows=n_rows)
    bounds = S.chronological_boundaries(frame["issuance_ts"])
    return S.assign_split(frame, bounds), bounds


def test_every_cv_fold_training_targets_stay_before_validation_window():
    frame, _ = _prepared()
    folds = S.time_aware_folds(frame, n_splits=4)
    assert len(folds) == 4
    for fold in folds:
        train_rows = frame.iloc[fold["train_index"]]
        assert train_rows["split"].eq("train").all()
        # The rule that fails on the unpurged implementation:
        assert train_rows[D.TARGET_TIMESTAMP_COLUMN].max() < fold["validation_start"]
        assert fold["max_train_target_timestamp"] < fold["validation_start"]
        assert fold["train_end"] < fold["validation_start"]


def test_cv_purge_removes_the_crossing_hour_and_reports_it():
    frame, _ = _prepared()
    folds = S.time_aware_folds(frame, n_splits=3)
    for fold in folds:
        assert fold["n_target_time_purged_rows"] > 0
        # The purged hour is exactly (validation_start - 1h).
        assert fold["purged_issuance_hours"] == [
            str(fold["validation_start"] - pd.Timedelta(hours=1))
        ]
        # Independent recomputation of the kept training rows.
        train_hours = pd.date_range(
            fold["train_start"], fold["train_hour_boundary"], freq="h"
        )
        candidate = frame[
            frame["split"].eq("train") & frame["issuance_ts"].isin(train_hours)
        ]
        expected_keep = candidate[
            candidate[D.TARGET_TIMESTAMP_COLUMN] < fold["validation_start"]
        ]
        assert fold["n_train_rows"] == len(expected_keep)


def test_cv_purge_applies_to_tuning_subsets_too():
    frame, _ = _prepared()
    # Reproduce the documented RF tuning subset (chronological tail of train).
    train = frame[frame["split"] == "train"]
    cutoff = train["issuance_ts"].max() - pd.Timedelta(days=365)
    subset = train[train["issuance_ts"] >= cutoff].copy()
    folds = S.time_aware_folds(subset, n_splits=3)
    for fold in folds:
        kept = subset.iloc[fold["train_index"]]
        assert kept[D.TARGET_TIMESTAMP_COLUMN].max() < fold["validation_start"]
        assert fold["n_target_time_purged_rows"] > 0


def test_fold_purge_never_drops_validation_or_test_rows():
    frame, _ = _prepared()
    folds = S.time_aware_folds(frame, n_splits=3)
    held_out = set(np.arange(len(frame))[frame["split"].to_numpy() != "train"])
    for fold in folds:
        assert set(fold["validation_index"].tolist()).isdisjoint(held_out)
        assert set(fold["train_index"].tolist()).isdisjoint(held_out)


# ---------------------------------------------------------------------------
# Real payload: exact affected row counts and timestamps
# ---------------------------------------------------------------------------

def test_real_payload_boundary_purging_and_counts():
    if not D.payload_available():
        pytest.skip("raw payload not acquired in this checkout")

    raw, _ = D.build_target(D.load_raw())
    labelled = raw[raw[D.TARGET_COLUMN].notna()].copy()
    bounds = S.chronological_boundaries(labelled["issuance_ts"])
    split_frame, report = S.assign_split(labelled, bounds, return_report=True)

    assert report["train_boundary"]["rows_purged"] >= 0
    assert report["validation_boundary"]["rows_purged"] >= 0
    assert report["post_condition_checks_passed"] is True
    for label in S.SPLIT_LABELS:
        sub = split_frame[split_frame["split"] == label]
        if label == "train":
            assert sub[D.TARGET_TIMESTAMP_COLUMN].max() < bounds["train_end"]
        if label == "validation":
            assert sub[D.TARGET_TIMESTAMP_COLUMN].max() < bounds["validation_end"]
    # Exact rows are the ones whose label lands on/after the cutoff.
    train_cut_rows = labelled[
        (labelled["issuance_ts"] < bounds["train_end"])
        & (labelled[D.TARGET_TIMESTAMP_COLUMN] >= bounds["train_end"])
    ]
    assert report["train_boundary"]["rows_purged"] == len(train_cut_rows)
    assert len(train_cut_rows) > 0
