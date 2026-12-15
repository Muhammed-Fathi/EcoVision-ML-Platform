"""A1 tests: exact one-hour target alignment and station isolation of the label."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.regression import data as D


def _synthetic_frame(n_rows: int = 120, stations=("Alpha", "Beta")) -> pd.DataFrame:
    """Small deterministic frame with a gap-free hourly grid per station."""
    base = pd.date_range("2020-01-01", periods=n_rows, freq="h")
    rows = []
    for s_index, station in enumerate(stations):
        for i, ts in enumerate(base):
            rows.append(
                {
                    "No": i + 1,
                    "year": ts.year,
                    "month": ts.month,
                    "day": ts.day,
                    "hour": ts.hour,
                    # Distinct, easily traceable values per station and hour.
                    "PM2.5": 1000.0 * (s_index + 1) + i,
                    "PM10": 10.0 + i,
                    "SO2": 1.0,
                    "NO2": 2.0,
                    "CO": 3.0,
                    "O3": 4.0,
                    "TEMP": 5.0,
                    "PRES": 6.0,
                    "DEWP": 7.0,
                    "RAIN": 0.0,
                    "wd": "N",
                    "WSPM": 1.5,
                    "station": station,
                    "issuance_ts": ts,
                }
            )
    return pd.DataFrame(rows)


def test_target_is_exactly_one_hour_ahead_within_station():
    df, stats = D.build_target(_synthetic_frame())
    labelled = df[df[D.TARGET_COLUMN].notna()]
    assert len(labelled) > 0
    # target(t) must equal PM2.5(t + 1h) of the SAME station, checked directly.
    for station, group in df.groupby("station"):
        group = group.sort_values("issuance_ts")
        expected = group["PM2.5"].shift(-1)
        pd.testing.assert_series_equal(
            group[D.TARGET_COLUMN].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
        )
    # And the arithmetic difference is exactly one hour wherever a label exists.
    assert stats["horizon_hours"] == 1
    assert stats["alignment_check"].startswith("all labelled rows are exactly +1h")


def test_target_never_crosses_station_boundary():
    df = _synthetic_frame(stations=("Alpha", "Beta"))
    df, _ = D.build_target(df)
    alpha_last = df[(df["station"] == "Alpha")].sort_values("issuance_ts").iloc[-1]
    beta_first = df[(df["station"] == "Beta")].sort_values("issuance_ts").iloc[0]
    beta_second = df[(df["station"] == "Beta")].sort_values("issuance_ts").iloc[1]

    # The final hour of a station has no t+1h inside its own series: the label
    # must be missing rather than silently borrowed from the next station.
    assert pd.isna(alpha_last[D.TARGET_COLUMN])

    # Beta's first label is Beta's own next-hour value (2000 + i series), never
    # Alpha's final observation.
    assert beta_first[D.TARGET_COLUMN] == pytest.approx(beta_second["PM2.5"])
    assert beta_first[D.TARGET_COLUMN] != pytest.approx(alpha_last["PM2.5"])


def test_target_alignment_detects_temporal_gap():
    df = _synthetic_frame(n_rows=50)
    # Remove exactly one hour in the middle of one station: the grid is no
    # longer gap-free and the loader must refuse to shift (a naive row-wise
    # shift would then silently mis-align the target by one row).
    victim = df[(df["station"] == "Alpha")]["issuance_ts"].iloc[20]
    df = df[~((df["station"] == "Alpha") & (df["issuance_ts"] == victim))]
    with pytest.raises(ValueError, match="gap-free hourly grid"):
        D.build_target(df)


def test_target_statistics_report_missing_labels():
    df = _synthetic_frame(n_rows=30)
    df, stats = D.build_target(df)
    # Two stations -> two rows without a t+1h timestamp.
    assert stats["rows_missing_label_reasons"]["no_t_plus_1h_timestamp_in_series"] == 2
    assert stats["rows_missing_target_label"] == 2


def test_real_payload_target_alignment_when_available():
    """Run the same alignment assertions on the acquired dataset (skipped when absent)."""
    if not D.payload_available():
        pytest.skip("raw payload not acquired in this checkout")
    raw = D.load_raw()
    df, stats = D.build_target(raw)
    assert len(df) == 420_768
    assert stats["rows_missing_label_reasons"]["no_t_plus_1h_timestamp_in_series"] == 12
    labelled = df[df[D.TARGET_COLUMN].notna()]
    # Sample check: 500 random labelled rows re-computed from scratch.
    sample = labelled.sample(500, random_state=42)
    lookup = raw.set_index(["station", "issuance_ts"])["PM2.5"]
    for _, row in sample.iterrows():
        expected = lookup.loc[(row["station"], row["issuance_ts"] + pd.Timedelta(hours=1))]
        assert row[D.TARGET_COLUMN] == pytest.approx(expected)
