"""Chronological partitioning and time-aware cross-validation for A1.

Global chronological boundaries are shared by **all** stations, so no station can
see the future while another station trains.  Cross-validation inside the
training partition is timestamp-aware: every training fold ends strictly before
its validation window begins.

Strict target-time isolation (C01)
----------------------------------
Partition membership is decided on issuance time, but the *label* of a row is
observed at ``target_timestamp = issuance_ts + 1h``.  A training row whose label
is observed at or after the validation boundary would leak validation-period
information into training, so it is purged (and likewise for the validation /
test boundary and inside every CV training fold).  Purging uses real timestamp
comparisons — never an assumed row gap — and every purged row is counted.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

RANDOM_STATE = 42
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15  # remainder 15% is the held-out test partition
SPLIT_COLUMN = "split"
SPLIT_LABELS = ("train", "validation", "test")

# One-hour-ahead target: the label of a row issued at t is observed at t + 1h.
TARGET_TIMESTAMP_COLUMN = "target_timestamp"
TARGET_TIME_OFFSET = pd.Timedelta(hours=1)


def chronological_boundaries(
    timestamps: Sequence | pd.Series,
    train_fraction: float = TRAIN_FRACTION,
    validation_fraction: float = VALIDATION_FRACTION,
) -> dict[str, Any]:
    """Return the global chronological split boundaries for the unique hours.

    ``train`` = hours < ``train_end``; ``validation`` = ``train_end`` <= hours <
    ``validation_end``; ``test`` = hours >= ``validation_end``.
    """
    unique = pd.DatetimeIndex(pd.unique(pd.to_datetime(pd.Series(timestamps))))
    unique = unique.sort_values()
    n = len(unique)
    if n < 20:
        raise ValueError(f"Not enough unique timestamps to split chronologically: {n}")

    train_idx = int(round(n * train_fraction))
    val_idx = int(round(n * (train_fraction + validation_fraction)))
    train_idx = min(max(train_idx, 1), n - 2)
    val_idx = min(max(val_idx, train_idx + 1), n - 1)

    train_end = unique[train_idx]
    validation_end = unique[val_idx]
    if not (unique[0] < train_end < validation_end < unique[-1]):
        raise AssertionError("Chronological boundaries are not strictly increasing.")

    return {
        "train_end": pd.Timestamp(train_end),
        "validation_end": pd.Timestamp(validation_end),
        "first_hour": pd.Timestamp(unique[0]),
        "last_hour": pd.Timestamp(unique[-1]),
        "unique_hours": int(n),
        "train_hours": int(train_idx),
        "validation_hours": int(val_idx - train_idx),
        "test_hours": int(n - val_idx),
        "train_fraction": train_fraction,
        "validation_fraction": validation_fraction,
        "test_fraction": 1.0 - train_fraction - validation_fraction,
    }


def verify_target_timestamps(
    frame: pd.DataFrame,
    time_column: str = "issuance_ts",
    target_column: str = TARGET_TIMESTAMP_COLUMN,
) -> None:
    """Assert ``target_timestamp`` exists and equals ``issuance_ts + 1 hour``.

    Partition and fold boundaries are enforced on *target time*, so the column
    must be explicitly maintained and arithmetically correct — it is never
    inferred from a row position.
    """
    for column in (time_column, target_column):
        if column not in frame.columns:
            raise ValueError(
                f"Column {column!r} is required for target-time partition "
                "isolation; maintain it explicitly (data.build_target())."
            )
    issuance = pd.to_datetime(frame[time_column])
    target = pd.to_datetime(frame[target_column])
    missing = int(target.isna().sum())
    if missing:
        raise ValueError(
            f"{missing} row(s) have no target_timestamp. Partition boundaries "
            "are enforced on target time, so every row handed to assign_split "
            "must carry an observed label (rows without a t+1h label are "
            "excluded earlier, never imputed)."
        )
    delta = target - issuance
    misaligned = delta != TARGET_TIME_OFFSET
    if bool(misaligned.any()):
        sample = frame.loc[misaligned, [time_column, target_column]].head(3)
        raise AssertionError(
            "target_timestamp must equal issuance_ts + 1h on every row; "
            f"{int(misaligned.sum())} row(s) violate the rule, e.g. "
            f"{sample.to_dict(orient='records')}"
        )


def assign_split(
    frame: pd.DataFrame,
    boundaries: dict[str, Any],
    time_column: str = "issuance_ts",
    target_column: str = TARGET_TIMESTAMP_COLUMN,
    return_report: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, Any]]:
    """Attach the ``split`` label **and purge crossing targets**.

    Rows are labelled by issuance time against the global chronological
    boundaries, then any row whose *target* timestamp reaches or crosses the
    boundary of the partition it was assigned to is removed:

    * training rows with ``target_timestamp >= train_end`` are purged;
    * validation rows with ``target_timestamp >= validation_end`` are purged;
    * test rows have no later boundary inside this dataset.

    The result guarantees, for both outer boundaries::

        max(earlier_partition.target_timestamp) < min(later_partition.issuance_ts)
        max(earlier_partition.target_timestamp) < declared partition cutoff

    Every purged row is counted and reported (``return_report=True``) so the
    split summary can account for every excluded record.
    """
    verify_target_timestamps(frame, time_column, target_column)
    out = frame.copy()
    ts = pd.to_datetime(out[time_column])
    target = pd.to_datetime(out[target_column])
    split = np.where(
        ts < boundaries["train_end"],
        "train",
        np.where(ts < boundaries["validation_end"], "validation", "test"),
    )
    out[SPLIT_COLUMN] = pd.Series(split, index=out.index, dtype="object")
    observed = set(out[SPLIT_COLUMN].unique())
    if not observed.issubset(set(SPLIT_LABELS)):
        raise AssertionError(f"Unexpected split labels: {sorted(observed)}")

    train_cut = pd.Timestamp(boundaries["train_end"])
    validation_cut = pd.Timestamp(boundaries["validation_end"])
    in_train = out[SPLIT_COLUMN] == "train"
    in_validation = out[SPLIT_COLUMN] == "validation"
    in_test = out[SPLIT_COLUMN] == "test"

    purge_train = in_train & (target >= train_cut)
    purge_validation = in_validation & (target >= validation_cut)
    purged = purge_train | purge_validation

    report: dict[str, Any] = {
        "rule": (
            "a row may belong to a partition only when its target timestamp "
            "(issuance_ts + 1h) lies strictly before that partition's declared "
            "cutoff; crossing rows are purged, never reassigned"
        ),
        "time_column": time_column,
        "target_column": target_column,
        "cutoff_semantics": "target_timestamp < cutoff (strict)",
        "train_boundary": _boundary_report(
            out, in_train, purge_train, train_cut, time_column, target_column,
            later_min_ts=(out.loc[in_validation, time_column].min()
                          if bool(in_validation.any()) else None),
            label="train -> validation",
        ),
        "validation_boundary": _boundary_report(
            out, in_validation, purge_validation, validation_cut,
            time_column, target_column,
            later_min_ts=(out.loc[in_test, time_column].min()
                          if bool(in_test.any()) else None),
            label="validation -> test",
        ),
    }
    report["total_purged_rows"] = int(purged.sum())
    report["purged_rows_by_partition"] = {
        "train": int(purge_train.sum()),
        "validation": int(purge_validation.sum()),
        "test": 0,
    }

    out = out.loc[~purged].copy()

    # --- post-conditions: the strict target-time isolation actually holds ----
    kept_train = out[out[SPLIT_COLUMN] == "train"]
    kept_validation = out[out[SPLIT_COLUMN] == "validation"]
    kept_test = out[out[SPLIT_COLUMN] == "test"]
    checks: dict[str, bool] = {}
    if len(kept_train) and len(kept_validation):
        checks["max_train_target_lt_train_end"] = bool(
            pd.to_datetime(kept_train[target_column]).max() < train_cut
        )
        checks["max_train_target_lt_min_validation_issuance"] = bool(
            pd.to_datetime(kept_train[target_column]).max()
            < pd.to_datetime(kept_validation[time_column]).min()
        )
    if len(kept_validation) and len(kept_test):
        checks["max_validation_target_lt_validation_end"] = bool(
            pd.to_datetime(kept_validation[target_column]).max() < validation_cut
        )
        checks["max_validation_target_lt_min_test_issuance"] = bool(
            pd.to_datetime(kept_validation[target_column]).max()
            < pd.to_datetime(kept_test[time_column]).min()
        )
    if len(kept_train) and len(kept_test):
        checks["max_train_target_lt_min_test_issuance"] = bool(
            pd.to_datetime(kept_train[target_column]).max()
            < pd.to_datetime(kept_test[time_column]).min()
        )
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise AssertionError(
            f"Strict target-time partition isolation violated: {failed}"
        )
    report["post_condition_checks"] = checks
    report["post_condition_checks_passed"] = not failed

    if return_report:
        return out, report
    return out


def _boundary_report(
    frame: pd.DataFrame,
    in_partition: pd.Series,
    purge_mask: pd.Series,
    cutoff: pd.Timestamp,
    time_column: str,
    target_column: str,
    later_min_ts: Any,
    label: str,
) -> dict[str, Any]:
    """Exact counts and timestamps for one purged outer boundary."""
    before = frame.loc[in_partition]
    removed = frame.loc[purge_mask]
    kept = frame.loc[in_partition & ~purge_mask]
    return {
        "label": label,
        "cutoff": str(cutoff),
        "cutoff_field": "declared partition cutoff",
        "rows_in_partition_before_purge": int(len(before)),
        "rows_purged": int(len(removed)),
        "purged_issuance_hours": sorted(
            {str(v) for v in pd.to_datetime(removed[time_column]).unique()}
        ),
        "purged_target_timestamps": sorted(
            {str(v) for v in pd.to_datetime(removed[target_column]).unique()}
        ),
        "max_target_timestamp_before_purge": (
            str(pd.to_datetime(before[target_column]).max()) if len(before) else None
        ),
        "max_target_timestamp_kept": (
            str(pd.to_datetime(kept[target_column]).max()) if len(kept) else None
        ),
        "last_issuance_kept": (
            str(pd.to_datetime(kept[time_column]).max()) if len(kept) else None
        ),
        "first_issuance_in_partition": (
            str(pd.to_datetime(before[time_column]).min()) if len(before) else None
        ),
        "min_later_partition_issuance_ts": (
            str(later_min_ts) if later_min_ts is not None else None
        ),
        "invariant": "max(target_timestamp kept) < cutoff and < min(later partition issuance_ts)",
    }


def time_aware_folds(
    frame: pd.DataFrame,
    n_splits: int = 5,
    time_column: str = "issuance_ts",
    split_label: str = "train",
    target_column: str = TARGET_TIMESTAMP_COLUMN,
) -> list[dict[str, Any]]:
    """Build timestamp-aware CV folds restricted to one partition.

    Each fold is returned with row indices for ``fit`` and ``score`` plus the
    exact timestamp boundaries, so fold safety can be asserted and persisted:

        fold.train_end < fold.validation_start                     (strictly)
        max(fold.train.target_timestamp) < fold.validation_start   (strictly)

    The second rule is the C01 target-time purge: a training row whose label is
    observed at or after the fold's validation window would leak the validation
    period into fitting, so it is dropped from ``train_index`` only — its
    observations remain in ``frame`` and therefore keep providing valid history
    for the features of neighbouring rows.
    """
    verify_target_timestamps(frame, time_column, target_column)

    subset_mask = frame[SPLIT_COLUMN] == split_label
    if not bool(subset_mask.any()):
        raise ValueError(f"No rows found for partition {split_label!r}.")

    # IMPORTANT: sklearn treats CV index arrays as *positions*, not labels.
    # Build positional indices explicitly so folds stay correct even when the
    # frame carries a filtered (non-contiguous) pandas index.
    work = pd.DataFrame(
        {
            "position": np.arange(len(frame), dtype=int),
            "time": pd.to_datetime(frame[time_column]),
            "target": pd.to_datetime(frame[target_column]),
            "station": frame["station"] if "station" in frame.columns else "",
            "in_partition": subset_mask.to_numpy(),
        }
    )
    work = work[work["in_partition"]]
    ordered = work.sort_values(["time", "station"], kind="mergesort")
    row_index = ordered["position"].to_numpy()
    ts = ordered["time"].to_numpy()
    tgt = ordered["target"].to_numpy()

    unique_hours = pd.DatetimeIndex(np.unique(ts)).sort_values()
    if len(unique_hours) < n_splits + 2:
        raise ValueError(
            f"Not enough unique hours ({len(unique_hours)}) for {n_splits} splits."
        )

    splitter = TimeSeriesSplit(n_splits=n_splits)
    folds: list[dict[str, Any]] = []
    for fold_id, (tr_hour_idx, va_hour_idx) in enumerate(
        splitter.split(np.arange(len(unique_hours)))
    ):
        train_hours = unique_hours[tr_hour_idx]
        val_hours = unique_hours[va_hour_idx]
        val_start = val_hours[0]
        val_end = val_hours[-1]
        if not train_hours[-1] < val_start:
            raise AssertionError(
                f"Fold {fold_id} is not time-safe: train_end={train_hours[-1]} "
                f"not < validation_start={val_start}"
            )

        in_train_hour = np.isin(ts, train_hours.to_numpy())
        in_val_hour = np.isin(ts, val_hours.to_numpy())

        # --- C01: purge fold-training rows whose LABEL reaches the fold's
        # validation window (real timestamp comparison, no row-gap assumption).
        crossing = in_train_hour & (tgt >= val_start.to_datetime64())
        keep_train = in_train_hour & ~crossing
        train_rows = row_index[keep_train]
        val_rows = row_index[in_val_hour]

        if train_rows.size == 0:
            raise AssertionError(
                f"Fold {fold_id}: target-time purge removed every training row."
            )
        kept_targets = tgt[keep_train]
        kept_train_ts = ts[keep_train]
        max_target = pd.Timestamp(kept_targets.max())
        max_train_ts = pd.Timestamp(kept_train_ts.max())
        if not max_target < val_start:
            raise AssertionError(
                f"Fold {fold_id} target-time isolation violated: "
                f"max(train.target_timestamp)={max_target} not < "
                f"validation_start={val_start}"
            )
        if not max_train_ts < val_start:
            raise AssertionError(
                f"Fold {fold_id} is not time-safe after purge: "
                f"max(train.issuance_ts)={max_train_ts} not < {val_start}"
            )

        folds.append(
            {
                "fold": fold_id,
                "train_index": np.sort(train_rows),
                "validation_index": np.sort(val_rows),
                "train_start": pd.Timestamp(train_hours[0]),
                "train_end": max_train_ts,
                "train_hour_boundary": pd.Timestamp(train_hours[-1]),
                "validation_start": pd.Timestamp(val_start),
                "validation_end": pd.Timestamp(val_end),
                "max_train_target_timestamp": max_target,
                "n_train_rows": int(train_rows.size),
                "n_validation_rows": int(val_rows.size),
                "n_target_time_purged_rows": int(crossing.sum()),
                "purged_issuance_hours": sorted(
                    {str(v) for v in pd.DatetimeIndex(ts[crossing]).unique()}
                ),
                "target_time_isolation": (
                    "max(train.target_timestamp) < validation_start "
                    "(asserted on every fold)"
                ),
            }
        )
    return folds


def target_time_report(
    frame: pd.DataFrame,
    boundaries: dict[str, Any],
    time_column: str = "issuance_ts",
    target_column: str = TARGET_TIMESTAMP_COLUMN,
) -> dict[str, Any]:
    """Prove strict target-time isolation directly from the assigned frame.

    For every outer boundary the report computes, from the real data:

        max(earlier_partition.target_timestamp) < declared cutoff
        max(earlier_partition.target_timestamp) < min(later_partition.issuance_ts)
    """
    verify_target_timestamps(frame, time_column, target_column)
    parts: dict[str, Any] = {}
    for label in SPLIT_LABELS:
        sub = frame[frame[SPLIT_COLUMN] == label]
        if not len(sub):
            parts[label] = {"rows": 0}
            continue
        parts[label] = {
            "rows": int(len(sub)),
            "first_issuance_ts": str(pd.to_datetime(sub[time_column]).min()),
            "last_issuance_ts": str(pd.to_datetime(sub[time_column]).max()),
            "max_target_timestamp": str(pd.to_datetime(sub[target_column]).max()),
            "min_target_timestamp": str(pd.to_datetime(sub[target_column]).min()),
        }

    checks: dict[str, bool] = {}
    train_end = pd.Timestamp(boundaries["train_end"])
    validation_end = pd.Timestamp(boundaries["validation_end"])
    train = frame[frame[SPLIT_COLUMN] == "train"]
    val = frame[frame[SPLIT_COLUMN] == "validation"]
    test = frame[frame[SPLIT_COLUMN] == "test"]
    if len(train):
        train_max_target = pd.to_datetime(train[target_column]).max()
        checks["max_train_target_lt_train_end"] = bool(train_max_target < train_end)
        checks["max_train_target_lt_min_validation_issuance"] = bool(
            train_max_target < pd.to_datetime(val[time_column]).min()
        ) if len(val) else True
        checks["max_train_target_lt_min_test_issuance"] = bool(
            train_max_target < pd.to_datetime(test[time_column]).min()
        ) if len(test) else True
    if len(val):
        val_max_target = pd.to_datetime(val[target_column]).max()
        checks["max_validation_target_lt_validation_end"] = bool(
            val_max_target < validation_end
        )
        checks["max_validation_target_lt_min_test_issuance"] = bool(
            val_max_target < pd.to_datetime(test[time_column]).min()
        ) if len(test) else True
    if bool((frame[target_column] - frame[time_column] == TARGET_TIME_OFFSET).all()):
        checks["target_timestamp_equals_issuance_plus_1h"] = True
    else:
        checks["target_timestamp_equals_issuance_plus_1h"] = False
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise AssertionError(
            f"Strict target-time isolation violated in the assigned frame: {failed}"
        )
    return {
        "rule": (
            "target_timestamp = issuance_ts + 1h is maintained explicitly and "
            "every partition boundary is enforced on target time"
        ),
        "invariants": checks,
        "all_invariants_hold": not failed,
        "declared_cutoffs": {
            "train_end": str(train_end),
            "validation_end": str(validation_end),
        },
        "partitions": parts,
    }


def split_summary(
    frame: pd.DataFrame,
    boundaries: dict[str, Any],
    target_column: str,
    extra: dict[str, Any] | None = None,
    purge_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Machine-readable split summary (results/regression/split_summary.json)."""
    counts = frame[SPLIT_COLUMN].value_counts().to_dict()
    summary: dict[str, Any] = {
        "project": "regression",
        "strategy": (
            "global chronological train/validation/test on the shared hourly timeline "
            "(all stations share the same boundaries); "
            "timestamp-aware TimeSeriesSplit cross-validation inside the training partition"
        ),
        "random_state": RANDOM_STATE,
        "train_count": int(counts.get("train", 0)),
        "validation_count": int(counts.get("validation", 0)),
        "test_count": int(counts.get("test", 0)),
        "total_count": int(len(frame)),
        "boundaries": {
            "first_hour": str(boundaries["first_hour"]),
            "last_hour": str(boundaries["last_hour"]),
            "train_end": str(boundaries["train_end"]),
            "validation_end": str(boundaries["validation_end"]),
            "train_end_exclusive": True,
            "validation_end_exclusive": True,
        },
        "hours_per_partition": {
            "train": boundaries["train_hours"],
            "validation": boundaries["validation_hours"],
            "test": boundaries["test_hours"],
            "unique_total": boundaries["unique_hours"],
        },
        "target_distribution": {
            label: {
                "count": int(len(group)),
                "mean": float(group[target_column].mean()),
                "std": float(group[target_column].std()),
                "min": float(group[target_column].min()),
                "p50": float(group[target_column].median()),
                "max": float(group[target_column].max()),
            }
            for label, group in frame.groupby(SPLIT_COLUMN, sort=True)
        },
        "rows_per_station": {
            label: {str(k): int(v) for k, v in group["station"].value_counts().sort_index().items()}
            for label, group in frame.groupby(SPLIT_COLUMN, sort=True)
        },
        # NB: target_column here is the LABEL (a measurement); the isolation
        # report is computed on the explicit target *timestamp* column.
        "target_time_isolation": target_time_report(frame, boundaries),
    }
    if purge_report is not None:
        summary["target_time_purging"] = purge_report
    if extra:
        summary.update(extra)
    return summary
