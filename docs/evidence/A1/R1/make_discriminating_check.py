#!/usr/bin/env python3
"""Evidence for A1-CP04-R1 / C01: the new tests are genuinely discriminating.

Reproduces the *pre-R1* partitioning behaviour (issuance-time only, no target-time
purge) next to the corrected behaviour on the real payload, and records whether
the invariants demanded by central hold for each.

Run:  .venv/bin/python docs/evidence/A1/R1/make_discriminating_check.py
Out:  docs/evidence/A1/R1/r1_discriminating_check.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from src.regression import data as D  # noqa: E402
from src.regression import features as F  # noqa: E402
from src.regression import splitting as S  # noqa: E402

OUT = Path(__file__).with_name("r1_discriminating_check.json")


def legacy_assign_split(frame: pd.DataFrame, boundaries: dict) -> pd.DataFrame:
    """PRE-R1 behaviour: membership decided on issuance_ts only, no purge."""
    out = frame.copy()
    ts = pd.to_datetime(out["issuance_ts"])
    out["split"] = np.where(
        ts < boundaries["train_end"],
        "train",
        np.where(ts < boundaries["validation_end"], "validation", "test"),
    )
    return out


def legacy_folds(frame: pd.DataFrame, n_splits: int) -> list[dict]:
    """PRE-R1 behaviour: TimeSeriesSplit hours, no target-time purge."""
    subset = frame[frame["split"] == "train"]
    hours = pd.DatetimeIndex(np.unique(pd.to_datetime(subset["issuance_ts"]))).sort_values()
    from sklearn.model_selection import TimeSeriesSplit

    out = []
    for fold_id, (tr, va) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(hours)):
        train_hours, val_hours = hours[tr], hours[va]
        keep = subset["issuance_ts"].isin(train_hours)
        out.append(
            {
                "fold": fold_id,
                "max_train_target_timestamp": str(
                    pd.to_datetime(subset.loc[keep, D.TARGET_TIMESTAMP_COLUMN]).max()
                ),
                "validation_start": str(val_hours[0]),
            }
        )
    return out


def main() -> int:
    raw, _ = D.build_target(D.load_raw())
    base = raw.copy()
    base["history_position"] = base.groupby("station", sort=False).cumcount()
    eligible = base[
        F.eligible_history_mask(base) & base[D.TARGET_COLUMN].notna()
    ].copy()
    bounds = S.chronological_boundaries(eligible["issuance_ts"])

    # ---- pre-R1 ----------------------------------------------------------
    old = legacy_assign_split(eligible, bounds)
    old_train = old[old["split"] == "train"]
    old_val = old[old["split"] == "validation"]
    old_checks = {
        "max_train_target_lt_train_end": bool(
            pd.to_datetime(old_train[D.TARGET_TIMESTAMP_COLUMN]).max()
            < bounds["train_end"]
        ),
        "max_train_target_lt_min_validation_issuance": bool(
            pd.to_datetime(old_train[D.TARGET_TIMESTAMP_COLUMN]).max()
            < pd.to_datetime(old_val["issuance_ts"]).min()
        ),
        "max_validation_target_lt_validation_end": bool(
            pd.to_datetime(old_val[D.TARGET_TIMESTAMP_COLUMN]).max()
            < bounds["validation_end"]
        ),
    }
    old_fold_checks = legacy_folds(old, n_splits=3)
    old_fold_ok = all(
        pd.Timestamp(f["max_train_target_timestamp"]) < pd.Timestamp(f["validation_start"])
        for f in old_fold_checks
    )

    # ---- post-R1 ---------------------------------------------------------
    new, report = S.assign_split(eligible, bounds, return_report=True)
    new_train = new[new["split"] == "train"]
    new_val = new[new["split"] == "validation"]
    new_checks = {
        "max_train_target_lt_train_end": bool(
            pd.to_datetime(new_train[D.TARGET_TIMESTAMP_COLUMN]).max()
            < bounds["train_end"]
        ),
        "max_train_target_lt_min_validation_issuance": bool(
            pd.to_datetime(new_train[D.TARGET_TIMESTAMP_COLUMN]).max()
            < pd.to_datetime(new_val["issuance_ts"]).min()
        ),
        "max_validation_target_lt_validation_end": bool(
            pd.to_datetime(new_val[D.TARGET_TIMESTAMP_COLUMN]).max()
            < bounds["validation_end"]
        ),
    }
    train_only = new[new["split"] == "train"].reset_index(drop=True)
    new_folds = S.time_aware_folds(train_only, n_splits=3)
    new_fold_ok = all(
        f["max_train_target_timestamp"] < f["validation_start"] for f in new_folds
    )

    payload = {
        "generated_by": "docs/evidence/A1/R1/make_discriminating_check.py",
        "purpose": (
            "Prove that the C01 tests fail on the pre-R1 (unpurged) implementation "
            "and pass on the corrected one, using the real payload."
        ),
        "boundaries": {
            "train_end": str(bounds["train_end"]),
            "validation_end": str(bounds["validation_end"]),
        },
        "pre_r1_unpurged": {
            "rows_in_train": int(len(old_train)),
            "rows_in_validation": int(len(old_val)),
            "max_train_target_timestamp": str(
                pd.to_datetime(old_train[D.TARGET_TIMESTAMP_COLUMN]).max()
            ),
            "max_validation_target_timestamp": str(
                pd.to_datetime(old_val[D.TARGET_TIMESTAMP_COLUMN]).max()
            ),
            "invariants": old_checks,
            "invariants_hold": all(old_checks.values()),
            "cv_folds": old_fold_checks,
            "cv_target_time_isolation_holds": old_fold_ok,
            "violations": [k for k, v in old_checks.items() if not v],
        },
        "post_r1_purged": {
            "rows_in_train": int(len(new_train)),
            "rows_in_validation": int(len(new_val)),
            "max_train_target_timestamp": str(
                pd.to_datetime(new_train[D.TARGET_TIMESTAMP_COLUMN]).max()
            ),
            "max_validation_target_timestamp": str(
                pd.to_datetime(new_val[D.TARGET_TIMESTAMP_COLUMN]).max()
            ),
            "invariants": new_checks,
            "invariants_hold": all(new_checks.values()),
            "cv_folds": [
                {
                    "fold": f["fold"],
                    "max_train_target_timestamp": str(f["max_train_target_timestamp"]),
                    "validation_start": str(f["validation_start"]),
                    "n_target_time_purged_rows": f["n_target_time_purged_rows"],
                    "purged_issuance_hours": f["purged_issuance_hours"],
                }
                for f in new_folds
            ],
            "cv_target_time_isolation_holds": new_fold_ok,
        },
        "purge_report": report,
        "verdict": (
            "DISCRIMINATING: the pre-R1 implementation violates at least one "
            "required invariant, the corrected implementation satisfies all of them."
            if (not all(old_checks.values()) or not old_fold_ok)
            and all(new_checks.values()) and new_fold_ok
            else "NOT DISCRIMINATING — investigate"
        ),
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(OUT), "verdict": payload["verdict"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
