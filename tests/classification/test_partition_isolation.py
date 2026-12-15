"""Leakage-prevention tests: duplicate partition isolation + train-only splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.classification.features import FEATURE_COLUMNS, TARGET_COLUMN
from src.classification.splitting import (
    assign_groups,
    feature_group_ids,
    make_partitions,
    verify_partition_isolation,
)


def _synthetic_frame(n_unique: int = 600, n_copies: int = 4, seed: int = 0) -> pd.DataFrame:
    """Synthetic frame containing exact duplicate feature rows.

    Each unique feature vector is repeated ``n_copies`` times with the same
    label (plus a few conflicting-label duplicates to be group-joined too).
    """
    rng = np.random.default_rng(seed)
    unique = pd.DataFrame(
        rng.integers(0, 100, size=(n_unique, len(FEATURE_COLUMNS))),
        columns=FEATURE_COLUMNS,
    )
    labels = rng.integers(1, 4, size=n_unique)
    frames = []
    for copy_id in range(n_copies):
        block = unique.copy()
        block[TARGET_COLUMN] = labels
        frames.append(block)
    # add explicit conflicting-label duplicates: same features, different label
    conflict = unique.iloc[:20].copy()
    conflict[TARGET_COLUMN] = (labels[:20] % 3) + 1
    frames.append(conflict)
    frame = pd.concat(frames, ignore_index=True)
    return frame.sample(frac=1.0, random_state=42).reset_index(drop=True)


def test_identical_feature_vectors_never_cross_partitions():
    frame = _synthetic_frame()
    parts = make_partitions(frame, FEATURE_COLUMNS, TARGET_COLUMN)

    group_ids = parts["group_ids"]
    splits = {
        "train": parts["train_idx"],
        "validation": parts["validation_idx"],
        "test": parts["test_idx"],
    }

    # direct check: every duplicated vector lives in exactly one partition
    seen_group_split: dict[int, str] = {}
    for split_name, idx in splits.items():
        for group in np.unique(group_ids[idx]):
            group = int(group)
            assert group not in seen_group_split or seen_group_split[group] == split_name
            seen_group_split[group] = split_name

    # the helper's own verification agrees
    verification = verify_partition_isolation(group_ids, splits)
    assert verification["isolated"] is True
    assert verification["cross_partition_groups"] == 0
    # sanity: duplicates actually exist in this fixture
    assert len(np.unique(group_ids)) < len(frame)


def test_conflicting_label_duplicates_stay_together():
    """Two rows with identical features but different labels share a group."""
    frame = _synthetic_frame()
    groups = feature_group_ids(frame, FEATURE_COLUMNS)
    # find a group with >1 row and >1 label
    tmp = pd.DataFrame({"g": groups, "y": frame[TARGET_COLUMN].to_numpy()})
    per_group = tmp.groupby("g")["y"].nunique()
    conflicting_groups = per_group[per_group > 1].index
    assert len(conflicting_groups) > 0, "fixture must contain conflicting-label duplicates"

    parts = make_partitions(frame, FEATURE_COLUMNS, TARGET_COLUMN)
    assignment = {}
    for split_name, key in (("train", "train_idx"), ("validation", "validation_idx"),
                            ("test", "test_idx")):
        for g in np.unique(groups[parts[key]]):
            assignment[int(g)] = split_name
    for g in conflicting_groups:
        rows = np.flatnonzero(groups == g)
        splits_seen = {
            assignment[int(groups[i])] for i in rows
        }
        assert len(splits_seen) == 1, "conflicting-label duplicates must be co-located"


def test_partition_sizes_approximately_70_15_15():
    frame = _synthetic_frame(n_unique=2000, n_copies=1)
    parts = make_partitions(frame, FEATURE_COLUMNS, TARGET_COLUMN)
    total = len(frame)
    assert len(parts["train_idx"]) / total == pytest.approx(0.70, abs=0.03)
    assert len(parts["validation_idx"]) / total == pytest.approx(0.15, abs=0.03)
    assert len(parts["test_idx"]) / total == pytest.approx(0.15, abs=0.03)


def test_stratification_keeps_class_proportions():
    frame = _synthetic_frame(n_unique=3000, n_copies=1)
    parts = make_partitions(frame, FEATURE_COLUMNS, TARGET_COLUMN)
    overall = frame[TARGET_COLUMN].value_counts(normalize=True).sort_index()
    for key in ("train_idx", "validation_idx", "test_idx"):
        split_labels = frame[TARGET_COLUMN].iloc[parts[key]].value_counts(normalize=True)
        for cls, frac in overall.items():
            assert float(split_labels.get(cls, 0.0)) == pytest.approx(frac, abs=0.02)


def test_verify_partition_isolation_detects_leakage():
    groups = np.array([0, 0, 1, 1, 2, 2])
    with pytest.raises(AssertionError, match="Leakage detected"):
        verify_partition_isolation(
            groups,
            {"train": np.array([0, 2]), "validation": np.array([1]), "test": np.array([3, 4, 5])},
        )


def test_assign_groups_rejects_bad_fractions():
    with pytest.raises(ValueError, match="fractions"):
        assign_groups(np.array([0, 1]), np.array([1, 2]), [0.5, 0.9])


def test_group_assignment_is_deterministic():
    frame = _synthetic_frame(n_unique=500, n_copies=2)
    first = make_partitions(frame, FEATURE_COLUMNS, TARGET_COLUMN)
    second = make_partitions(frame, FEATURE_COLUMNS, TARGET_COLUMN)
    assert np.array_equal(first["train_idx"], second["train_idx"])
    assert np.array_equal(first["validation_idx"], second["validation_idx"])
    assert np.array_equal(first["test_idx"], second["test_idx"])
