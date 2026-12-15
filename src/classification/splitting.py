"""Leakage-safe partitioning for Covertype (A2).

Design notes
------------
* The approved split is approximately 70/15/15 (train/validation/test) with
  stratification on the 7-class target.
* Identical feature vectors must never cross evaluation partitions. Rows are
  grouped by a hash of their 54-feature vector and whole groups are assigned
  to a single partition (``assign_groups``). For the verified Covertype
  payload there are zero duplicate feature rows, so every group is a singleton
  and the assignment is effectively a stratified random split — but the group
  machinery is kept so the guarantee holds for any input (and is exercised by
  the test suite).
* All randomness is controlled by ``random_state=42``.
* Limitation (recorded in split_summary.json): the split is a *random*
  stratified split over 30x30 m cells. Coordinates / geographic groups are
  not available in this dataset, so no geographic generalization claim is
  made.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

RANDOM_STATE = 42
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15


def feature_group_ids(frame: pd.DataFrame, feature_columns: Sequence[str]) -> np.ndarray:
    """Stable group id per row: identical feature vectors share one id."""
    hashed = pd.util.hash_pandas_object(
        frame.loc[:, list(feature_columns)], index=False
    ).to_numpy()
    # Map hashes to dense integer ids (hash collisions would only merge
    # groups, which is the conservative direction for leakage prevention).
    _, ids = np.unique(hashed, return_inverse=True)
    return ids


def assign_groups(
    group_ids: np.ndarray,
    labels: np.ndarray,
    fractions: Sequence[float],
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """Assign every *group* to exactly one partition.

    Greedy deficit-based stratified assignment:

    1. Groups are processed largest-first (randomized tie-break) so big
       groups claim their slots before small ones.
    2. Each group is placed in the partition with the largest weighted
       remaining deficit for the classes the group contains, which keeps
       per-class proportions close to the requested fractions.

    Returns an integer array of partition ids (0..len(fractions)-1) aligned
    with ``group_ids``.
    """
    fractions = np.asarray(fractions, dtype=float)
    if np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1.0, atol=1e-6):
        raise ValueError(f"fractions must be positive and sum to 1, got {fractions!r}")
    n_partitions = len(fractions)

    rng = np.random.default_rng(random_state)
    classes = np.unique(labels)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    # Group sizes and per-group class counts.
    unique_groups, inverse = np.unique(group_ids, return_inverse=True)
    n_groups = len(unique_groups)
    sizes = np.bincount(inverse)
    group_class_counts = np.zeros((n_groups, len(classes)), dtype=np.int64)
    for row, label in enumerate(labels):
        group_class_counts[inverse[row], class_to_idx[label]] += 1

    # Target per-class counts per partition.
    total_per_class = group_class_counts.sum(axis=0)
    targets = fractions[:, None] * total_per_class[None, :]

    # Processing order: large groups first, random tie-break.
    jitter = rng.random(n_groups)
    order = np.lexsort((jitter, -sizes))

    assigned = np.full(n_groups, -1, dtype=np.int64)
    assigned_counts = np.zeros((n_partitions, len(classes)), dtype=np.int64)

    for g in order:
        counts = group_class_counts[g]
        best_partition, best_score = 0, -np.inf
        for p in range(n_partitions):
            remaining = targets[p] - assigned_counts[p]
            # Weighted deficit: prefer partitions that still need these classes.
            score = float(
                np.sum(
                    counts
                    * np.where(targets[p] > 0, remaining / np.maximum(targets[p], 1), 0.0)
                )
            )
            # Slight preference for partitions with more free capacity overall.
            score += 0.01 * float(remaining.sum())
            if score > best_score:
                best_score, best_partition = score, p
        assigned[g] = best_partition
        assigned_counts[best_partition] += counts

    return assigned[inverse]


def make_partitions(
    frame: pd.DataFrame,
    feature_columns: Sequence[str],
    target_column: str,
    fractions: Sequence[float] = (TRAIN_FRACTION, VALIDATION_FRACTION, TEST_FRACTION),
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Build leakage-safe train/validation/test index arrays.

    Returns a dict with ``train_idx``, ``validation_idx``, ``test_idx``
    (numpy arrays of positional indices), ``group_ids``, and a
    ``verification`` block proving partition isolation.
    """
    labels = frame[target_column].to_numpy()
    group_ids = feature_group_ids(frame, feature_columns)
    assignment = assign_groups(group_ids, labels, fractions, random_state=random_state)

    train_idx = np.flatnonzero(assignment == 0)
    validation_idx = np.flatnonzero(assignment == 1)
    test_idx = np.flatnonzero(assignment == 2)

    verification = verify_partition_isolation(group_ids, {
        "train": train_idx,
        "validation": validation_idx,
        "test": test_idx,
    })

    return {
        "train_idx": train_idx,
        "validation_idx": validation_idx,
        "test_idx": test_idx,
        "group_ids": group_ids,
        "fractions": list(fractions),
        "random_state": random_state,
        "verification": verification,
    }


def verify_partition_isolation(
    group_ids: np.ndarray, splits: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Assert no feature-identical group appears in more than one partition."""
    seen: dict[int, str] = {}
    overlaps: list[dict[str, Any]] = []
    for name, idx in splits.items():
        for group in np.unique(group_ids[idx]):
            group = int(group)
            if group in seen and seen[group] != name:
                overlaps.append({"group": group, "partitions": [seen[group], name]})
            seen.setdefault(group, name)
    if overlaps:
        raise AssertionError(
            f"Leakage detected: {len(overlaps)} feature group(s) cross partitions, "
            f"e.g. {overlaps[:3]}"
        )
    return {
        "groups_total": int(len(np.unique(group_ids))),
        "groups_per_split": {
            name: int(len(np.unique(group_ids[idx]))) for name, idx in splits.items()
        },
        "cross_partition_groups": 0,
        "isolated": True,
    }


def class_distribution(labels: np.ndarray) -> dict[str, int]:
    values, counts = np.unique(labels, return_counts=True)
    return {str(int(v)): int(c) for v, c in zip(values, counts)}


def split_summary(
    frame: pd.DataFrame,
    target_column: str,
    partitions: dict[str, Any],
) -> dict[str, Any]:
    """Contract-compliant split summary (docs/INTERFACE_CONTRACT.md 3.3)."""
    sizes = {
        "train": len(partitions["train_idx"]),
        "validation": len(partitions["validation_idx"]),
        "test": len(partitions["test_idx"]),
    }
    total = len(frame)
    distributions = {
        name: class_distribution(frame[target_column].to_numpy()[idx])
        for name, idx in (
            ("train", partitions["train_idx"]),
            ("validation", partitions["validation_idx"]),
            ("test", partitions["test_idx"]),
        )
    }
    return {
        "project": "classification",
        "strategy": (
            "stratified_group_70_15_15 (group-aware: identical feature vectors "
            "co-located in a single partition; groups are singletons for this "
            "dataset because it contains no duplicate feature rows)"
        ),
        "random_state": partitions["random_state"],
        "train_count": sizes["train"],
        "validation_count": sizes["validation"],
        "test_count": sizes["test"],
        "total_count": total,
        "train_fraction": sizes["train"] / total,
        "validation_fraction": sizes["validation"] / total,
        "test_fraction": sizes["test"] / total,
        "target_distribution": distributions,
        "partition_isolation": partitions["verification"],
        "limitations": [
            "Random stratified split over 30x30 m cells; the dataset provides no "
            "coordinates or geographic group identifiers, so spatial/block "
            "generalization cannot be evaluated and is not claimed.",
            "Identical feature vectors are kept in one partition (group-aware "
            "assignment); with zero duplicates in this dataset the groups are "
            "singletons.",
            "Class weighting (where used) is applied inside the estimator during "
            "training only; validation/test partitions are never resampled or "
            "re-weighted.",
        ],
    }
