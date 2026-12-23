"""Group-aware accuracy uncertainty shared by policy selection and CP06.

Extracted unchanged from ``scripts/neural_knowledge/select_policy.py`` in
CP06 so validation policy selection and the final held-out evaluator use
exactly one estimator. ``select_policy`` re-exports these names for its
existing callers/tests.
"""

from __future__ import annotations

import math

import numpy as np

Z_95 = 1.959963984540054


def wilson_interval(share: float, n: int) -> tuple[float, float]:
    """95% Wilson score interval for a share seen over ``n`` independent units.

    CP05A/CP05B note (conflicts H, A6): pairing an image-level share with the
    leaf-group count is only a screening bound, not a calibrated interval. It
    is used as the boundary fallback in ``summarize`` (where a cluster-robust
    standard error degenerates) and reported transparently alongside the
    group-aware bound; it is never presented as a formal confidence interval.
    """
    centre = share + Z_95**2 / (2 * n)
    spread = Z_95 * math.sqrt(share * (1 - share) / n + Z_95**2 / (4 * n**2))
    scale = 1 + Z_95**2 / n
    # The interval always contains the share; min and max only undo rounding at 0 and 1.
    return (
        max(0.0, min(share, (centre - spread) / scale)),
        min(1.0, max(share, (centre + spread) / scale)),
    )


def _group_aware_interval(
    chosen: np.ndarray, correct: np.ndarray, groups: np.ndarray, accuracy: float, leaf_groups: int
) -> tuple[float, float, str, tuple[float, float]]:
    """95% uncertainty interval for image-level accuracy over leaf-group clusters.

    Primary estimate: cluster-robust (survey linearization) standard error for
    the ratio of correct to chosen images, treating each leaf group as an
    independent cluster, with a logit back-transform so bounds stay in [0, 1].
    This accounts for unequal group sizes and within-group correlation
    instead of pretending photos are independent. At the 0/1 boundary (or
    with a single group) the linearization degenerates, so the conservative
    Wilson bound at the leaf-group count is reported instead and named as a
    screening fallback via the returned method string.
    """
    screening = wilson_interval(accuracy, leaf_groups)
    if leaf_groups < 2 or not 0.0 < accuracy < 1.0:
        return screening[0], screening[1], "wilson_screening_at_group_count", screening
    chosen_groups = groups[chosen]
    chosen_correct = correct[chosen].astype(np.float64)
    _, inverse = np.unique(chosen_groups, return_inverse=True)
    per_group_n = np.bincount(inverse).astype(np.float64)
    per_group_correct = np.bincount(inverse, weights=chosen_correct)
    residuals = per_group_correct - accuracy * per_group_n
    total = float(per_group_n.sum())
    # Ratio-estimator linearization variance with the G/(G-1) finite-cluster factor.
    variance = (leaf_groups / (leaf_groups - 1)) * float((residuals**2).sum()) / (total * total)
    standard_error = math.sqrt(variance)
    if not standard_error > 0.0:
        return screening[0], screening[1], "wilson_screening_at_group_count", screening
    logit = math.log(accuracy / (1.0 - accuracy))
    delta = Z_95 * standard_error / (accuracy * (1.0 - accuracy))

    def _sigmoid(value: float) -> float:
        return 1.0 / (1.0 + math.exp(-value))

    return _sigmoid(logit - delta), _sigmoid(logit + delta), "cluster_robust_logit_wald", screening


def summarize(chosen: np.ndarray, correct: np.ndarray, groups: np.ndarray) -> dict:
    """Coverage and accuracy of the chosen images, with group-aware uncertainty.

    Photos of one leaf nearly always succeed or fail together, so the
    uncertainty interval clusters by leaf group (see ``_group_aware_interval``)
    rather than counting images as independent. ``accuracy_low95`` /
    ``accuracy_high95`` keep their historical key names; ``uncertainty_method``
    states which estimator produced them, and the Wilson screening bound at
    the leaf-group count is always reported alongside for transparency.
    """
    images = int(chosen.sum())
    leaf_groups = len(np.unique(groups[chosen]))
    accuracy = float(correct[chosen].mean()) if images else None
    if images:
        low, high, method, screening = _group_aware_interval(
            chosen, correct, groups, accuracy, leaf_groups
        )
    else:
        low = high = method = None
        screening = (None, None)
    return {
        "images": images,
        "leaf_groups": leaf_groups,
        "errors": int((chosen & ~correct).sum()),
        "coverage": images / len(chosen),
        "accuracy": accuracy,
        "accuracy_low95": low,
        "accuracy_high95": high,
        "uncertainty_method": method,
        "accuracy_screening_low95": screening[0],
        "accuracy_screening_high95": screening[1],
    }
