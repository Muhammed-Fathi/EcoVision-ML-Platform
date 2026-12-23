"""Validation metrics, calibration error and temperature fitting."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def negative_log_likelihood(logits: np.ndarray, labels: np.ndarray) -> float:
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return float(-log_probs[np.arange(len(labels)), labels].mean())


def expected_calibration_error(probabilities: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    confidence = probabilities.max(axis=1)
    correct = (probabilities.argmax(axis=1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            error += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(error)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str]) -> dict[str, Any]:
    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    present = support > 0
    per_class = [
        {
            "class_id": i,
            "class_name": class_names[i],
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i in labels
    ]
    return {
        "n": int(len(y_true)),
        "classes_present": int(present.sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(recall[present].mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float((f1 * support).sum() / max(support.sum(), 1)),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def summary_of(metrics: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in metrics.items() if k not in ("per_class", "confusion_matrix")}


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Single-parameter temperature scaling fitted on validation logits only.

    The calibrated score is adopted only if it lowers both NLL and ECE.
    """
    logits = np.asarray(logits, dtype=np.float64)
    result = minimize_scalar(
        lambda log_t: negative_log_likelihood(logits / np.exp(log_t), labels),
        bounds=(np.log(0.05), np.log(20.0)),
        method="bounded",
    )
    temperature = float(np.exp(result.x))
    report = {
        "method": "temperature_scaling",
        "fitted_on": "validation",
        "temperature": temperature,
        "nll_uncalibrated": negative_log_likelihood(logits, labels),
        "nll_calibrated": negative_log_likelihood(logits / temperature, labels),
        "ece_uncalibrated": expected_calibration_error(softmax(logits), labels),
        "ece_calibrated": expected_calibration_error(softmax(logits / temperature), labels),
    }
    report["adopted"] = bool(
        report["nll_calibrated"] < report["nll_uncalibrated"] and report["ece_calibrated"] < report["ece_uncalibrated"]
    )
    return report


def write_per_class_csv(metrics: dict[str, Any], path: Path) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["class_id", "class_name", "precision", "recall", "f1", "support"], lineterminator="\n"
        )
        writer.writeheader()
        for row in metrics["per_class"]:
            writer.writerow({**row, **{k: f"{row[k]:.6f}" for k in ("precision", "recall", "f1")}})


def write_confusion_csv(metrics: dict[str, Any], class_names: Sequence[str], path: Path) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["true\\predicted", *class_names])
        for name, row in zip(class_names, metrics["confusion_matrix"]):
            writer.writerow([name, *row])
