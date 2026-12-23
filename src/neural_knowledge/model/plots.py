"""Learning-curve and confusion-matrix figures (matplotlib, non-interactive)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _figure(*args: Any, **kwargs: Any):
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    return plt, plt.subplots(*args, **kwargs)


def plot_learning_curves(history: Sequence[dict[str, Any]], path: Path, title: str) -> None:
    plt, (figure, (loss_axis, score_axis)) = _figure(1, 2, figsize=(10, 3.8))
    epochs = [row["epoch"] for row in history]
    loss_axis.plot(epochs, [row["train_loss"] for row in history], marker="o", label="train loss (weighted, smoothed)")
    loss_axis.plot(epochs, [row["val_loss"] for row in history], marker="o", label="validation NLL")
    score_axis.plot(epochs, [row["val_macro_f1"] for row in history], marker="o", label="validation macro-F1")
    score_axis.plot(epochs, [row["val_balanced_accuracy"] for row in history], marker="o", label="validation balanced acc.")
    for axis in (loss_axis, score_axis):
        finetune = [row["epoch"] for row in history if row.get("phase") == "finetune"]
        if finetune and finetune[0] > 1:
            axis.axvline(finetune[0] - 0.5, color="grey", linestyle="--", linewidth=1)
        axis.set_xlabel("epoch")
        axis.legend(fontsize=8)
        axis.grid(alpha=0.3)
    score_axis.set_ylim(0, 1)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(figure)


def plot_confusion_matrix(matrix: Sequence[Sequence[int]], class_names: Sequence[str], path: Path, title: str) -> None:
    counts = np.asarray(matrix, dtype=np.float64)
    normalized = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    plt, (figure, axis) = _figure(figsize=(13, 11))
    image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ticks = np.arange(len(class_names))
    labels = [f"{i:02d} {name}" for i, name in enumerate(class_names)]
    axis.set_xticks(ticks, [str(i) for i in ticks], fontsize=6, rotation=90)
    axis.set_yticks(ticks, labels, fontsize=6)
    axis.set_xlabel("predicted class id")
    axis.set_ylabel("true class")
    axis.set_title(f"{title}\nrow-normalised confusion matrix (recall on the diagonal)")
    figure.colorbar(image, ax=axis, fraction=0.035)
    figure.tight_layout()
    figure.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(figure)
