"""Compare finished runs, choose by the contract rule, calibrate and export.

Rule: highest validation macro-F1; tie -> validation balanced accuracy; tie ->
lower median single-image CPU latency measured on this machine under identical
conditions. A production selection requires full runs of all three
architectures on the same split.
"""

from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import metrics as metric_tools
from .artifacts import atomic_write_bytes, atomic_write_json, export_artifacts
from .preprocessing import PreprocessSpec
from .spec import ARCHITECTURES, EXPECTED_SPLIT_COUNTS, SPLIT_MANIFEST_PATH, sha256_file

RANKING_RULE = "validation macro-F1, then validation balanced accuracy, then lower median CPU latency"


def load_run(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "completed":
        raise ValueError(f"{run_dir}: run is not completed.")
    if sha256_file(run_dir / "best_state.pt") != summary.get("best_state_sha256"):
        raise ValueError(f"{run_dir}: best_state.pt does not match run_summary.json.")
    summary["run_dir"] = str(run_dir)
    return summary


def benchmark_latency(
    architecture: str, state_path: Path | None = None, *, threads: int = 1, warmup: int = 5, iterations: int = 30
) -> dict[str, Any]:
    """Median/p90 single-image forward latency on CPU (model only)."""
    import torch

    from .architectures import build_model

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        model = build_model(architecture)
        if state_path is not None:
            model.load_state_dict(torch.load(state_path, map_location="cpu", weights_only=True))
        model.eval()
        generator = torch.Generator().manual_seed(0)
        image = torch.randn(1, 3, 224, 224, generator=generator)
        times = []
        with torch.no_grad():
            for index in range(warmup + iterations):
                started = time.perf_counter()
                model.forward_with_embedding(image)
                if index >= warmup:
                    times.append((time.perf_counter() - started) * 1000.0)
    finally:
        torch.set_num_threads(previous_threads)
    return {
        "device": "cpu",
        "threads": threads,
        "batch_size": 1,
        "iterations": iterations,
        "median_ms": float(np.median(times)),
        "p90_ms": float(np.percentile(times, 90)),
    }


def rank_runs(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order runs by the contract rule (needs ``latency.median_ms``)."""
    return sorted(
        runs,
        key=lambda run: (
            -run["validation"]["macro_f1"],
            -run["validation"]["balanced_accuracy"],
            run["latency"]["median_ms"],
            run["architecture"],
        ),
    )


def check_comparable(runs: Sequence[dict[str, Any]], *, require_full: bool) -> None:
    if not runs:
        raise ValueError("No runs to compare.")
    split_hashes = {run["data"]["split_manifest_sha256"] for run in runs}
    validation_sizes = {run["data"]["validation_images"] for run in runs}
    if len(split_hashes) != 1 or len(validation_sizes) != 1:
        raise ValueError("Runs used different splits or validation sets and cannot be compared.")
    if not require_full:
        return
    missing = set(ARCHITECTURES) - {run["architecture"] for run in runs}
    if missing:
        raise ValueError(f"A production selection needs all three architectures; missing {sorted(missing)}.")
    not_full = [run["run_dir"] for run in runs if run["run_kind"] != "full"]
    if not_full:
        raise ValueError(f"Only full runs can be selected; not full: {not_full}")
    if validation_sizes != {EXPECTED_SPLIT_COUNTS["validation"]}:
        raise ValueError("Full runs must be validated on the complete validation split.")


COMPARISON_FIELDS = (
    "rank",
    "architecture",
    "run_kind",
    "run_name",
    "train_images",
    "validation_images",
    "epochs_run",
    "best_epoch",
    "pretrained",
    "val_macro_f1",
    "val_balanced_accuracy",
    "val_accuracy",
    "parameters",
    "conv_linear_macs",
    "train_seconds",
    "median_latency_ms",
    "p90_latency_ms",
)


def comparison_rows(ranked: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for rank, run in enumerate(ranked, start=1):
        validation = run["validation"]
        rows.append(
            {
                "rank": rank,
                "architecture": run["architecture"],
                "run_kind": run["run_kind"],
                "run_name": Path(run["run_dir"]).name,
                "train_images": run["data"]["train_images"],
                "validation_images": run["data"]["validation_images"],
                "epochs_run": run["epochs_run"],
                "best_epoch": run["best_epoch"],
                "pretrained": run["weights_provenance"]["pretrained"],
                "val_macro_f1": round(validation["macro_f1"], 6),
                "val_balanced_accuracy": round(validation["balanced_accuracy"], 6),
                "val_accuracy": round(validation["accuracy"], 6),
                "parameters": run["parameters"],
                "conv_linear_macs": run["conv_linear_macs"],
                "train_seconds": round(run["timing"]["train_seconds"], 1),
                "median_latency_ms": round(run["latency"]["median_ms"], 2),
                "p90_latency_ms": round(run["latency"]["p90_ms"], 2),
            }
        )
    return rows


def write_comparison(ranked: Sequence[dict[str, Any]], output_dir: Path, extra: dict[str, Any]) -> list[dict[str, Any]]:
    rows = comparison_rows(ranked)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COMPARISON_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    output_dir = Path(output_dir)
    atomic_write_bytes(output_dir / "model_comparison.csv", buffer.getvalue().encode("utf-8"))
    atomic_write_json(output_dir / "selection.json", {"ranking_rule": RANKING_RULE, "ranking": rows, **extra})
    return rows


def select_and_export(
    run_dirs: Sequence[Path],
    *,
    artifact_dir: Path | None,
    results_dir: Path,
    class_names: Sequence[str],
    allow_unqualified: bool = False,
    latency_threads: int = 1,
    latency_iterations: int = 30,
    split_manifest_path: Path = SPLIT_MANIFEST_PATH,
) -> dict[str, Any]:
    """Rank runs, fit temperature on validation logits, export the winner."""
    runs = [load_run(path) for path in run_dirs]
    check_comparable(runs, require_full=not allow_unqualified)
    for run in runs:
        run["latency"] = benchmark_latency(
            run["architecture"],
            Path(run["run_dir"]) / "best_state.pt",
            threads=latency_threads,
            iterations=latency_iterations,
        )
    ranked = rank_runs(runs)
    winner = ranked[0]
    with np.load(Path(winner["run_dir"]) / "validation_outputs.npz", allow_pickle=False) as saved:
        logits, labels = saved["logits"], saved["labels"]
    calibration = metric_tools.fit_temperature(logits, labels)
    adopted = calibration["adopted"]
    selection = {
        "ranking_rule": RANKING_RULE,
        "selected_run": Path(winner["run_dir"]).name,
        "selected_architecture": winner["architecture"],
        "qualified": not allow_unqualified,
        "candidates": comparison_rows(ranked),
        "latency_conditions": {k: winner["latency"][k] for k in ("device", "threads", "batch_size", "iterations")},
        "calibration": calibration,
    }
    manifest = None
    if artifact_dir is not None:
        import torch

        state = torch.load(Path(winner["run_dir"]) / "best_state.pt", map_location="cpu", weights_only=True)
        manifest = export_artifacts(
            artifact_dir,
            state_dict=state,
            architecture=winner["architecture"],
            run_kind=winner["run_kind"],
            dropout=winner["config"]["dropout"],
            class_names=class_names,
            preprocessing=PreprocessSpec(),
            score_type="temperature_scaled_softmax" if adopted else "softmax_uncalibrated",
            temperature=calibration["temperature"] if adopted else 1.0,
            weights_provenance=winner["weights_provenance"],
            data=winner["data"],
            validation=winner["validation"],
            training={
                "config": winner["config"],
                "epochs_run": winner["epochs_run"],
                "best_epoch": winner["best_epoch"],
                "timing": winner["timing"],
            },
            selection=selection,
            environment=winner["environment"],
            source_revision=winner["source_revision"],
            split_manifest_path=split_manifest_path,
        )
        selection["model_sha256"] = manifest["model_sha256"]
    write_comparison(ranked, results_dir, {k: v for k, v in selection.items() if k not in ("ranking_rule", "candidates")})
    return {"winner": winner, "selection": selection, "manifest": manifest}
