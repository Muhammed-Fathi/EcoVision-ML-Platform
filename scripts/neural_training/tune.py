"""Bounded hyperparameter search on the pre-declared tuning subset.

    python scripts/neural_training/tune.py --arch mobilenet_v3_small [--max-trials 4]

Each trial trains on the split manifest's ``in_tuning_subset`` rows (a
whole-leaf-group, stratified subset of *train*) with a short epoch budget and
is scored on the validation split. The best settings are written to
STAGING/tuning/<arch>/best_config.json for train.py --config.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import _common

# Declared up front; at most --max-trials of these are run, in order.
SEARCH_SPACE = {
    "custom_cnn": [
        {"scratch_lr": 3e-3, "class_weighting": "sqrt_inverse"},
        {"scratch_lr": 1e-3, "class_weighting": "sqrt_inverse"},
        {"scratch_lr": 3e-3, "class_weighting": "effective_number"},
        {"scratch_lr": 3e-3, "class_weighting": "none"},
    ],
    "mobilenet_v3_small": [
        {"finetune_backbone_lr": 1e-4, "finetune_head_lr": 1e-3, "class_weighting": "sqrt_inverse"},
        {"finetune_backbone_lr": 3e-4, "finetune_head_lr": 1e-3, "class_weighting": "sqrt_inverse"},
        {"finetune_backbone_lr": 3e-5, "finetune_head_lr": 3e-4, "class_weighting": "sqrt_inverse"},
        {"finetune_backbone_lr": 1e-4, "finetune_head_lr": 1e-3, "class_weighting": "effective_number"},
    ],
}
SEARCH_SPACE["efficientnet_b0"] = SEARCH_SPACE["mobilenet_v3_small"]
BUDGET = {"head_epochs": 1, "finetune_epochs": 3, "scratch_epochs": 6, "patience": 3}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", required=True, choices=sorted(SEARCH_SPACE))
    parser.add_argument("--max-trials", type=int, default=4)
    parser.add_argument("--train-images-per-class", type=int, help="shrink trials further (recorded)")
    parser.add_argument("--epochs-scale", type=float, default=1.0, help="multiply the trial epoch budget")
    parser.add_argument("--weights-dir", type=Path, default=_common.DEFAULT_WEIGHTS_DIR)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--staging-dir")
    parser.add_argument("--evidence-dir", type=Path)
    _common.add_data_argument(parser)
    _common.add_runtime_arguments(parser)
    args = parser.parse_args(argv)
    _common.set_threads(args.threads)

    from src.neural_knowledge.model.artifacts import atomic_write_bytes, atomic_write_json
    from src.neural_knowledge.model.data import rows_for_split
    from src.neural_knowledge.model.training import TrainConfig, train_model, with_overrides
    from src.neural_knowledge.model.weights import (
        PRETRAINED_SOURCES,
        WeightsUnavailableError,
        load_pretrained_state_dict,
    )

    class_names, rows, _, report, color_root = _common.load_data(args.data_root)
    train_rows = [row for row in rows_for_split(rows, "train") if row.in_tuning_subset]
    val_rows = rows_for_split(rows, "validation")
    out = _common.staging_dir(args.staging_dir) / "tuning" / args.arch
    budget = {k: max(1, round(v * args.epochs_scale)) for k, v in BUDGET.items()}
    results = []
    if args.arch != "custom_cnn" and not args.no_pretrained:
        try:  # fail before any trial if the official weights are unavailable
            load_pretrained_state_dict(args.weights_dir, PRETRAINED_SOURCES[args.arch])
        except WeightsUnavailableError as exc:
            print(f"BLOCKED: {exc}", file=sys.stderr)
            return 2
    for index, params in enumerate(SEARCH_SPACE[args.arch][: max(1, args.max_trials)], start=1):
        overrides = {**budget, **params, "num_workers": args.num_workers,
                     "train_images_per_class": args.train_images_per_class,
                     "pretrained": not args.no_pretrained}
        config = with_overrides(TrainConfig(architecture=args.arch, run_kind="pilot"), overrides)
        summary = train_model(
            config, train_rows=train_rows, val_rows=val_rows, color_root=color_root,
            run_dir=out / f"trial-{index}", class_names=class_names, data_report=report,
            weights_dir=args.weights_dir, device=args.device, plots=False,
            log=lambda message: print(message, flush=True),
        )
        results.append(
            {
                "trial": index,
                **params,
                "val_macro_f1": summary["validation"]["macro_f1"],
                "val_balanced_accuracy": summary["validation"]["balanced_accuracy"],
                "best_epoch": summary["best_epoch"],
                "train_images": summary["data"]["train_images"],
                "train_seconds": round(summary["timing"]["train_seconds"], 1),
            }
        )
    best = max(results, key=lambda r: (r["val_macro_f1"], r["val_balanced_accuracy"]))
    best_params = SEARCH_SPACE[args.arch][best["trial"] - 1]
    atomic_write_json(out / "best_config.json", {"architecture": args.arch, **best_params})
    fields = list(dict.fromkeys(key for row in results for key in row))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
    for target in [out, args.evidence_dir]:
        if target:
            atomic_write_bytes(Path(target) / f"tuning_{args.arch}.csv", buffer.getvalue().encode("utf-8"))
    print(json.dumps({"best": best, "best_config": _common.display_path(out / "best_config.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
