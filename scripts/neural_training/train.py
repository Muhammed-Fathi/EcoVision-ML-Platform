"""Train one architecture (custom_cnn | mobilenet_v3_small | efficientnet_b0).

    python scripts/neural_training/train.py --arch mobilenet_v3_small --device cpu
    python scripts/neural_training/train.py --arch efficientnet_b0 --device cuda --config tuned.json
    python scripts/neural_training/train.py --arch custom_cnn --run-kind smoke

Run kinds: full (complete train/validation splits, the only model candidates),
pilot (bounded subset), smoke (tiny pipeline check). Only full runs can be
exported as a model that NeuralRuntime.load accepts by default.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import _common

PRESETS = {
    "full": {},
    "pilot": {
        "train_images_per_class": 100,
        "head_epochs": 1,
        "finetune_epochs": 3,
        "scratch_epochs": 6,
    },
    "smoke": {
        "train_images_per_class": 4,
        "val_images_per_class": 2,
        "head_epochs": 1,
        "finetune_epochs": 1,
        "scratch_epochs": 1,
    },
}
OVERRIDES = {
    "batch_size": int,
    "eval_batch_size": int,
    "head_epochs": int,
    "finetune_epochs": int,
    "scratch_epochs": int,
    "head_lr": float,
    "finetune_backbone_lr": float,
    "finetune_head_lr": float,
    "scratch_lr": float,
    "weight_decay": float,
    "dropout": float,
    "label_smoothing": float,
    "class_weighting": str,
    "patience": int,
    "num_workers": int,
    "train_images_per_class": int,
    "val_images_per_class": int,
    "seed": int,
}
EVIDENCE_FILES = (
    "config.json",
    "history.csv",
    "run_summary.json",
    "per_class_metrics.csv",
    "confusion_matrix.csv",
    "confusion_matrix.png",
    "learning_curves.png",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", required=True, choices=("custom_cnn", "mobilenet_v3_small", "efficientnet_b0"))
    parser.add_argument("--run-kind", default="full", choices=("full", "pilot", "smoke"))
    parser.add_argument("--config", type=Path, help="JSON overrides, e.g. best_config.json from tune.py")
    for name, kind in OVERRIDES.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=kind, dest=name)
    parser.add_argument("--no-pretrained", action="store_true", help="random init (pilot/smoke only)")
    parser.add_argument("--weights-dir", type=Path, default=_common.DEFAULT_WEIGHTS_DIR)
    parser.add_argument("--staging-dir", help=f"default: ${_common.STAGING_ENV} or .cache/a6_staging")
    parser.add_argument("--output-dir", type=Path, help="run directory (default: STAGING/runs/<arch>-<kind>)")
    parser.add_argument("--evidence-dir", type=Path, help="also copy metrics and figures here")
    parser.add_argument("--resume", action="store_true")
    _common.add_data_argument(parser)
    _common.add_runtime_arguments(parser)
    return parser


def make_config(args: argparse.Namespace):
    from src.neural_knowledge.model.training import TrainConfig, with_overrides

    overrides = dict(PRESETS[args.run_kind])
    if args.config:
        loaded = json.loads(args.config.read_text(encoding="utf-8"))
        if loaded.get("architecture", args.arch) != args.arch:
            raise SystemExit(f"--config is for {loaded['architecture']}, not {args.arch}")
        overrides.update({k: v for k, v in loaded.items() if k not in ("architecture", "run_kind")})
    overrides.update({name: getattr(args, name) for name in OVERRIDES if getattr(args, name) is not None})
    if args.no_pretrained:
        overrides["pretrained"] = False
    config = with_overrides(TrainConfig(architecture=args.arch, run_kind=args.run_kind), overrides)
    config.validate()
    return config


def copy_evidence(run_dir: Path, evidence_dir: Path) -> None:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    for name in EVIDENCE_FILES:
        if (run_dir / name).is_file():
            shutil.copyfile(run_dir / name, evidence_dir / name)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _common.set_threads(args.threads)
    config = make_config(args)

    from src.neural_knowledge.model.data import rows_for_split
    from src.neural_knowledge.model.training import train_model
    from src.neural_knowledge.model.weights import WeightsUnavailableError

    class_names, rows, _, report, color_root = _common.load_data(args.data_root)
    run_dir = args.output_dir or _common.staging_dir(args.staging_dir) / "runs" / f"{args.arch}-{args.run_kind}"
    try:
        summary = train_model(
            config,
            train_rows=rows_for_split(rows, "train"),
            val_rows=rows_for_split(rows, "validation"),
            color_root=color_root,
            run_dir=run_dir,
            class_names=class_names,
            data_report=report,
            weights_dir=args.weights_dir,
            device=args.device,
            resume=args.resume,
            log=lambda message: print(message, flush=True),
        )
    except WeightsUnavailableError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2
    if args.evidence_dir:
        copy_evidence(run_dir, args.evidence_dir)
    print(json.dumps({k: summary[k] for k in ("architecture", "run_kind", "best_epoch", "validation")}, indent=2))
    print(f"run directory: {_common.display_path(run_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
