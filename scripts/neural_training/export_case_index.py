"""Export the train-only case index and validation outputs for CP02.

    python scripts/neural_training/export_case_index.py [--artifact-dir models/images_neural]

Outputs stay in local staging (never Git). --allow-unqualified and --per-class
exist for smoke checks of a pilot artifact only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _common


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifact-dir", type=Path, default=_common.ARTIFACT_DIR)
    parser.add_argument("--staging-dir")
    parser.add_argument("--index-dir", type=Path, help="default: STAGING/case_index")
    parser.add_argument("--validation-dir", type=Path, help="default: STAGING/validation_outputs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--per-class", type=int, help="subset per class (unqualified artifacts only)")
    parser.add_argument("--allow-unqualified", action="store_true")
    _common.add_data_argument(parser)
    _common.add_runtime_arguments(parser)
    args = parser.parse_args(argv)
    _common.set_threads(args.threads)

    from src.neural_knowledge.model.cases import export_case_index, export_validation_outputs
    from src.neural_knowledge.model.runtime import NeuralRuntime
    from src.neural_knowledge.model.training import resolve_device

    _, rows, inventory, _, color_root = _common.load_data(args.data_root)
    runtime = NeuralRuntime.load(
        args.artifact_dir, device=str(resolve_device(args.device)), allow_unqualified=args.allow_unqualified
    )
    staging = _common.staging_dir(args.staging_dir)
    common = dict(
        split_rows=rows, inventory=inventory, color_root=color_root,
        batch_size=args.batch_size, num_workers=args.num_workers, per_class=args.per_class,
    )
    index_dir = args.index_dir or staging / "case_index"
    validation_dir = args.validation_dir or staging / "validation_outputs"
    for label, exporter, target in (
        ("case index (train)", export_case_index, index_dir),
        ("validation outputs", export_validation_outputs, validation_dir),
    ):
        manifest = exporter(runtime, output_dir=target, **common)
        print(f"{label}: {manifest['rows']} rows -> {_common.display_path(target)}")
        for name, info in manifest["files"].items():
            print(f"  {name} sha256={info['sha256']}")
    print(f"model_sha256: {runtime.model_sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
