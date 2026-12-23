"""The complete authorised-machine pipeline, one command (Windows or Linux).

    python scripts/neural_training/run_full_pipeline.py --device cuda
    python scripts/neural_training/run_full_pipeline.py --device cpu --skip-tuning

Steps: verify data (hashing train/val images) -> verify pretrained weights ->
bounded tuning -> full training of all three architectures -> selection,
calibration and export to models/images_neural/ -> train-only case index and
validation outputs in local staging. Stops at the first failure. Rerun with
--resume to continue interrupted training. The test split is never used.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import _common

ARCHS = ("custom_cnn", "mobilenet_v3_small", "efficientnet_b0")
HERE = Path(__file__).resolve().parent


def step(script: str, *arguments: str) -> None:
    command = [sys.executable, str(HERE / script), *arguments]
    shown = [_common.display_path(a) if Path(a).is_absolute() else a for a in arguments]
    print(f"\n=== {script} {' '.join(shown)}", flush=True)
    code = subprocess.call(command, cwd=_common.REPO_ROOT)
    if code != 0:
        raise SystemExit(f"{script} failed with exit code {code}; pipeline stopped.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--data-root")
    parser.add_argument("--staging-dir")
    parser.add_argument("--weights-dir", default=str(_common.DEFAULT_WEIGHTS_DIR))
    parser.add_argument("--threads")
    parser.add_argument("--num-workers", default="2")
    parser.add_argument("--skip-tuning", action="store_true", help="use the default hyperparameters")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    staging = _common.staging_dir(args.staging_dir)
    data = ["--data-root", args.data_root] if args.data_root else []
    runtime = ["--device", args.device, *(["--threads", args.threads] if args.threads else [])]
    step("verify_data.py", *data, "--hash-images", "--output", str(_common.RESULTS_DIR / "data_verification.json"))
    step("fetch_pretrained_weights.py", "--weights-dir", args.weights_dir)

    runs = []
    for arch in ARCHS:
        config: list[str] = []
        if not args.skip_tuning:
            best = staging / "tuning" / arch / "best_config.json"
            if not (args.resume and best.is_file()):
                step("tune.py", "--arch", arch, "--weights-dir", args.weights_dir, "--staging-dir", str(staging),
                     "--num-workers", args.num_workers, "--evidence-dir", str(_common.RESULTS_DIR / "tuning"),
                     *data, *runtime)
            config = ["--config", str(best)]
        run_dir = staging / "runs" / f"{arch}-full"
        step("train.py", "--arch", arch, "--run-kind", "full", "--weights-dir", args.weights_dir,
             "--output-dir", str(run_dir), "--evidence-dir", str(_common.RESULTS_DIR / arch),
             "--num-workers", args.num_workers, *config, *data, *runtime,
             *(["--resume"] if args.resume else []))
        runs.append(str(run_dir))

    step("select_model.py", "--runs", *runs)
    step("export_case_index.py", "--staging-dir", str(staging), "--num-workers", args.num_workers, *data, *runtime)
    print("\nPipeline complete. Artifacts are local; publish only after central approval.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
