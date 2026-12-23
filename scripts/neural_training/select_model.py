"""Compare runs, pick the winner (contract rule), calibrate and export.

    python scripts/neural_training/select_model.py --runs RUN_A RUN_B RUN_C

Production selection requires full runs of all three architectures and writes
models/images_neural/. --allow-unqualified (pilot/smoke) needs an explicit
--artifact-dir outside models/ and marks the artifact as unqualified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _common


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--allow-unqualified", action="store_true")
    parser.add_argument("--latency-threads", type=int, default=1)
    parser.add_argument("--latency-iterations", type=int, default=30)
    args = parser.parse_args(argv)

    artifact_dir = args.artifact_dir
    results_dir = args.results_dir
    if args.allow_unqualified:
        if artifact_dir is not None and (_common.REPO_ROOT / "models") in [artifact_dir.resolve(), *artifact_dir.resolve().parents]:
            parser.error("unqualified artifacts must not be written under models/")
        if results_dir is None:
            parser.error("--allow-unqualified requires an explicit --results-dir")
    else:
        artifact_dir = artifact_dir or _common.ARTIFACT_DIR
        results_dir = results_dir or _common.RESULTS_DIR / "selection"

    from src.neural_knowledge.model.selection import select_and_export
    from src.neural_knowledge.model.spec import load_canonical_class_names

    outcome = select_and_export(
        args.runs,
        artifact_dir=artifact_dir,
        results_dir=results_dir,
        class_names=load_canonical_class_names(),
        allow_unqualified=args.allow_unqualified,
        latency_threads=args.latency_threads,
        latency_iterations=args.latency_iterations,
    )
    selection = outcome["selection"]
    print(json.dumps({k: selection[k] for k in ("selected_run", "selected_architecture", "qualified", "candidates")}, indent=2))
    if outcome["manifest"]:
        print(f"model_sha256: {outcome['manifest']['model_sha256']}")
        print(f"artifacts: {_common.display_path(artifact_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
