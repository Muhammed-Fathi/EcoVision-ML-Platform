#!/usr/bin/env python3
"""CP06 centrally gated final held-out evaluator (CLI).

Default mode is audit-only: it verifies the frozen model, train-only case
index, disabled policy candidate and validation evidence, plus split and
inventory metadata, but reads **no** held-out image bytes and selects no
test rows.

Actual evaluation requires both ``--evaluate-heldout`` and a central
``--authorization-file`` bound to the exact artifact hashes and evaluator
commit. See ``docs/A6_CP06_FINAL_EVALUATION_RUNBOOK.md`` for the exact
Windows CMD sequence. This script never retrains, recalibrates, retunes,
changes the split, rebuilds the index, or activates the policy.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.neural_knowledge.evaluation.heldout import (  # noqa: E402
    AUDIT_NAME,
    HeldoutAuthorizationError,
    HeldoutEvaluationError,
    evaluate_final_heldout,
    load_and_audit_frozen_artifacts,
    load_heldout_authorization,
)
from src.neural_knowledge.model.data import (  # noqa: E402
    DataVerificationError,
    resolve_color_root,
    verify_contract_data,
)
from src.neural_knowledge.model.spec import (  # noqa: E402
    DATASET_MANIFEST_PATH,
    SPLIT_MANIFEST_PATH,
    load_canonical_class_names,
    sha256_file,
)


def _git_head(root: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = completed.stdout.strip()
    return value if completed.returncode == 0 and len(value) == 40 else None


def _git_tree_is_clean(root: Path) -> bool | None:
    """True/False for a readable git status; None when git cannot answer."""
    try:
        completed = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return not completed.stdout.strip()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifact-dir", type=Path, required=True, help="Frozen model artifact directory")
    parser.add_argument("--index-dir", type=Path, required=True, help="Frozen train-only case-index directory")
    parser.add_argument("--policy-path", type=Path, required=True, help="Frozen policy_candidate.json")
    parser.add_argument("--validation-report", type=Path, required=True, help="Sibling validation_report.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="Evaluation/audit output directory")
    parser.add_argument("--data-root", type=Path, default=None, help="PlantVillage raw/color root (or its parent)")
    parser.add_argument("--split-manifest", type=Path, default=SPLIT_MANIFEST_PATH)
    parser.add_argument("--dataset-manifest", type=Path, default=DATASET_MANIFEST_PATH)
    parser.add_argument("--authorization-file", type=Path, default=None, help="Central authorization JSON")
    parser.add_argument("--evaluate-heldout", action="store_true", help="Run the authorized final evaluation")
    parser.add_argument("--audit-only", action="store_true", help="Audit only; select no test rows and read no test bytes")
    parser.add_argument("--expected-model-sha256")
    parser.add_argument("--expected-index-sha256")
    parser.add_argument("--expected-validation-report-sha256")
    parser.add_argument("--expected-result-zip-sha256")
    parser.add_argument("--result-zip", type=Path, default=None)
    parser.add_argument("--expected-training-source-revision")
    parser.add_argument("--expected-evaluator-commit")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=0, help="Torch CPU threads (0 = library default)")
    parser.add_argument("--no-resume", action="store_true", help="Refuse to reuse any existing evaluation records")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.evaluate_heldout and args.audit_only:
        print("Refusing to run: --evaluate-heldout and --audit-only are mutually exclusive.", file=sys.stderr)
        return 2

    authorization = None
    gate_commit: str | None = None
    try:
        # Central gate first: no split selection and no held-out byte access
        # can happen before a bound authorization record loads.
        if args.evaluate_heldout and args.authorization_file is None:
            raise HeldoutAuthorizationError(
                "Final held-out evaluation requires --authorization-file; refusing to select test rows."
            )
        if args.evaluate_heldout or args.authorization_file is not None:
            # CP06-R1: authorization is bound to the actual readable HEAD of
            # a clean checkout. An explicit --expected-evaluator-commit may
            # restate HEAD but can never substitute for it, and an unreadable
            # tree status (None) refuses exactly like a dirty tree.
            actual_head = _git_head(ROOT)
            if actual_head is None:
                raise HeldoutAuthorizationError(
                    "Cannot determine the evaluator commit (git rev-parse HEAD failed); refusing to evaluate."
                )
            if args.expected_evaluator_commit is not None and args.expected_evaluator_commit != actual_head:
                raise HeldoutAuthorizationError(
                    "--expected-evaluator-commit differs from the actual git HEAD; refusing to evaluate."
                )
            if _git_tree_is_clean(ROOT) is not True:
                raise HeldoutAuthorizationError(
                    "Evaluator checkout is not a readable clean tree; refusing to evaluate a non-commit tree."
                )
            gate_commit = actual_head
        if args.evaluate_heldout:
            authorization = load_heldout_authorization(
                args.authorization_file,
                expected_evaluator_commit=gate_commit,
                require_evaluator_commit=True,
            )
        elif args.authorization_file is not None:
            authorization = load_heldout_authorization(
                args.authorization_file,
                expected_evaluator_commit=gate_commit,
                require_evaluator_commit=True,
            )

        if args.threads > 0:
            import torch

            torch.set_num_threads(args.threads)
            try:
                torch.set_num_interop_threads(max(1, args.threads // 2))
            except RuntimeError:
                pass  # interop pool already initialised; intra-op setting still applies

        class_names = load_canonical_class_names()
        split_rows, inventory, data_report = verify_contract_data(class_names)
        split_sha256 = sha256_file(args.split_manifest)

        bundle = load_and_audit_frozen_artifacts(
            artifact_dir=args.artifact_dir,
            index_dir=args.index_dir,
            policy_path=args.policy_path,
            validation_report_path=args.validation_report,
            split_manifest_path=args.split_manifest,
            class_names=class_names,
            split_rows=split_rows,
            inventory=inventory,
            inventory_digest_sha256=data_report["inventory_digest_sha256"],
            dataset_source_revision=data_report["source_revision"],
            split_report=data_report,
            authorization=authorization,
            expected_model_sha256=args.expected_model_sha256,
            expected_index_sha256=args.expected_index_sha256,
            expected_validation_report_sha256=args.expected_validation_report_sha256,
            result_zip_path=args.result_zip,
            expected_result_zip_sha256=args.expected_result_zip_sha256,
            expected_training_source_revision=args.expected_training_source_revision,
            expected_evaluator_commit=gate_commit,
            enforce_pinned_split_manifest=True,
        )

        args.output_dir.mkdir(parents=True, exist_ok=True)
        if not args.evaluate_heldout:
            from src.neural_knowledge.model.artifacts import atomic_write_json

            atomic_write_json(args.output_dir / AUDIT_NAME, bundle.audit)
            print("CP06 artifact audit: PASS")
            print("Final held-out evaluation: NOT_RUN (audit-only; no test rows selected, no test bytes read)")
            return 0

        color_root = resolve_color_root(args.data_root)
        report = evaluate_final_heldout(
            bundle,
            split_rows=split_rows,
            inventory=inventory,
            inventory_digest_sha256=data_report["inventory_digest_sha256"],
            split_manifest_sha256=split_sha256,
            color_root=color_root,
            authorization=authorization,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            resume=not args.no_resume,
        )
        print("CP06 final held-out evaluation: COMPLETED")
        print(f"images={report['heldout_count']} classifier_accuracy={report['classifier']['accuracy']:.10f}")
        print(
            "frozen_threshold_policy "
            f"coverage={report['frozen_threshold_policy']['coverage']:.10f} "
            f"accuracy={report['frozen_threshold_policy']['accuracy']}"
        )
        return 0
    except (HeldoutEvaluationError, DataVerificationError, OSError, ValueError) as exc:
        print(f"Refused/failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
