#!/usr/bin/env python3
"""Choose the experimental A6 decision policy from validation images only.

    python scripts/neural_knowledge/select_policy.py \
        --checkpoint STAGED/best_model.pt --index-dir STAGED/index \
        --validation-dir STAGED/validation --output-dir NEW_FOLDER \
        --min-accuracy TARGET --min-coverage TARGET

Every validation image is retrieved against the verified train-only index and measured by the
same functions that ``reason`` uses. A fixed grid of thresholds is then compared:

    coverage             share of validation images whose decision would be "supported"
    selective accuracy   share of those supported images whose predicted class is right

A grid point is feasible if its coverage reaches --min-coverage and the lower bound of its
group-aware 95% uncertainty interval for selective accuracy reaches --min-accuracy. The feasible point with the greatest
coverage wins. Ties go to higher accuracy, then to the stricter rule. Both targets are choices
for the central reviewer, so they have no defaults.

--validation-dir holds:

    validation_outputs.npz     float32 "embeddings" [M, 128] and "logits" [M, classes]
    validation_cases.jsonl     M rows in the form of cases.jsonl, with split "validation"
    validation_manifest.json   the VALIDATION_FIELDS below

--output-dir receives:

    validation_report.json     results, per-class table and the hash of every input
    policy_sweep.csv           every grid point
    policy_candidate.json      only if a point is feasible; disabled until central review

The test partition stays sealed. Nothing here reads it, and a row from any partition other than
validation stops the run. Outputs have no timestamps, so a repeat run gives identical bytes.
"""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import math
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.neural_knowledge.knowledge._common import is_between, parse_json, sha256_hex  # noqa: E402
from src.neural_knowledge.knowledge.reasoning import (  # noqa: E402
    POLICY_CANDIDATE,
    POLICY_SCHEMA_VERSION,
    SCORE_LABELS,
    Evidence,
    measure_evidence,
    weigh_evidence,
)
from src.neural_knowledge.knowledge.retrieval import (  # noqa: E402
    EMBEDDING_DIM,
    CaseIndex,
    CaseIndexError,
    check_hashes,
    class_map_sha256,
    parse_arrays,
    parse_cases,
    parse_manifest,
    parse_split,
    read_bytes,
)
# CP06: the estimator lives in one shared module (also used by the final
# held-out evaluator). Re-exported here for the existing callers/tests.
from src.neural_knowledge.knowledge.uncertainty import (  # noqa: E402,F401
    Z_95,
    _group_aware_interval,
    summarize,
    wilson_interval,
)

K = 5
MIN_AGREEMENT_GRID = (3, 4, 5)
# Steps of 0.05, then 0.01 near 1, where a well-trained network puts most scores.
THRESHOLD_GRID = tuple(value / 100 for value in (*range(0, 100, 5), 96, 97, 98, 99))
FEW_GROUPS = 30

OUTPUTS_NAME = "validation_outputs.npz"
ROWS_NAME = "validation_cases.jsonl"
VALIDATION_MANIFEST_NAME = "validation_manifest.json"
VALIDATION_FIELDS = (
    "schema_version",
    "model_sha256",
    "split_manifest_sha256",
    "class_map_sha256",
    "validation_outputs_sha256",
    "validation_cases_sha256",
    "score_type",
    "temperature",
)
REPORT_NAME = "validation_report.json"
SWEEP_NAME = "policy_sweep.csv"
CANDIDATE_NAME = "policy_candidate.json"

LIMITATIONS = (
    "Validation images also guided model selection and any temperature fit, so these figures "
    "are likely to be somewhat optimistic.",
    "Images come from the PlantVillage dataset. These figures do not describe field photos.",
    "The accuracy bounds are group-aware uncertainty bounds, not formal confidence intervals "
    "for field performance: leaf groups are treated as the sampling clusters (cluster-robust "
    "linearization, with a Wilson screening bound at the group count at the 0/1 boundary). "
    "Some groups are inferred from file names, so a few may still split one physical leaf.",
    "Per-class coverage is thin: validation contains few leaf groups per class, so classes "
    "flagged few_leaf_groups in per_class have very uncertain supported accuracy even when "
    "overall coverage is high.",
    "The best of many grid points is reported, which also favours optimistic figures.",
)


def load_validation(directory: Path, split_path: Path, index: CaseIndex) -> tuple:
    """Return (rows, embeddings, scores, manifest) for the whole validation partition."""
    manifest_bytes = read_bytes(directory / VALIDATION_MANIFEST_NAME)
    outputs_bytes = read_bytes(directory / OUTPUTS_NAME)
    rows_bytes = read_bytes(directory / ROWS_NAME)
    split_bytes = read_bytes(split_path)
    class_names = index.binding.class_names

    manifest = parse_manifest(manifest_bytes, VALIDATION_MANIFEST_NAME, VALIDATION_FIELDS)
    check_hashes(
        manifest,
        VALIDATION_MANIFEST_NAME,
        {
            "model_sha256": index.binding.model_sha256,
            "split_manifest_sha256": sha256_hex(split_bytes),
            "class_map_sha256": class_map_sha256(class_names),
            "validation_outputs_sha256": sha256_hex(outputs_bytes),
            "validation_cases_sha256": sha256_hex(rows_bytes),
        },
    )
    score_type, temperature = manifest["score_type"], manifest["temperature"]
    if score_type not in tuple(SCORE_LABELS):
        raise CaseIndexError(f"{VALIDATION_MANIFEST_NAME}: unknown score_type.")
    if not is_between(temperature, 1e-3, 1e3) or (
        score_type == "softmax_uncalibrated" and temperature != 1
    ):
        raise CaseIndexError(f"{VALIDATION_MANIFEST_NAME}: temperature does not fit score_type.")

    split = parse_split(split_bytes)
    rows = parse_cases(rows_bytes, ROWS_NAME, "validation", split, class_names)
    expected = sum(member["split"] == "validation" for member in split.values())
    if len(rows) != expected:
        raise CaseIndexError(f"{ROWS_NAME} covers {len(rows)} of {expected} validation images.")
    arrays = parse_arrays(
        outputs_bytes,
        OUTPUTS_NAME,
        {"embeddings": EMBEDDING_DIM, "logits": len(class_names)},
        len(rows),
        integer_columns={"labels": len(class_names)},
    )
    if "labels" in arrays:
        # CP01 exports integer labels beside logits/embeddings (canonical v1.0).
        # They are evidence only when they agree with the canonical row order.
        expected_labels = np.asarray([row["class_id"] for row in rows], dtype=np.int64)
        if not np.array_equal(arrays["labels"], expected_labels):
            raise CaseIndexError(f"{OUTPUTS_NAME}: labels do not match the validation rows.")
    logits = arrays["logits"].astype(np.float64) / temperature
    scores = np.exp(logits - logits.max(axis=1, keepdims=True))
    scores /= scores.sum(axis=1, keepdims=True)
    return rows, arrays["embeddings"], scores, manifest


def check_image_hashes(rows: Sequence[dict], dataset_manifest: bytes) -> None:
    """Confirm that every exported image is the approved dataset's file of that name."""
    try:
        inventory = parse_json(dataset_manifest.decode("utf-8"))["inventory"]["rows"]
        approved = {path: digest for path, _, digest in inventory}
    except (KeyError, TypeError, ValueError) as exc:
        raise CaseIndexError("The dataset manifest does not list the images as expected.") from exc
    changed = sum(approved.get(row["relative_path"]) != row["image_sha256"] for row in rows)
    if changed:
        raise CaseIndexError(f"{changed} exported image hashes differ from the dataset manifest.")


def sweep(
    evidence: Sequence[Evidence], correct: np.ndarray, groups: np.ndarray
) -> tuple[list[dict], list[np.ndarray]]:
    """Summarize every grid point. Returns the points and the images each one supports."""
    enough = np.array([item.groups_found >= K for item in evidence])
    score = np.array([item.score for item in evidence])
    agreeing = np.array([item.groups_agreeing for item in evidence])
    similarity = np.array(
        [
            -np.inf if item.best_agreeing_similarity is None else item.best_agreeing_similarity
            for item in evidence
        ]
    )
    points, masks = [], []
    for min_agreement, min_score, min_similarity in itertools.product(
        MIN_AGREEMENT_GRID, THRESHOLD_GRID, THRESHOLD_GRID
    ):
        supported = (
            enough
            & (agreeing >= min_agreement)
            & (score >= min_score)
            & (similarity >= min_similarity)
        )
        points.append(
            {
                "min_agreement": min_agreement,
                "min_score": min_score,
                "min_similarity": min_similarity,
                **summarize(supported, correct, groups),
            }
        )
        masks.append(supported)
    return points, masks


def choose(points: Sequence[dict], min_accuracy: float, min_coverage: float) -> int | None:
    """Position of the winning grid point, or None if no point meets both targets."""
    feasible = [
        position
        for position, point in enumerate(points)
        if point["coverage"] >= min_coverage
        and point["images"]
        and point["accuracy_low95"] >= min_accuracy
    ]
    ranking = ("images", "accuracy", "min_agreement", "min_similarity", "min_score")
    return max(
        feasible, key=lambda position: [points[position][key] for key in ranking], default=None
    )


def per_class(
    rows: Sequence[dict],
    predicted: np.ndarray,
    supported: np.ndarray,
    groups: np.ndarray,
    class_names: Sequence[str],
) -> list[dict]:
    actual = np.array([row["class_id"] for row in rows])
    table = []
    for class_id, class_name in enumerate(class_names):
        of_class = actual == class_id
        claimed = supported & (predicted == class_id)
        leaf_groups = len(np.unique(groups[of_class]))
        table.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "images": int(of_class.sum()),
                "leaf_groups": leaf_groups,
                "few_leaf_groups": leaf_groups < FEW_GROUPS,
                "images_supported": int((of_class & supported).sum()),
                "supported_as_this_class": int(claimed.sum()),
                "supported_as_this_class_and_right": int((claimed & of_class).sum()),
            }
        )
    return table


def to_json(content: dict) -> bytes:
    return (json.dumps(content, indent=2, allow_nan=False) + "\n").encode("utf-8")


def to_csv(points: Sequence[dict]) -> bytes:
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(points[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(points)
    return text.getvalue().encode("utf-8")


def select_policy(args: argparse.Namespace) -> dict:
    """Run the selection and return the output files as {name: bytes}."""
    index = CaseIndex.load(
        args.index_dir, sha256_hex(read_bytes(args.checkpoint)), args.split_manifest
    )
    rows, embeddings, scores, manifest = load_validation(
        args.validation_dir, args.split_manifest, index
    )
    dataset_manifest = read_bytes(args.dataset_manifest)
    index_rows = index.rows()
    check_image_hashes([*index_rows, *rows], dataset_manifest)

    class_names = index.binding.class_names
    predicted = scores.argmax(axis=1)
    correct = predicted == np.array([row["class_id"] for row in rows])
    # Integer codes, because the sweep counts distinct groups thousands of times.
    groups = np.unique([row["leaf_group"] for row in rows], return_inverse=True)[1]
    evidence = []
    for row, embedding, class_id, row_scores in zip(rows, embeddings, predicted, scores):
        cases = index.retrieve(
            embedding, K, exclude_case_id=row["case_id"], exclude_leaf_group=row["leaf_group"]
        )
        prediction = {"class_id": int(class_id), "score": float(row_scores[class_id])}
        evidence.append(measure_evidence(prediction, cases, K))

    points, masks = sweep(evidence, correct, groups)
    winner = choose(points, args.min_accuracy, args.min_coverage)
    sweep_bytes = to_csv(points)
    classes_with_cases = {row["class_id"] for row in index_rows}
    report = {
        "schema_version": POLICY_SCHEMA_VERSION,
        "status": "NO_FEASIBLE_POLICY" if winner is None else "CANDIDATE_SELECTED",
        "partition": "validation",
        "inputs": {
            "model_sha256": index.binding.model_sha256,
            "index_sha256": index.binding.index_sha256,
            "split_manifest_sha256": index.binding.split_manifest_sha256,
            "class_map_sha256": manifest["class_map_sha256"],
            "dataset_manifest_sha256": sha256_hex(dataset_manifest),
            "validation_outputs_sha256": manifest["validation_outputs_sha256"],
            "validation_cases_sha256": manifest["validation_cases_sha256"],
        },
        "score_type": manifest["score_type"],
        "temperature": manifest["temperature"],
        "index": {
            "cases": len(index),
            "leaf_groups": len({row["leaf_group"] for row in index_rows}),
            "classes_without_cases": [
                name
                for class_id, name in enumerate(class_names)
                if class_id not in classes_with_cases
            ],
        },
        "criteria": {
            "min_accuracy": args.min_accuracy,
            "min_coverage": args.min_coverage,
            "accuracy_test": "lower bound of the group-aware 95% uncertainty interval (leaf groups as clusters)",
            "objective": "greatest coverage, then higher accuracy, then the stricter rule",
        },
        "grid": {
            "k": K,
            "min_agreement": MIN_AGREEMENT_GRID,
            "min_score": THRESHOLD_GRID,
            "min_similarity": THRESHOLD_GRID,
            "sweep_sha256": sha256_hex(sweep_bytes),
        },
        "classifier_only": summarize(np.ones(len(rows), dtype=bool), correct, groups),
        "selected": None if winner is None else points[winner],
        "limitations": LIMITATIONS,
    }
    files = {SWEEP_NAME: sweep_bytes}
    if winner is None:
        return {REPORT_NAME: to_json(report), **files}

    supported, point = masks[winner], points[winner]
    policy = {
        "schema_version": POLICY_SCHEMA_VERSION,
        "status": POLICY_CANDIDATE,
        "enabled": False,
        "review": None,
        "model_sha256": index.binding.model_sha256,
        "index_sha256": index.binding.index_sha256,
        "split_manifest_sha256": index.binding.split_manifest_sha256,
        "validation_evidence_sha256": None,  # the report's hash, set once the report is final
        "selection_split": "validation",
        "score_type": manifest["score_type"],
        "k": K,
        "min_agreement": point["min_agreement"],
        "min_score": point["min_score"],
        "min_similarity": point["min_similarity"],
    }
    outcomes = [weigh_evidence(item, policy) for item in evidence]
    if [all(passed for _, passed, _ in outcome) for outcome in outcomes] != supported.tolist():
        raise RuntimeError("The sweep and the reasoning engine disagree.")
    failures = Counter(rule for outcome in outcomes for rule, passed, _ in outcome if not passed)

    # The fair baseline: accept as many images, but rank them by the classifier's score alone.
    by_score = sorted(range(len(rows)), key=lambda i: (-evidence[i].score, rows[i]["case_id"]))
    top_scores = np.zeros(len(rows), dtype=bool)
    top_scores[by_score[: point["images"]]] = True

    report["classifier_only_at_same_coverage"] = summarize(top_scores, correct, groups)
    report["images_failing_rule"] = {rule: failures[rule] for rule, _, _ in outcomes[0]}
    report["per_class"] = per_class(rows, predicted, supported, groups, class_names)
    report_bytes = to_json(report)
    policy["validation_evidence_sha256"] = sha256_hex(report_bytes)
    return {REPORT_NAME: report_bytes, **files, CANDIDATE_NAME: to_json(policy)}


def _share(text: str) -> float:
    value = float(text)
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError("must lie between 0 and 1")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-accuracy", type=_share, required=True)
    parser.add_argument("--min-coverage", type=_share, required=True)
    parser.add_argument(
        "--split-manifest", type=Path, default=ROOT / "results/images/split_manifest.csv"
    )
    parser.add_argument(
        "--dataset-manifest", type=Path, default=ROOT / "data/plant_disease/manifest.json"
    )
    args = parser.parse_args(argv)

    existing = [
        name
        for name in (REPORT_NAME, SWEEP_NAME, CANDIDATE_NAME)
        if (args.output_dir / name).exists()
    ]
    if existing:
        print(f"Refusing to overwrite {', '.join(existing)}.", file=sys.stderr)
        return 2
    try:
        files = select_policy(args)
    except ValueError as exc:  # includes CaseIndexError
        print(f"Stopped: {exc}", file=sys.stderr)
        return 2
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (args.output_dir / name).write_bytes(data)
        print(f"{sha256_hex(data)}  {name}")
    print(json.loads(files[REPORT_NAME])["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
