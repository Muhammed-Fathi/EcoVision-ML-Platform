"""CP06 final held-out evaluator for the frozen EfficientNet-B0 artifacts.

This module is the *only* designed path to the sealed test partition. It is
deliberately separate from training/indexing code: ``rows_for_split``,
``PlantImageDataset`` and ``VerifiedImageDataset`` still refuse test rows
everywhere else. Access here requires a central authorization record
(:class:`HeldoutAuthorization`) binding the exact model, case-index,
validation-report and split-manifest hashes, plus the evaluator commit.
The evaluator never retrains, recalibrates, retunes thresholds, changes the
split, or rebuilds the case index; it applies the already-frozen validation
thresholds offline and writes append-only per-batch records that make a
CPU run resumable after interruption.

Importing this module does not import PyTorch. ``NeuralRuntime.load`` and
batch inference import it lazily, exactly as the runtime itself does.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image

from src.neural_knowledge.knowledge.reasoning import (
    POLICY_CANDIDATE,
    POLICY_SCHEMA_VERSION,
    measure_evidence,
    verify_validation_evidence,
    weigh_evidence,
)
from src.neural_knowledge.knowledge.retrieval import CaseIndex, CaseIndexError
from src.neural_knowledge.knowledge.uncertainty import summarize
from src.neural_knowledge.model.artifacts import ArtifactVerificationError, atomic_write_json
from src.neural_knowledge.model.data import (
    DataVerificationError,
    SplitRow,
    image_path,
    load_inventory,
    load_split_manifest,
    require_pinned_split_manifest,
)
from src.neural_knowledge.model.metrics import compute_metrics, summary_of, write_confusion_csv, write_per_class_csv
from src.neural_knowledge.model.spec import (
    EXPECTED_SPLIT_COUNTS,
    SPLIT_MANIFEST_PATH,
    canonical_json_bytes,
    case_id,
    git_blob_sha1,
    load_canonical_class_names,
    sha256_bytes,
    sha256_file,
)

SCHEMA_VERSION = "1.0"
EVALUATION_KIND = "cp06_final_heldout_evaluation"
AUTHORIZATION_SCOPE = "CP06_FINAL_HELDOUT_EVALUATION_ONLY"
HELDOUT_SPLIT = "test"

AUDIT_NAME = "artifact_audit.json"
PREDICTIONS_NAME = "heldout_predictions.jsonl"
STATE_NAME = "evaluation_state.json"
REPORT_NAME = "final_evaluation_report.json"
PER_CLASS_NAME = "per_class_metrics.csv"
CONFUSION_NAME = "confusion_matrix.csv"

_MAX_AUTHORIZATION_BYTES = 64 * 1024
_MAX_POLICY_BYTES = 1024 * 1024
_MAX_REPORT_BYTES = 4 * 1024 * 1024
_SHA256_CHARS = set("0123456789abcdef")

LIMITATIONS = (
    "Final held-out evaluation on PlantVillage laboratory photographs only; this is not "
    "field-performance evidence and makes no out-of-distribution claim.",
    "Thresholds are the frozen validation-selected policy thresholds. Applying them here "
    "is an offline evaluation only and does not activate the production policy.",
    "Accuracy bounds are group-aware uncertainty bounds with leaf groups as clusters, "
    "not formal confidence intervals for field performance. Some leaf groups are inferred "
    "from file names and may not be verified physical leaves.",
    "The classifier-only comparison at matched coverage ranks by the frozen predicted-class "
    "score alone (ties by case_id); it is a retrospective comparator, not a retuned policy.",
)


class HeldoutEvaluationError(RuntimeError):
    """The frozen artifacts, held-out data or resume state failed verification."""


class HeldoutAuthorizationError(HeldoutEvaluationError):
    """Central authorization is missing, malformed or bound to other artifacts."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise HeldoutEvaluationError(message)


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _SHA256_CHARS


def _read_bounded(path: Path, limit: int, label: str) -> bytes:
    path = Path(path)
    if not path.is_file():
        raise HeldoutEvaluationError(f"{label} file is missing: {path.name}")
    if path.stat().st_size > limit:
        raise HeldoutEvaluationError(f"{label} file is implausibly large: {path.name}")
    return path.read_bytes()


def _parse_json_object(data: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HeldoutEvaluationError(f"{label} is not valid UTF-8 JSON.") from exc
    if not isinstance(value, dict):
        raise HeldoutEvaluationError(f"{label} must be a JSON object.")
    return value


@dataclass(frozen=True)
class HeldoutAuthorization:
    """A central-review authorization record bound to exact artifact hashes."""

    authorized_by: str
    authorized_on: str
    model_sha256: str
    index_sha256: str
    validation_report_sha256: str
    split_manifest_sha256: str
    evaluator_commit: str | None
    result_zip_sha256: str | None
    file_sha256: str
    file_name: str

    def summary(self) -> dict[str, Any]:
        return {
            "scope": AUTHORIZATION_SCOPE,
            "status": "AUTHORIZED",
            "authorized_by": self.authorized_by,
            "authorized_on": self.authorized_on,
            "model_sha256": self.model_sha256,
            "index_sha256": self.index_sha256,
            "validation_report_sha256": self.validation_report_sha256,
            "split_manifest_sha256": self.split_manifest_sha256,
            "evaluator_commit": self.evaluator_commit,
            "result_zip_sha256": self.result_zip_sha256,
            "authorization_file": self.file_name,
            "authorization_file_sha256": self.file_sha256,
        }

    def require_bindings(
        self,
        *,
        model_sha256: str,
        index_sha256: str,
        validation_report_sha256: str,
        split_manifest_sha256: str,
    ) -> None:
        expected = {
            "model_sha256": (self.model_sha256, model_sha256),
            "index_sha256": (self.index_sha256, index_sha256),
            "validation_report_sha256": (self.validation_report_sha256, validation_report_sha256),
            "split_manifest_sha256": (self.split_manifest_sha256, split_manifest_sha256),
        }
        mismatched = [name for name, (recorded, actual) in expected.items() if recorded != actual]
        if mismatched:
            raise HeldoutAuthorizationError(
                "Central authorization is not bound to the supplied artifacts: " + ", ".join(mismatched) + "."
            )


_AUTHORIZATION_REQUIRED = {
    "schema_version",
    "status",
    "scope",
    "authorized_by",
    "authorized_on",
    "model_sha256",
    "index_sha256",
    "validation_report_sha256",
    "split_manifest_sha256",
}
_AUTHORIZATION_OPTIONAL = {"evaluator_commit", "result_zip_sha256"}


def load_heldout_authorization(
    path: str | Path,
    *,
    expected_evaluator_commit: str | None = None,
    require_evaluator_commit: bool = False,
) -> HeldoutAuthorization:
    """Load and validate a central authorization record. Fails closed."""
    path = Path(path)
    try:
        data = _read_bounded(path, _MAX_AUTHORIZATION_BYTES, "Central authorization")
    except HeldoutEvaluationError as exc:
        raise HeldoutAuthorizationError(str(exc)) from exc
    record = _parse_json_object(data, "Central authorization")
    fields = set(record)
    if not _AUTHORIZATION_REQUIRED <= fields or not fields <= (_AUTHORIZATION_REQUIRED | _AUTHORIZATION_OPTIONAL):
        raise HeldoutAuthorizationError(
            "Central authorization has missing or unexpected fields: "
            + ", ".join(sorted(fields ^ _AUTHORIZATION_REQUIRED))
            + "."
        )
    if record.get("schema_version") != SCHEMA_VERSION:
        raise HeldoutAuthorizationError("Central authorization has an unsupported schema_version.")
    if record.get("status") != "AUTHORIZED":
        raise HeldoutAuthorizationError("Central authorization status is not AUTHORIZED.")
    if record.get("scope") != AUTHORIZATION_SCOPE:
        raise HeldoutAuthorizationError(f"Central authorization scope is not {AUTHORIZATION_SCOPE!r}.")
    authorized_by = record.get("authorized_by")
    if not isinstance(authorized_by, str) or not authorized_by.strip():
        raise HeldoutAuthorizationError("Central authorization lacks an authorizing reviewer/role.")
    authorized_on = record.get("authorized_on")
    if not isinstance(authorized_on, str):
        raise HeldoutAuthorizationError("Central authorization lacks an authorization date.")
    try:
        parsed_date = datetime.strptime(authorized_on, "%Y-%m-%d").date()
    except ValueError as exc:
        raise HeldoutAuthorizationError("Central authorization date must be YYYY-MM-DD.") from exc
    if parsed_date.isoformat() != authorized_on:
        raise HeldoutAuthorizationError("Central authorization date must be YYYY-MM-DD.")
    hashes: dict[str, str] = {}
    for field in ("model_sha256", "index_sha256", "validation_report_sha256", "split_manifest_sha256"):
        value = record.get(field)
        if not _is_sha256(value):
            raise HeldoutAuthorizationError(f"Central authorization {field} is not a SHA-256 digest.")
        hashes[field] = str(value)
    evaluator_commit = record.get("evaluator_commit")
    if evaluator_commit is not None and not (
        isinstance(evaluator_commit, str)
        and len(evaluator_commit) == 40
        and set(evaluator_commit) <= _SHA256_CHARS
    ):
        raise HeldoutAuthorizationError("Central authorization evaluator_commit must be a full git SHA-1.")
    if require_evaluator_commit and evaluator_commit is None:
        raise HeldoutAuthorizationError("Central authorization does not bind the evaluator commit.")
    if expected_evaluator_commit is not None and evaluator_commit != expected_evaluator_commit:
        raise HeldoutAuthorizationError("Central authorization is bound to a different evaluator commit.")
    result_zip_sha256 = record.get("result_zip_sha256")
    if result_zip_sha256 is not None and not _is_sha256(result_zip_sha256):
        raise HeldoutAuthorizationError("Central authorization result_zip_sha256 is not a SHA-256 digest.")
    return HeldoutAuthorization(
        authorized_by=authorized_by.strip(),
        authorized_on=authorized_on,
        evaluator_commit=evaluator_commit,
        result_zip_sha256=str(result_zip_sha256) if result_zip_sha256 is not None else None,
        file_sha256=sha256_bytes(data),
        file_name=path.name,
        **hashes,
    )


@dataclass
class FrozenArtifactBundle:
    """Loaded runtime/index plus the parsed policy evidence and audit dict."""

    runtime: Any
    index: Any
    policy: dict[str, Any]
    policy_sha256: str
    validation_report: dict[str, Any]
    validation_report_sha256: str
    audit: dict[str, Any]


def validate_frozen_threshold_policy(
    policy: Mapping[str, Any],
    *,
    model_sha256: str,
    index_sha256: str,
    split_manifest_sha256: str,
    score_type: str,
) -> dict[str, Any]:
    """Validate frozen candidate thresholds without activating the policy."""
    if not isinstance(policy, Mapping):
        raise HeldoutEvaluationError("The decision policy is not a JSON object.")
    if policy.get("schema_version") != POLICY_SCHEMA_VERSION:
        raise HeldoutEvaluationError("The decision policy has an unsupported schema_version.")
    if policy.get("selection_split") != "validation":
        raise HeldoutEvaluationError("The decision policy was not selected on validation.")
    # CP06-R1: frozen-artifact evaluation is for the disabled candidate only.
    # A reviewed/enabled file would be a production activation decision, not
    # an offline evaluation input, and must never be smuggled through here.
    if policy.get("status") != POLICY_CANDIDATE or policy.get("enabled") is not False:
        raise HeldoutEvaluationError(
            "Frozen-artifact evaluation requires the disabled policy candidate "
            f"(status={POLICY_CANDIDATE!r}, enabled=false)."
        )
    if policy.get("review") not in (None, {}):
        raise HeldoutEvaluationError("Disabled policy candidate must not carry a central review record.")
    bindings = {
        "model_sha256": model_sha256,
        "index_sha256": index_sha256,
        "split_manifest_sha256": split_manifest_sha256,
    }
    mismatched = [field for field, expected in bindings.items() if policy.get(field) != expected]
    if mismatched:
        raise HeldoutEvaluationError("Policy bindings differ from the frozen artifacts: " + ", ".join(mismatched) + ".")
    if policy.get("score_type") != score_type:
        raise HeldoutEvaluationError("Policy score_type differs from the frozen model.")
    if not _is_sha256(policy.get("validation_evidence_sha256")):
        raise HeldoutEvaluationError("Policy validation_evidence_sha256 is not a SHA-256 digest.")
    k = policy.get("k")
    min_agreement = policy.get("min_agreement")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise HeldoutEvaluationError("Policy k must be a positive integer.")
    if isinstance(min_agreement, bool) or not isinstance(min_agreement, int) or not (k < 2 * min_agreement <= 2 * k):
        raise HeldoutEvaluationError("Policy min_agreement must be a strict majority of k.")
    thresholds: dict[str, Any] = {"k": k, "min_agreement": min_agreement}
    for field in ("min_score", "min_similarity"):
        value = policy.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise HeldoutEvaluationError(f"Policy {field} must be a finite number in [0, 1].")
        if not 0.0 <= float(value) <= 1.0:
            raise HeldoutEvaluationError(f"Policy {field} must lie in [0, 1].")
        thresholds[field] = float(value)
    return thresholds


def _split_summary(rows: Sequence[SplitRow], report: Mapping[str, Any] | None) -> dict[str, Any]:
    if report:
        return {
            "counts": dict(report.get("counts", {})),
            "eligible_images": report.get("eligible_images"),
            "images_in_inventory": report.get("images_in_inventory"),
            "groups_per_split": dict(report.get("groups_per_split", {})),
            "groups_crossing_splits": report.get("groups_crossing_splits"),
            "sequence_keys_crossing_splits": report.get("sequence_keys_crossing_splits"),
            "byte_duplicates_crossing_splits": report.get("byte_duplicates_crossing_splits"),
            "split_assignment_digest_sha256": report.get("split_assignment_digest_sha256"),
        }
    counts = Counter(row.split for row in rows)
    return {
        "counts": {split: int(counts.get(split, 0)) for split in ("train", "validation", "test")},
        "eligible_images": len(rows),
        "groups_per_split": {
            split: len({row.leaf_group for row in rows if row.split == split})
            for split in ("train", "validation", "test")
        },
    }


def load_and_audit_frozen_artifacts(
    *,
    artifact_dir: str | Path,
    index_dir: str | Path,
    policy_path: str | Path,
    validation_report_path: str | Path,
    split_manifest_path: str | Path = SPLIT_MANIFEST_PATH,
    dataset_manifest_path: str | Path | None = None,
    class_names: Sequence[str] | None = None,
    split_rows: Sequence[SplitRow] | None = None,
    inventory: Mapping[str, tuple[int, str]] | None = None,
    inventory_digest_sha256: str | None = None,
    dataset_source_revision: str | None = None,
    split_report: Mapping[str, Any] | None = None,
    authorization: HeldoutAuthorization | None = None,
    expected_model_sha256: str | None = None,
    expected_index_sha256: str | None = None,
    expected_validation_report_sha256: str | None = None,
    expected_training_source_revision: str | None = None,
    expected_evaluator_commit: str | None = None,
    result_zip_path: str | Path | None = None,
    expected_result_zip_sha256: str | None = None,
    allow_unqualified: bool = False,
    enforce_pinned_split_manifest: bool = False,
    require_complete_train_index: bool = True,
) -> FrozenArtifactBundle:
    """Load model+index fail-closed, verify policy evidence, and return an audit.

    This reads no held-out image bytes. It may parse split-manifest metadata
    (counts and inventory coverage) but never opens a test image.
    """
    artifact_dir = Path(artifact_dir)
    index_dir = Path(index_dir)
    split_manifest_path = Path(split_manifest_path)

    from src.neural_knowledge.model.runtime import NeuralRuntime

    try:
        runtime = NeuralRuntime.load(
            artifact_dir,
            device="cpu",
            allow_unqualified=allow_unqualified,
            split_manifest_path=split_manifest_path,
        )
    except ArtifactVerificationError as exc:
        raise HeldoutEvaluationError(f"Model artifact audit failed: {exc}") from exc

    metadata: dict[str, Any] = runtime.metadata
    model_sha256 = str(runtime.model_sha256)
    actual_split_sha256 = sha256_file(split_manifest_path)
    if enforce_pinned_split_manifest and require_pinned_split_manifest(split_manifest_path) != actual_split_sha256:
        raise HeldoutEvaluationError("Split manifest does not match the pinned contract bytes.")

    canonical_names = tuple(class_names) if class_names is not None else tuple(runtime.class_names)
    if tuple(runtime.class_names) != canonical_names:
        raise HeldoutEvaluationError("Model class order differs from the canonical class map.")

    rows: Sequence[SplitRow]
    if split_rows is not None:
        rows = list(split_rows)
    else:
        rows = load_split_manifest(canonical_names, split_manifest_path)

    inventory_entries: Mapping[str, tuple[int, str]]
    inventory_manifest: dict[str, Any] | None = None
    if inventory is not None:
        inventory_entries = inventory
    else:
        if dataset_manifest_path is None:
            raise HeldoutEvaluationError("A dataset inventory is required for the artifact audit.")
        try:
            inventory_entries, inventory_manifest = load_inventory(Path(dataset_manifest_path))
        except (DataVerificationError, OSError, ValueError) as exc:
            raise HeldoutEvaluationError(f"Dataset inventory audit failed: {exc}") from exc
        inventory_digest_sha256 = inventory_digest_sha256 or (
            inventory_manifest.get("integrity", {}).get("inventory_digest_sha256")
        )
        dataset_source_revision = dataset_source_revision or (
            inventory_manifest.get("acquisition", {}).get("source_revision")
        )

    # --- case index (train-only identity is enforced by CaseIndex.load) ---
    try:
        index = CaseIndex.load(index_dir, model_sha256, split_manifest_path)
    except CaseIndexError as exc:
        raise HeldoutEvaluationError(f"Case-index audit failed: {exc}") from exc
    if tuple(index.binding.class_names) != canonical_names:
        raise HeldoutEvaluationError("Case-index class order differs from the canonical class map.")
    index_manifest_path = index_dir / "case_index_manifest.json"
    index_manifest = _parse_json_object(_read_bounded(index_manifest_path, 1024 * 1024, "Case-index manifest"), "Case-index manifest")
    if require_complete_train_index and index_manifest.get("complete_train_split") is not True:
        raise HeldoutEvaluationError("Case index does not record complete_train_split=true.")
    index_rows = index.rows()
    index_hash_mismatches = sum(
        1
        for row in index_rows
        if row["relative_path"] not in inventory_entries
        or inventory_entries[row["relative_path"]][1] != row["image_sha256"]
    )
    if index_hash_mismatches:
        raise HeldoutEvaluationError(
            f"{index_hash_mismatches} indexed image hashes differ from the approved inventory."
        )
    # CP06-R1: a completeness marker is not membership proof. The verified
    # index must contain exactly the complete train split — no missing and
    # no extra cases — regardless of what its manifest claims.
    expected_train_paths = {row.relative_path for row in rows if row.split == "train"}
    indexed_paths = [str(row["relative_path"]) for row in index_rows]
    if set(indexed_paths) != expected_train_paths or len(indexed_paths) != len(expected_train_paths):
        missing = len(expected_train_paths - set(indexed_paths))
        extra = len(set(indexed_paths) - expected_train_paths)
        raise HeldoutEvaluationError(
            "Case-index membership is not the exact complete train split "
            f"(indexed={len(indexed_paths)}, train={len(expected_train_paths)}, missing={missing}, extra={extra})."
        )
    if index_manifest.get("rows") not in (None, len(index_rows)):
        raise HeldoutEvaluationError("Case-index manifest row count differs from the verified cases.")
    preprocessing_sha256 = sha256_bytes(canonical_json_bytes(metadata.get("preprocessing")))
    if index_manifest.get("preprocessing_sha256") not in (None, preprocessing_sha256):
        raise HeldoutEvaluationError("Case-index preprocessing binding differs from the frozen model.")
    if index_manifest.get("dataset_inventory_digest_sha256") not in (None, inventory_digest_sha256):
        raise HeldoutEvaluationError("Case-index inventory binding differs from the approved dataset inventory.")
    if index_manifest.get("model_run_kind") not in (None, metadata.get("run_kind")):
        raise HeldoutEvaluationError("Case-index run-kind binding differs from the frozen model.")

    # --- frozen policy candidate + exact validation evidence ---
    policy_bytes = _read_bounded(Path(policy_path), _MAX_POLICY_BYTES, "Decision policy")
    policy = _parse_json_object(policy_bytes, "Decision policy")
    policy_sha256 = sha256_bytes(policy_bytes)
    thresholds = validate_frozen_threshold_policy(
        policy,
        model_sha256=model_sha256,
        index_sha256=index.binding.index_sha256,
        split_manifest_sha256=actual_split_sha256,
        score_type=str(runtime.score_type),
    )
    report_bytes = _read_bounded(Path(validation_report_path), _MAX_REPORT_BYTES, "Validation report")
    report_sha256 = sha256_bytes(report_bytes)
    evidence_problem = verify_validation_evidence(policy, report_bytes)
    if evidence_problem is not None:
        raise HeldoutEvaluationError(f"Validation evidence audit failed: {evidence_problem}")
    validation_report = _parse_json_object(report_bytes, "Validation report")
    # CP06-R1: calibration is frozen metadata, not a free-floating report
    # field. The report that selected the thresholds must record exactly the
    # model artifact's score type and temperature (and class map, when bound).
    if validation_report.get("score_type") != runtime.score_type:
        raise HeldoutEvaluationError("Validation report score_type differs from the frozen model calibration.")
    report_temperature = validation_report.get("temperature")
    if (
        isinstance(report_temperature, bool)
        or not isinstance(report_temperature, (int, float))
        or not math.isfinite(float(report_temperature))
        or float(report_temperature) != float(runtime.temperature)
    ):
        raise HeldoutEvaluationError("Validation report temperature differs from the frozen model calibration.")
    report_inputs = validation_report.get("inputs") if isinstance(validation_report.get("inputs"), Mapping) else {}
    if report_inputs.get("class_map_sha256") not in (None, metadata.get("class_map_sha256")):
        raise HeldoutEvaluationError("Validation report class-map binding differs from the frozen model.")

    # --- expected identities / central authorization ---
    expected = {
        "model_sha256": expected_model_sha256,
        "index_sha256": expected_index_sha256,
        "validation_report_sha256": expected_validation_report_sha256,
    }
    actual_by_field = {
        "model_sha256": model_sha256,
        "index_sha256": index.binding.index_sha256,
        "validation_report_sha256": report_sha256,
    }
    mismatched_expected = [field for field, wanted in expected.items() if wanted is not None and wanted != actual_by_field[field]]
    if mismatched_expected:
        raise HeldoutEvaluationError("Artifact hashes differ from expected: " + ", ".join(mismatched_expected) + ".")
    if authorization is not None:
        authorization.require_bindings(
            model_sha256=model_sha256,
            index_sha256=index.binding.index_sha256,
            validation_report_sha256=report_sha256,
            split_manifest_sha256=actual_split_sha256,
        )
        if expected_evaluator_commit is not None and authorization.evaluator_commit != expected_evaluator_commit:
            raise HeldoutAuthorizationError("Central authorization is bound to a different evaluator commit.")

    result_zip: dict[str, Any] | None = None
    if result_zip_path is not None:
        result_zip = {
            "file": Path(result_zip_path).name,
            "sha256": sha256_file(Path(result_zip_path)),
            "size_bytes": Path(result_zip_path).stat().st_size,
        }
        if expected_result_zip_sha256 is not None and result_zip["sha256"] != expected_result_zip_sha256:
            raise HeldoutEvaluationError("Result ZIP SHA-256 differs from the expected identity.")
        if authorization is not None and authorization.result_zip_sha256 is not None and result_zip["sha256"] != authorization.result_zip_sha256:
            raise HeldoutAuthorizationError("Result ZIP SHA-256 differs from the central authorization binding.")
    elif expected_result_zip_sha256 is not None:
        raise HeldoutEvaluationError("An expected result ZIP hash was supplied without a result ZIP path.")
    elif authorization is not None and authorization.result_zip_sha256 is not None:
        raise HeldoutAuthorizationError("Central authorization binds a result ZIP but no result ZIP path was supplied.")

    # --- source provenance recorded in the frozen artifacts ---
    source_revision = metadata.get("source_revision")
    manifest_source_revision = None
    manifest_record: dict[str, Any] = {}
    manifest_path = artifact_dir / "artifact_manifest.json"
    if manifest_path.is_file():
        manifest_record = _parse_json_object(_read_bounded(manifest_path, 1024 * 1024, "Artifact manifest"), "Artifact manifest")
        manifest_source_revision = manifest_record.get("source_revision")
    if isinstance(source_revision, dict) and isinstance(manifest_source_revision, dict) and source_revision != manifest_source_revision:
        raise HeldoutEvaluationError("Model metadata and artifact manifest source revisions differ.")
    if not isinstance(source_revision, dict):
        source_revision = {}
    git_head = source_revision.get("git_head")
    if not allow_unqualified:
        if not isinstance(git_head, str) or not git_head.strip() or git_head == "unknown":
            raise HeldoutEvaluationError("Frozen model provenance does not record a known training source revision.")
        if source_revision.get("uncommitted_model_code") is True:
            raise HeldoutEvaluationError("Frozen model provenance records uncommitted model code.")
    if expected_training_source_revision is not None and git_head != expected_training_source_revision:
        raise HeldoutEvaluationError("Frozen model training source revision differs from the expected revision.")

    data_meta = metadata.get("data") if isinstance(metadata.get("data"), dict) else {}
    if inventory_digest_sha256 is not None and data_meta.get("inventory_digest_sha256") not in (None, inventory_digest_sha256):
        raise HeldoutEvaluationError("Model data provenance differs from the approved dataset inventory.")
    if dataset_source_revision is not None and data_meta.get("source_revision") not in (None, dataset_source_revision):
        raise HeldoutEvaluationError("Model data provenance differs from the approved dataset source revision.")
    # CP06-R1: the artifact manifest packaged in the verified result bundle
    # must bind the same calibration/class/preprocessing/data identities as
    # metadata.json — recomputed manifest hashes alone are not enough.
    manifest_bindings = {
        "model_sha256": model_sha256,
        "class_map_sha256": metadata.get("class_map_sha256"),
        "preprocessing_sha256": preprocessing_sha256,
        "split_manifest_sha256": actual_split_sha256,
        "dataset_inventory_digest_sha256": data_meta.get("inventory_digest_sha256"),
        "dataset_source_revision": data_meta.get("source_revision"),
    }
    manifest_mismatched = [
        field
        for field, expected_value in manifest_bindings.items()
        if manifest_record.get(field) is not None and manifest_record.get(field) != expected_value
    ]
    if manifest_mismatched:
        raise HeldoutEvaluationError(
            "Artifact manifest bindings differ from frozen metadata: " + ", ".join(manifest_mismatched) + "."
        )
    if manifest_record.get("weights_provenance") not in (None, metadata.get("weights_provenance")):
        raise HeldoutEvaluationError("Artifact manifest weight provenance differs from frozen metadata.")

    heldout_rows_meta = [row for row in rows if row.split == HELDOUT_SPLIT]
    missing_inventory = sum(1 for row in heldout_rows_meta if row.relative_path not in inventory_entries)
    if missing_inventory:
        raise HeldoutEvaluationError(f"{missing_inventory} held-out rows are missing from the approved inventory.")

    review = policy.get("review") if isinstance(policy.get("review"), Mapping) else {}
    production_activated = bool(
        policy.get("status") == "REVIEWED"
        and policy.get("enabled") is True
        and isinstance(review.get("reviewer"), str)
        and review.get("reviewer", "").strip()
        and isinstance(review.get("date"), str)
        and review.get("date", "").strip()
    )
    classes_with_cases = {int(row["class_id"]) for row in index_rows}
    audit: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "cp06_frozen_artifact_audit",
        "status": "PASS",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gate": {
            "mode": "AUTHORIZED" if authorization is not None else "AUDIT_ONLY_NOT_AUTHORIZED",
            "heldout_image_bytes_read": False,
            "policy_production_activated_by_evaluator": False,
        },
        "authorization": authorization.summary() if authorization is not None else None,
        "model": {
            "architecture": metadata.get("architecture"),
            "run_kind": metadata.get("run_kind"),
            "model_sha256": model_sha256,
            "checkpoint_sha256": metadata.get("checkpoint_sha256"),
            "artifact_manifest_sha256": sha256_file(manifest_path) if manifest_path.is_file() else None,
            "class_map_sha256": metadata.get("class_map_sha256"),
            "preprocessing_sha256": sha256_bytes(canonical_json_bytes(metadata.get("preprocessing"))),
            "score_type": runtime.score_type,
            "temperature": float(runtime.temperature),
            "weights_provenance": metadata.get("weights_provenance"),
            "recorded_validation": metadata.get("validation"),
            "data": data_meta,
        },
        "index": {
            "index_sha256": index.binding.index_sha256,
            "cases": len(index),
            "leaf_groups": len({row["leaf_group"] for row in index_rows}),
            "classes_without_cases": [
                name for class_id, name in enumerate(canonical_names) if class_id not in classes_with_cases
            ],
            "complete_train_split": index_manifest.get("complete_train_split"),
            "manifest_complete_train_split_claim": index_manifest.get("complete_train_split"),
            "exact_train_split_membership_verified": True,
            "expected_train_cases": len(expected_train_paths),
            "image_hashes_checked_against_inventory": len(index_rows),
        },
        "policy": {
            "file": Path(policy_path).name,
            "policy_sha256": policy_sha256,
            "status": policy.get("status"),
            "enabled": policy.get("enabled"),
            "production_activated": production_activated,
            "selection_split": policy.get("selection_split"),
            "score_type": policy.get("score_type"),
            "thresholds": thresholds,
        },
        "validation_report": {
            "file": Path(validation_report_path).name,
            "validation_report_sha256": report_sha256,
            "status": validation_report.get("status"),
            "partition": validation_report.get("partition"),
            "score_type": validation_report.get("score_type"),
            "temperature": validation_report.get("temperature"),
            "criteria": validation_report.get("criteria"),
            "selected": validation_report.get("selected"),
            "inputs": validation_report.get("inputs"),
        },
        "bindings": {
            "model_sha256": model_sha256,
            "index_sha256": index.binding.index_sha256,
            "validation_report_sha256": report_sha256,
            "policy_sha256": policy_sha256,
            "split_manifest_sha256": actual_split_sha256,
            "split_manifest_git_blob_sha1": git_blob_sha1(split_manifest_path.read_bytes()),
            "result_zip_sha256": (result_zip or {}).get("sha256"),
            "inventory_digest_sha256": inventory_digest_sha256,
            "dataset_source_revision": dataset_source_revision,
        },
        "split": _split_summary(rows, split_report),
        "source_provenance": {
            "training_source_revision": source_revision,
            "expected_training_source_revision": expected_training_source_revision,
        },
        "result_zip": result_zip,
    }
    return FrozenArtifactBundle(
        runtime=runtime,
        index=index,
        policy=policy,
        policy_sha256=policy_sha256,
        validation_report=validation_report,
        validation_report_sha256=report_sha256,
        audit=audit,
    )


def audit_frozen_artifacts(**kwargs: Any) -> dict[str, Any]:
    """Compatibility wrapper returning only the audit dict."""
    return load_and_audit_frozen_artifacts(**kwargs).audit


def select_authorized_heldout_rows(
    rows: Sequence[SplitRow],
    *,
    authorization: HeldoutAuthorization | None,
    split_manifest_sha256: str,
    expected_count: int = EXPECTED_SPLIT_COUNTS[HELDOUT_SPLIT],
) -> list[SplitRow]:
    """Return the fixed held-out rows only under a bound central authorization."""
    if authorization is None:
        raise HeldoutAuthorizationError(
            "Final held-out evaluation requires a central authorization record; refusing to select test rows."
        )
    if authorization.split_manifest_sha256 != split_manifest_sha256:
        raise HeldoutAuthorizationError("Central authorization is bound to a different split manifest.")
    selected = sorted((row for row in rows if row.split == HELDOUT_SPLIT), key=lambda row: row.relative_path)
    if len(selected) != expected_count:
        raise HeldoutEvaluationError(f"Held-out partition has {len(selected)} rows, expected {expected_count}.")
    if len({row.relative_path for row in selected}) != len(selected):
        raise HeldoutEvaluationError("Held-out partition contains duplicate relative paths.")
    return selected


def verify_heldout_image_bytes(
    rows: Sequence[SplitRow],
    inventory: Mapping[str, tuple[int, str]],
    color_root: str | Path,
    *,
    log: Callable[[str], None] = print,
    log_every: int = 1000,
) -> dict[str, Any]:
    """Hash every held-out image and compare size+SHA-256 with the inventory."""
    started = time.perf_counter()
    total_bytes = 0
    for number, row in enumerate(rows, start=1):
        if row.split != HELDOUT_SPLIT:
            raise HeldoutEvaluationError("Byte verification received a non-held-out row; refusing.")
        expected = inventory.get(row.relative_path)
        if expected is None:
            raise HeldoutEvaluationError(f"Held-out image is missing from the approved inventory: {row.relative_path}")
        expected_size, expected_sha256 = expected
        path = image_path(Path(color_root), row.relative_path)
        if not path.is_file():
            raise HeldoutEvaluationError(f"Held-out image file is missing: {row.relative_path}")
        if path.stat().st_size != int(expected_size):
            raise HeldoutEvaluationError(f"Held-out image size differs from the approved inventory: {row.relative_path}")
        if sha256_file(path) != expected_sha256:
            raise HeldoutEvaluationError(f"Held-out image bytes differ from the approved inventory: {row.relative_path}")
        total_bytes += int(expected_size)
        if log_every > 0 and (number == len(rows) or number % log_every == 0):
            log(f"held-out byte verification {number}/{len(rows)}")
    return {
        "images": len(rows),
        "bytes": total_bytes,
        "seconds": round(time.perf_counter() - started, 3),
    }


def _record_sort_key(record: Mapping[str, Any]) -> tuple[float, str, str]:
    return (-float(record["score"]), str(record["case_id"]), str(record["relative_path"]))


def summarize_evaluation_records(
    records: Sequence[Mapping[str, Any]],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Classifier, frozen-threshold and matched-coverage summaries from records."""
    if not records:
        raise HeldoutEvaluationError("No held-out evaluation records were supplied.")
    y_true = np.asarray([int(record["true_class_id"]) for record in records], dtype=np.int64)
    y_pred = np.asarray([int(record["predicted_class_id"]) for record in records], dtype=np.int64)
    correct = y_pred == y_true
    supported = np.asarray([bool(record["threshold_supported"]) for record in records], dtype=bool)
    groups = np.asarray([str(record["leaf_group"]) for record in records])

    classifier_metrics = compute_metrics(y_true, y_pred, class_names)
    frozen_policy = summarize(supported, correct, groups)
    classifier_all = summarize(np.ones(len(records), dtype=bool), correct, groups)

    matched = np.zeros(len(records), dtype=bool)
    accepted = int(supported.sum())
    if accepted:
        ranked_positions = sorted(range(len(records)), key=lambda i: _record_sort_key(records[i]))
        matched[ranked_positions[:accepted]] = True
    classifier_matched = summarize(matched, correct, groups)

    failures: Counter[str] = Counter()
    for record in records:
        failures.update(str(rule) for rule in record.get("failed_rules", []))

    per_class_policy: list[dict[str, Any]] = []
    for class_id, class_name in enumerate(class_names):
        of_class = y_true == class_id
        claimed = supported & (y_pred == class_id)
        per_class_policy.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "images": int(of_class.sum()),
                "leaf_groups": int(len(np.unique(groups[of_class]))) if of_class.any() else 0,
                "classifier_correct": int((of_class & correct).sum()),
                "classifier_accuracy": float(correct[of_class].mean()) if of_class.any() else None,
                "threshold_supported_images": int((of_class & supported).sum()),
                "threshold_abstentions": int((of_class & ~supported).sum()),
                "supported_as_this_class": int(claimed.sum()),
                "supported_as_this_class_and_right": int((claimed & of_class).sum()),
                "supported_coverage_within_class": float(supported[of_class].mean()) if of_class.any() else None,
                "supported_accuracy_within_class": (
                    float(correct[of_class & supported].mean()) if (of_class & supported).any() else None
                ),
            }
        )

    return {
        "classifier": summary_of(classifier_metrics),
        "classifier_per_class": classifier_metrics["per_class"],
        "confusion_matrix": classifier_metrics["confusion_matrix"],
        "classifier_only": classifier_all,
        "frozen_threshold_policy": {
            **frozen_policy,
            "abstentions": int((~supported).sum()),
            "abstention_rate": float((~supported).mean()),
        },
        "classifier_only_at_matched_coverage": {
            **classifier_matched,
            "matched_images": accepted,
            "ranking": "predicted-class score descending, then case_id, then relative_path",
        },
        "rule_failures": {rule: int(failures.get(rule, 0)) for rule in ("R7_ENOUGH_GROUPS", "R8_SCORE", "R9_AGREEMENT", "R10_SIMILARITY")},
        "per_class_policy": per_class_policy,
    }


def _heldout_rows_digest(rows: Sequence[SplitRow], inventory: Mapping[str, tuple[int, str]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(
            f"{row.relative_path}|{row.class_id}|{row.leaf_group}|{inventory[row.relative_path][1]}\n".encode("utf-8")
        )
    return digest.hexdigest()


def _read_existing_records(
    path: Path,
    rows: Sequence[SplitRow],
    inventory: Mapping[str, tuple[int, str]],
) -> tuple[list[dict[str, Any]], hashlib._Hash, bool, list[bytes]]:
    """Parse append-only records, truncating only a torn final line.

    A torn final line can only come from a crash mid-append before fsync of
    that batch completed; its records were never acknowledged in state.
    Any other corruption fails closed. Validated raw lines are returned so
    the caller can verify the state's acknowledged-prefix hash.
    """
    hasher = hashlib.sha256()
    if not path.is_file() or path.stat().st_size == 0:
        return [], hasher, False, []
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    records: list[dict[str, Any]] = []
    raw_lines: list[bytes] = []
    good_bytes = 0
    torn_at: int | None = None
    for position, raw_line in enumerate(lines):
        try:
            record = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if position == len(lines) - 1 and not data.endswith(b"\n"):
                torn_at = good_bytes
                break
            raise HeldoutEvaluationError("Held-out predictions file is corrupt; refusing to resume.") from exc
        if not isinstance(record, dict) or len(records) >= len(rows):
            raise HeldoutEvaluationError("Held-out predictions file has unexpected records; refusing to resume.")
        row = rows[len(records)]
        expected = {
            "row_index": len(records),
            "relative_path": row.relative_path,
            "case_id": case_id(row.relative_path),
            "leaf_group": row.leaf_group,
            "true_class_id": row.class_id,
            "true_class_name": row.class_name,
            "image_sha256": inventory[row.relative_path][1],
        }
        mismatched = [field for field, value in expected.items() if record.get(field) != value]
        if mismatched:
            raise HeldoutEvaluationError(
                "Held-out predictions do not match the authorized row order: " + ", ".join(mismatched) + "."
            )
        records.append(record)
        raw_lines.append(raw_line)
        hasher.update(raw_line)
        good_bytes += len(raw_line)
    if torn_at is not None:
        with path.open("r+b") as handle:
            handle.truncate(torn_at)
            handle.flush()
            os.fsync(handle.fileno())
        return records, hasher, False, raw_lines
    return records, hasher, bool(data and not data.endswith(b"\n")), raw_lines


def _load_batch_tensor(runtime: Any, batch_rows: Sequence[SplitRow], inventory: Mapping[str, tuple[int, str]], color_root: Path):
    import torch

    arrays = []
    for row in batch_rows:
        data = image_path(color_root, row.relative_path).read_bytes()
        if sha256_bytes(data) != inventory[row.relative_path][1]:
            raise HeldoutEvaluationError(f"Held-out image changed after byte verification: {row.relative_path}")
        with Image.open(io.BytesIO(data)) as handle:
            arrays.append(runtime.preprocessing.to_array(handle))
    return torch.from_numpy(np.stack(arrays, axis=0)).to(runtime.device)


def _write_per_class_policy_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    fieldnames = list(rows[0]) if rows else []
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate_final_heldout(
    bundle: FrozenArtifactBundle,
    *,
    split_rows: Sequence[SplitRow],
    inventory: Mapping[str, tuple[int, str]],
    inventory_digest_sha256: str | None,
    split_manifest_sha256: str,
    color_root: str | Path,
    authorization: HeldoutAuthorization | None,
    output_dir: str | Path,
    expected_heldout_count: int = EXPECTED_SPLIT_COUNTS[HELDOUT_SPLIT],
    batch_size: int = 32,
    resume: bool = True,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Evaluate the frozen model/policy on the authorized held-out partition.

    Order is deliberate: central authorization -> frozen-artifact audit
    bindings -> selection of exactly the fixed held-out rows -> verification
    of *every* held-out image byte against the approved inventory -> batched
    CPU/GPU-agnostic inference with append-only resumable records.
    """
    if authorization is None:
        raise HeldoutAuthorizationError(
            "Final held-out evaluation requires a central authorization record; refusing to select test rows."
        )
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    bindings = bundle.audit.get("bindings", {})
    authorization.require_bindings(
        model_sha256=str(bindings.get("model_sha256")),
        index_sha256=str(bindings.get("index_sha256")),
        validation_report_sha256=str(bindings.get("validation_report_sha256")),
        split_manifest_sha256=split_manifest_sha256,
    )
    if bindings.get("split_manifest_sha256") != split_manifest_sha256:
        raise HeldoutEvaluationError("Audit split binding differs from the supplied split manifest.")
    if inventory_digest_sha256 is not None and bindings.get("inventory_digest_sha256") not in (
        None,
        inventory_digest_sha256,
    ):
        raise HeldoutEvaluationError("Audit inventory binding differs from the supplied inventory.")

    rows = select_authorized_heldout_rows(
        split_rows,
        authorization=authorization,
        split_manifest_sha256=split_manifest_sha256,
        expected_count=expected_heldout_count,
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_dir / AUDIT_NAME, bundle.audit)

    started = time.perf_counter()
    byte_verification = verify_heldout_image_bytes(rows, inventory, Path(color_root), log=log)

    # CP06-R1: bind the verified owner result bundle identity into the
    # resume binding and final report (authorization pin preferred; the
    # audit-verified ZIP hash is the fallback when only --result-zip was
    # supplied without an authorization pin).
    verified_result_zip_sha256 = authorization.result_zip_sha256 or (
        (bundle.audit.get("result_zip") or {}).get("sha256")
    )
    binding = {
        "kind": EVALUATION_KIND,
        "schema_version": SCHEMA_VERSION,
        "authorization_file_sha256": authorization.file_sha256,
        "result_zip_sha256": verified_result_zip_sha256,
        "model_sha256": bindings.get("model_sha256"),
        "index_sha256": bindings.get("index_sha256"),
        "validation_report_sha256": bindings.get("validation_report_sha256"),
        "policy_sha256": bundle.policy_sha256,
        "split_manifest_sha256": split_manifest_sha256,
        "inventory_digest_sha256": inventory_digest_sha256,
        "heldout_count": len(rows),
        "heldout_rows_sha256": _heldout_rows_digest(rows, inventory),
        "score_type": bundle.runtime.score_type,
        "temperature": float(bundle.runtime.temperature),
        "thresholds": bundle.audit["policy"]["thresholds"],
    }
    binding_sha256 = sha256_bytes(canonical_json_bytes(binding))
    predictions_path = output_dir / PREDICTIONS_NAME
    state_path = output_dir / STATE_NAME

    records, records_hasher, needs_newline, raw_record_lines = _read_existing_records(predictions_path, rows, inventory)
    existing_state: dict[str, Any] | None = None
    if state_path.is_file():
        existing_state = _parse_json_object(_read_bounded(state_path, 1024 * 1024, "Evaluation state"), "Evaluation state")
        if existing_state.get("binding_sha256") != binding_sha256:
            raise HeldoutEvaluationError("Existing evaluation state is bound to different inputs; refusing to resume.")
        raw_completed = existing_state.get("completed_images")
        if isinstance(raw_completed, bool) or not isinstance(raw_completed, int) or raw_completed < 0:
            raise HeldoutEvaluationError("Evaluation state completed_images is invalid; refusing to resume.")
        state_completed = raw_completed
        if state_completed > len(records):
            raise HeldoutEvaluationError("Evaluation state is ahead of the predictions file; refusing to resume.")
        # CP06-R1: the stored predictions hash must prove the acknowledged
        # prefix byte-for-byte before any lagging-state adoption. A state
        # whose count and hash disagree (tampering or torn state write) is
        # internally inconsistent and must never resume.
        stored_predictions_sha256 = existing_state.get("predictions_sha256")
        if not _is_sha256(stored_predictions_sha256):
            raise HeldoutEvaluationError("Evaluation state predictions_sha256 is invalid; refusing to resume.")
        prefix_hasher = hashlib.sha256()
        for raw_line in raw_record_lines[:state_completed]:
            prefix_hasher.update(raw_line)
        if prefix_hasher.hexdigest() != stored_predictions_sha256:
            raise HeldoutEvaluationError(
                "Evaluation state predictions_sha256 does not match the acknowledged record prefix; "
                "refusing to resume."
            )
        if state_completed < len(records):
            # Crash after a batch append+fsync but before its state write: the
            # extra records are a validated prefix under the same binding, so
            # adopt them and rewrite state below via the normal batch loop.
            log(f"adopting {len(records) - state_completed} fsynced batches beyond last state write")
    elif records:
        raise HeldoutEvaluationError("Held-out predictions exist without evaluation state; refusing to resume.")
    if records and not resume:
        raise HeldoutEvaluationError("Existing held-out records were found and resume=False; refusing to overwrite.")

    def write_state(status: str) -> None:
        atomic_write_json(
            state_path,
            {
                "schema_version": SCHEMA_VERSION,
                "kind": "cp06_heldout_evaluation_state",
                "status": status,
                "binding": binding,
                "binding_sha256": binding_sha256,
                "completed_images": len(records),
                "total_images": len(rows),
                "predictions_file": PREDICTIONS_NAME,
                "predictions_sha256": records_hasher.hexdigest(),
            },
        )

    if records:
        log(f"resuming held-out evaluation at {len(records)}/{len(rows)}")
    thresholds_policy = bundle.policy
    k = int(bundle.audit["policy"]["thresholds"]["k"])

    import torch

    with predictions_path.open("ab") as sink:
        while len(records) < len(rows):
            batch_rows = rows[len(records) : len(records) + batch_size]
            tensor = _load_batch_tensor(bundle.runtime, batch_rows, inventory, Path(color_root))
            with torch.no_grad():
                logits, embeddings = bundle.runtime.forward_tensor(tensor)
                scores = bundle.runtime.scores(logits).detach().cpu().numpy()
                embeddings_np = embeddings.detach().cpu().numpy()
            batch_records: list[dict[str, Any]] = []
            for offset, row in enumerate(batch_rows):
                predicted = int(np.argmax(scores[offset]))
                score = float(scores[offset, predicted])
                prediction = {
                    "class_id": predicted,
                    "class_name": bundle.runtime.class_names[predicted],
                    "score": score,
                    "score_type": bundle.runtime.score_type,
                    "model_sha256": bundle.runtime.model_sha256,
                }
                retrieved = bundle.index.retrieve(embeddings_np[offset], k)
                evidence = measure_evidence(prediction, retrieved, k)
                outcomes = weigh_evidence(evidence, thresholds_policy)
                failed = [rule for rule, passed, _text in outcomes if not passed]
                batch_records.append(
                    {
                        "row_index": len(records) + offset,
                        "relative_path": row.relative_path,
                        "case_id": case_id(row.relative_path),
                        "leaf_group": row.leaf_group,
                        "true_class_id": row.class_id,
                        "true_class_name": row.class_name,
                        "predicted_class_id": predicted,
                        "predicted_class_name": bundle.runtime.class_names[predicted],
                        "score": score,
                        "correct": bool(predicted == row.class_id),
                        "groups_found": evidence.groups_found,
                        "groups_agreeing": evidence.groups_agreeing,
                        "best_agreeing_similarity": evidence.best_agreeing_similarity,
                        "threshold_supported": not failed,
                        "failed_rules": failed,
                        "image_sha256": inventory[row.relative_path][1],
                    }
                )
            payload = "".join(json.dumps(record, sort_keys=True, allow_nan=False) + "\n" for record in batch_records)
            data = payload.encode("utf-8")
            if needs_newline:
                data = b"\n" + data
                needs_newline = False
            sink.write(data)
            sink.flush()
            os.fsync(sink.fileno())
            records_hasher.update(data)
            records.extend(batch_records)
            write_state("COMPLETE" if len(records) == len(rows) else "IN_PROGRESS")
            log(f"held-out evaluation {len(records)}/{len(rows)}")

    if len(records) != len(rows):
        raise HeldoutEvaluationError("Held-out evaluation did not produce exactly one record per held-out image.")
    write_state("COMPLETE")

    metrics = summarize_evaluation_records(records, bundle.runtime.class_names)
    write_per_class_csv({"per_class": metrics["classifier_per_class"]}, output_dir / PER_CLASS_NAME)
    _write_per_class_policy_csv(metrics["per_class_policy"], output_dir / "per_class_policy.csv")
    write_confusion_csv(
        {"confusion_matrix": metrics["confusion_matrix"]}, bundle.runtime.class_names, output_dir / CONFUSION_NAME
    )

    output_files = {}
    for name in (AUDIT_NAME, PREDICTIONS_NAME, STATE_NAME, PER_CLASS_NAME, "per_class_policy.csv", CONFUSION_NAME):
        path = output_dir / name
        output_files[name] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": EVALUATION_KIND,
        "status": "COMPLETED",
        "partition": HELDOUT_SPLIT,
        "heldout_count": len(rows),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "authorization": authorization.summary(),
        "audit_status": bundle.audit.get("status"),
        "inputs": {
            "model_sha256": bindings.get("model_sha256"),
            "index_sha256": bindings.get("index_sha256"),
            "validation_report_sha256": bindings.get("validation_report_sha256"),
            "policy_sha256": bundle.policy_sha256,
            "policy_status": bundle.policy.get("status"),
            "policy_enabled": bundle.policy.get("enabled"),
            "production_policy_activated": False,
            "split_manifest_sha256": split_manifest_sha256,
            "split_manifest_git_blob_sha1": bindings.get("split_manifest_git_blob_sha1"),
            "result_zip_sha256": verified_result_zip_sha256,
            "inventory_digest_sha256": inventory_digest_sha256,
            "dataset_source_revision": bindings.get("dataset_source_revision"),
            "training_source_revision": bundle.audit.get("source_provenance", {}).get("training_source_revision"),
            "score_type": bundle.runtime.score_type,
            "temperature": float(bundle.runtime.temperature),
            "thresholds": bundle.audit["policy"]["thresholds"],
            "validation_criteria": bundle.validation_report.get("criteria"),
        },
        "byte_verification": byte_verification,
        "classifier": metrics["classifier"],
        "classifier_per_class_file": PER_CLASS_NAME,
        "confusion_matrix_file": CONFUSION_NAME,
        "per_class_policy_file": "per_class_policy.csv",
        "classifier_only": metrics["classifier_only"],
        "frozen_threshold_policy": metrics["frozen_threshold_policy"],
        "classifier_only_at_matched_coverage": metrics["classifier_only_at_matched_coverage"],
        "rule_failures": metrics["rule_failures"],
        "per_class_policy": metrics["per_class_policy"],
        "timing": {"invocation_seconds": round(time.perf_counter() - started, 3)},
        "output_files": output_files,
        "limitations": list(LIMITATIONS),
    }
    atomic_write_json(output_dir / REPORT_NAME, report)
    return report
