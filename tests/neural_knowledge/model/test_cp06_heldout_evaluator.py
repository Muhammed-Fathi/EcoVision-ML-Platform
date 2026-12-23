"""CP06 evaluator tests on SYNTHETIC fixtures only.

The mini dataset and randomly initialised artifact are test plumbing, never
production evidence. These tests prove the central gate, artifact-binding
audit, held-out byte verification, resumable records and metric summaries;
they do not execute the owner's real final evaluation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tests.neural_knowledge.model.conftest import export_random_artifact

from scripts.neural_knowledge import evaluate_final_heldout as evaluator_cli
from src.neural_knowledge.evaluation import heldout as heldout_module
from src.neural_knowledge.evaluation.heldout import (
    HeldoutAuthorizationError,
    HeldoutEvaluationError,
    evaluate_final_heldout,
    load_and_audit_frozen_artifacts,
    load_heldout_authorization,
    select_authorized_heldout_rows,
    summarize_evaluation_records,
    verify_heldout_image_bytes,
)
from src.neural_knowledge.knowledge.retrieval import CaseIndex
from src.neural_knowledge.model.cases import export_case_index
from src.neural_knowledge.model.data import rows_for_split, verify_split
from src.neural_knowledge.model.preprocessing import PreprocessSpec
from src.neural_knowledge.model.runtime import NeuralRuntime
from src.neural_knowledge.model.torch_data import VerifiedImageDataset

MINI_COUNTS = {"train": 76, "validation": 38, "test": 38}
MINI_INVENTORY_DIGEST = hashlib.sha256(b"mini").hexdigest()
EVALUATOR_COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _quiet(_message: str) -> None:
    return None


def _authorization_record(model_sha256: str, index_sha256: str, report_sha256: str, split_sha256: str) -> dict:
    return {
        "schema_version": "1.0",
        "status": "AUTHORIZED",
        "scope": "CP06_FINAL_HELDOUT_EVALUATION_ONLY",
        "authorized_by": "CP06 synthetic test",
        "authorized_on": "2026-12-22",
        "model_sha256": model_sha256,
        "index_sha256": index_sha256,
        "validation_report_sha256": report_sha256,
        "split_manifest_sha256": split_sha256,
        "evaluator_commit": EVALUATOR_COMMIT,
    }


def _synthetic_inputs(tmp_path, mini_dataset, *, run_kind: str = "full"):
    artifact_dir = tmp_path / f"artifact_{run_kind}"
    export_random_artifact(artifact_dir, mini_dataset, run_kind=run_kind)
    runtime = NeuralRuntime.load(
        artifact_dir, split_manifest_path=mini_dataset.split_manifest, allow_unqualified=True
    )
    index_dir = tmp_path / f"index_{run_kind}"
    export_case_index(
        runtime,
        split_rows=mini_dataset.rows,
        inventory=mini_dataset.inventory,
        color_root=mini_dataset.color_root,
        output_dir=index_dir,
        num_workers=0,
        split_manifest_path=mini_dataset.split_manifest,
        log=_quiet,
    )
    index = CaseIndex.load(index_dir, runtime.model_sha256, mini_dataset.split_manifest)
    report = {
        "schema_version": "1.0",
        "status": "CANDIDATE_SELECTED",
        "partition": "validation",
        "inputs": {
            "model_sha256": index.binding.model_sha256,
            "index_sha256": index.binding.index_sha256,
            "split_manifest_sha256": index.binding.split_manifest_sha256,
        },
        "score_type": runtime.score_type,
        "temperature": runtime.temperature,
        "grid": {"k": 5},
        "criteria": {"min_accuracy": 0.9, "min_coverage": 0.5},
        "selected": {
            "min_agreement": 3,
            "min_score": 0.0,
            "min_similarity": 0.0,
            "accuracy_low95": 0.95,
            "coverage": 0.99,
        },
    }
    report_bytes = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
    report_path = tmp_path / f"validation_report_{run_kind}.json"
    report_path.write_bytes(report_bytes)
    policy = {
        "schema_version": "1.0",
        "status": "CANDIDATE_PENDING_CENTRAL_REVIEW",
        "enabled": False,
        "review": None,
        "model_sha256": index.binding.model_sha256,
        "index_sha256": index.binding.index_sha256,
        "split_manifest_sha256": index.binding.split_manifest_sha256,
        "validation_evidence_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "selection_split": "validation",
        "score_type": runtime.score_type,
        "k": 5,
        "min_agreement": 3,
        "min_score": 0.0,
        "min_similarity": 0.0,
    }
    policy_path = tmp_path / f"policy_candidate_{run_kind}.json"
    policy_path.write_text(json.dumps(policy, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    auth_path = tmp_path / f"authorization_{run_kind}.json"
    auth_path.write_text(
        json.dumps(
            _authorization_record(
                runtime.model_sha256,
                index.binding.index_sha256,
                hashlib.sha256(report_bytes).hexdigest(),
                mini_dataset.split_sha256,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    split_report = verify_split(
        mini_dataset.rows, mini_dataset.class_names, mini_dataset.inventory, expected_counts=MINI_COUNTS
    )
    return {
        "artifact_dir": artifact_dir,
        "index_dir": index_dir,
        "policy_path": policy_path,
        "report_path": report_path,
        "auth_path": auth_path,
        "split_report": split_report,
        "runtime": runtime,
    }


def _load_bundle(mini_dataset, inputs, *, authorization=None, **overrides):
    kwargs = {
        "artifact_dir": inputs["artifact_dir"],
        "index_dir": inputs["index_dir"],
        "policy_path": inputs["policy_path"],
        "validation_report_path": inputs["report_path"],
        "split_manifest_path": mini_dataset.split_manifest,
        "class_names": mini_dataset.class_names,
        "split_rows": mini_dataset.rows,
        "inventory": mini_dataset.inventory,
        "inventory_digest_sha256": MINI_INVENTORY_DIGEST,
        "split_report": inputs["split_report"],
        "authorization": authorization,
    }
    kwargs.update(overrides)
    return load_and_audit_frozen_artifacts(**kwargs)


def _evaluate_kwargs(mini_dataset, inputs, authorization, output_dir):
    return {
        "split_rows": mini_dataset.rows,
        "inventory": mini_dataset.inventory,
        "inventory_digest_sha256": MINI_INVENTORY_DIGEST,
        "split_manifest_sha256": mini_dataset.split_sha256,
        "color_root": mini_dataset.color_root,
        "authorization": authorization,
        "output_dir": output_dir,
        "expected_heldout_count": MINI_COUNTS["test"],
        "batch_size": 8,
        "log": _quiet,
    }


def test_authorization_loader_is_fail_closed(tmp_path):
    good = _authorization_record("a" * 64, "b" * 64, "c" * 64, "d" * 64)
    path = tmp_path / "auth.json"
    path.write_text(json.dumps(good))
    loaded = load_heldout_authorization(path, expected_evaluator_commit=EVALUATOR_COMMIT, require_evaluator_commit=True)
    assert loaded.model_sha256 == "a" * 64

    for changes in (
        {"status": "CANDIDATE_PENDING_CENTRAL_REVIEW"},
        {"scope": "TRAINING"},
        {"authorized_on": "22/12/2026"},
        {"model_sha256": "xyz"},
        {"evaluator_commit": "f" * 40},
        {"unexpected": True},
    ):
        bad = {**good, **changes}
        path.write_text(json.dumps(bad))
        with pytest.raises(HeldoutAuthorizationError):
            load_heldout_authorization(path, expected_evaluator_commit=EVALUATOR_COMMIT, require_evaluator_commit=True)


def test_heldout_selection_requires_authorization(mini_dataset):
    with pytest.raises(HeldoutAuthorizationError):
        select_authorized_heldout_rows(
            mini_dataset.rows,
            authorization=None,
            split_manifest_sha256=mini_dataset.split_sha256,
            expected_count=MINI_COUNTS["test"],
        )
    # The pre-existing seal is unchanged outside the dedicated evaluator.
    with pytest.raises(Exception):
        rows_for_split(mini_dataset.rows, "test")
    test_rows = [row for row in mini_dataset.rows if row.split == "test"]
    with pytest.raises(PermissionError):
        VerifiedImageDataset(test_rows, mini_dataset.color_root, PreprocessSpec(), mini_dataset.inventory)


def test_byte_verification_detects_inventory_mismatch(mini_dataset):
    test_rows = sorted(
        (row for row in mini_dataset.rows if row.split == "test"), key=lambda row: row.relative_path
    )
    result = verify_heldout_image_bytes(test_rows, mini_dataset.inventory, mini_dataset.color_root, log=_quiet)
    assert result["images"] == MINI_COUNTS["test"]
    damaged = dict(mini_dataset.inventory)
    first = test_rows[0]
    damaged[first.relative_path] = (damaged[first.relative_path][0], "0" * 64)
    with pytest.raises(HeldoutEvaluationError, match="bytes differ"):
        verify_heldout_image_bytes(test_rows, damaged, mini_dataset.color_root, log=_quiet)


def test_matched_coverage_summary_uses_score_ranking(class_names):
    records = []
    for index in range(4):
        records.append(
            {
                "relative_path": f"{class_names[index % 2]}/synthetic {index}.jpg",
                "case_id": f"{index:064x}",
                "leaf_group": f"g{index // 2}",
                "true_class_id": index % 2,
                "predicted_class_id": index % 2,
                "score": 0.9 - index * 0.1,
                "threshold_supported": index < 3,
                "failed_rules": [] if index < 3 else ["R8_SCORE"],
            }
        )
    summary = summarize_evaluation_records(records, class_names)
    assert summary["frozen_threshold_policy"]["coverage"] == 0.75
    assert summary["frozen_threshold_policy"]["abstentions"] == 1
    assert summary["classifier_only_at_matched_coverage"]["matched_images"] == 3
    assert summary["classifier_only_at_matched_coverage"]["accuracy"] == 1.0
    assert summary["rule_failures"]["R8_SCORE"] == 1


def test_synthetic_final_evaluation_and_resume(tmp_path, mini_dataset):
    inputs = _synthetic_inputs(tmp_path, mini_dataset)
    authorization = load_heldout_authorization(
        inputs["auth_path"], expected_evaluator_commit=EVALUATOR_COMMIT, require_evaluator_commit=True
    )
    bundle = _load_bundle(mini_dataset, inputs, authorization=authorization)
    assert bundle.audit["gate"]["heldout_image_bytes_read"] is False
    assert bundle.audit["policy"]["production_activated"] is False

    output_dir = tmp_path / "final_eval"
    report = evaluate_final_heldout(bundle, **_evaluate_kwargs(mini_dataset, inputs, authorization, output_dir))
    assert report["status"] == "COMPLETED"
    assert report["partition"] == "test" and report["heldout_count"] == MINI_COUNTS["test"]
    assert report["classifier"]["n"] == MINI_COUNTS["test"]
    supported = report["frozen_threshold_policy"]["images"]
    assert report["frozen_threshold_policy"]["abstentions"] == MINI_COUNTS["test"] - supported
    assert report["classifier_only_at_matched_coverage"]["matched_images"] == supported
    for name in ("artifact_audit.json", "heldout_predictions.jsonl", "evaluation_state.json", "final_evaluation_report.json", "per_class_metrics.csv", "per_class_policy.csv", "confusion_matrix.csv"):
        assert (output_dir / name).is_file(), name
    lines = (output_dir / "heldout_predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == MINI_COUNTS["test"]
    assert report["output_files"]["heldout_predictions.jsonl"]["sha256"] == hashlib.sha256(
        (output_dir / "heldout_predictions.jsonl").read_bytes()
    ).hexdigest()

    # A torn final append (crash mid-batch) is truncated, never silently reused;
    # the completed prefix then regenerates the same counts.
    with (output_dir / "heldout_predictions.jsonl").open("ab") as handle:
        handle.write(b'{"row_index": 38, "relative_path": "tor')
    resumed = evaluate_final_heldout(bundle, **_evaluate_kwargs(mini_dataset, inputs, authorization, output_dir))
    assert resumed["heldout_count"] == report["heldout_count"]
    assert len((output_dir / "heldout_predictions.jsonl").read_text(encoding="utf-8").splitlines()) == MINI_COUNTS["test"]

    # Crash after batch fsync but before the state write: state lags records,
    # yet the validated prefix under the same binding is adopted safely.
    state_path = output_dir / "evaluation_state.json"
    lagging_state = json.loads(state_path.read_text(encoding="utf-8"))
    lagging_state["completed_images"] = 10
    # A genuine crash after batch fsync rewrites neither field: the stored
    # hash is the hash of exactly the acknowledged 10-record prefix.
    acknowledged = (output_dir / "heldout_predictions.jsonl").read_bytes().splitlines(keepends=True)[:10]
    lagging_state["predictions_sha256"] = hashlib.sha256(b"".join(acknowledged)).hexdigest()
    state_path.write_text(json.dumps(lagging_state, indent=2) + "\n", encoding="utf-8")
    resumed = evaluate_final_heldout(bundle, **_evaluate_kwargs(mini_dataset, inputs, authorization, output_dir))
    assert resumed["heldout_count"] == report["heldout_count"]

    # A differently-bound authorization record cannot reuse the resume state.
    other_record = _authorization_record(
        authorization.model_sha256,
        authorization.index_sha256,
        authorization.validation_report_sha256,
        authorization.split_manifest_sha256,
    )
    other_record["authorized_by"] = "Different synthetic reviewer"
    other_path = tmp_path / "authorization_other.json"
    other_path.write_text(json.dumps(other_record))
    other_authorization = load_heldout_authorization(other_path)
    with pytest.raises(HeldoutEvaluationError, match="bound to different inputs"):
        evaluate_final_heldout(bundle, **_evaluate_kwargs(mini_dataset, inputs, other_authorization, output_dir))


def test_audit_rejects_smoke_artifact_and_tampered_report(tmp_path, mini_dataset):
    smoke_inputs = _synthetic_inputs(tmp_path, mini_dataset, run_kind="smoke")
    with pytest.raises(HeldoutEvaluationError, match="fully trained"):
        _load_bundle(mini_dataset, smoke_inputs)

    inputs = _synthetic_inputs(tmp_path, mini_dataset)
    tampered = tmp_path / "tampered_report.json"
    tampered.write_bytes(inputs["report_path"].read_bytes().replace(b"0.99", b"0.98"))
    with pytest.raises(HeldoutEvaluationError, match="Validation evidence"):
        _load_bundle(mini_dataset, inputs, validation_report_path=tampered)


def test_evaluate_without_authorization_is_refused_before_output(tmp_path, mini_dataset):
    inputs = _synthetic_inputs(tmp_path, mini_dataset)
    bundle = _load_bundle(mini_dataset, inputs)
    output_dir = tmp_path / "must_not_be_created"
    with pytest.raises(HeldoutAuthorizationError):
        evaluate_final_heldout(bundle, **_evaluate_kwargs(mini_dataset, inputs, None, output_dir))
    assert not output_dir.exists()


def test_cli_evaluate_requires_authorization_file(tmp_path, capsys):
    result = evaluator_cli.main(
        [
            "--artifact-dir", str(tmp_path / "artifact"),
            "--index-dir", str(tmp_path / "index"),
            "--policy-path", str(tmp_path / "policy_candidate.json"),
            "--validation-report", str(tmp_path / "validation_report.json"),
            "--output-dir", str(tmp_path / "out"),
            "--evaluate-heldout",
        ]
    )
    assert result == 2
    assert "authorization" in capsys.readouterr().err.lower()
    assert not (tmp_path / "out").exists()


def _policy_variant(tmp_path, inputs, **changes):
    policy = json.loads(inputs["policy_path"].read_text(encoding="utf-8"))
    policy.update(changes)
    path = tmp_path / "policy_variant.json"
    path.write_text(json.dumps(policy, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def test_audit_rejects_enabled_or_reviewed_policy_candidate(tmp_path, mini_dataset):
    inputs = _synthetic_inputs(tmp_path, mini_dataset)
    for changes in (
        {"enabled": True},
        {"status": "REVIEWED", "enabled": True, "review": {"reviewer": "Synthetic", "date": "2026-12-22"}},
        {"status": "REVIEWED", "enabled": False, "review": None},
    ):
        variant = _policy_variant(tmp_path, inputs, **changes)
        with pytest.raises(HeldoutEvaluationError, match="disabled policy candidate"):
            _load_bundle(mini_dataset, inputs, policy_path=variant)


def test_audit_rejects_index_missing_a_train_case(tmp_path, mini_dataset):
    inputs = _synthetic_inputs(tmp_path, mini_dataset)
    dropped = next(row for row in mini_dataset.rows if row.split == "train")
    incomplete_rows = [row for row in mini_dataset.rows if row is not dropped]
    index_dir = tmp_path / "index_missing_one_train"
    export_case_index(
        inputs["runtime"],
        split_rows=incomplete_rows,
        inventory=mini_dataset.inventory,
        color_root=mini_dataset.color_root,
        output_dir=index_dir,
        num_workers=0,
        split_manifest_path=mini_dataset.split_manifest,
        log=_quiet,
    )
    # The exporter truthfully records complete_train_split for the rows it
    # was given; only exact membership against the full split exposes the gap.
    with pytest.raises(HeldoutEvaluationError, match="exact complete train split"):
        _load_bundle(mini_dataset, inputs, index_dir=index_dir)


def test_audit_rejects_report_temperature_mismatch(tmp_path, mini_dataset):
    inputs = _synthetic_inputs(tmp_path, mini_dataset)
    report = json.loads(inputs["report_path"].read_text(encoding="utf-8"))
    report["temperature"] = float(report["temperature"]) + 0.25
    report_bytes = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
    tampered_report = tmp_path / "validation_report_temperature.json"
    tampered_report.write_bytes(report_bytes)
    policy = _policy_variant(
        tmp_path,
        inputs,
        validation_evidence_sha256=hashlib.sha256(report_bytes).hexdigest(),
    )
    with pytest.raises(HeldoutEvaluationError, match="temperature differs"):
        _load_bundle(mini_dataset, inputs, policy_path=policy, validation_report_path=tampered_report)


def _authorization_with_result_zip(tmp_path, inputs, result_zip_sha256):
    base = load_heldout_authorization(inputs["auth_path"])
    record = _authorization_record(
        base.model_sha256, base.index_sha256, base.validation_report_sha256, base.split_manifest_sha256
    )
    if result_zip_sha256 is not None:
        record["result_zip_sha256"] = result_zip_sha256
    path = tmp_path / "authorization_result_zip.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return load_heldout_authorization(path)


def test_result_zip_identity_is_bound_through_authorization_audit_and_report(tmp_path, mini_dataset):
    inputs = _synthetic_inputs(tmp_path, mini_dataset)
    owner_zip = tmp_path / "owner_result_bundle.zip"
    owner_zip.write_bytes(b"synthetic owner result bundle bytes")
    owner_zip_sha256 = hashlib.sha256(owner_zip.read_bytes()).hexdigest()

    malformed = _authorization_record("a" * 64, "b" * 64, "c" * 64, "d" * 64)
    malformed["result_zip_sha256"] = "not-a-sha256"
    bad_path = tmp_path / "authorization_bad_zip.json"
    bad_path.write_text(json.dumps(malformed))
    with pytest.raises(HeldoutAuthorizationError, match="result_zip_sha256"):
        load_heldout_authorization(bad_path)

    wrong_pin = _authorization_with_result_zip(tmp_path, inputs, hashlib.sha256(b"different bundle").hexdigest())
    with pytest.raises(HeldoutAuthorizationError, match="Result ZIP"):
        _load_bundle(mini_dataset, inputs, authorization=wrong_pin, result_zip_path=owner_zip)

    right_pin = _authorization_with_result_zip(tmp_path, inputs, owner_zip_sha256)
    with pytest.raises(HeldoutAuthorizationError, match="no result ZIP path"):
        _load_bundle(mini_dataset, inputs, authorization=right_pin)

    bundle = _load_bundle(mini_dataset, inputs, authorization=right_pin, result_zip_path=owner_zip)
    assert bundle.audit["result_zip"]["sha256"] == owner_zip_sha256
    assert bundle.audit["bindings"]["result_zip_sha256"] == owner_zip_sha256
    output_dir = tmp_path / "final_eval_zip"
    report = evaluate_final_heldout(bundle, **_evaluate_kwargs(mini_dataset, inputs, right_pin, output_dir))
    assert report["inputs"]["result_zip_sha256"] == owner_zip_sha256
    state = json.loads((output_dir / "evaluation_state.json").read_text(encoding="utf-8"))
    assert state["binding"]["result_zip_sha256"] == owner_zip_sha256


def _completed_synthetic_evaluation(tmp_path, mini_dataset, name="final_eval_resume"):
    inputs = _synthetic_inputs(tmp_path, mini_dataset)
    authorization = load_heldout_authorization(
        inputs["auth_path"], expected_evaluator_commit=EVALUATOR_COMMIT, require_evaluator_commit=True
    )
    bundle = _load_bundle(mini_dataset, inputs, authorization=authorization)
    output_dir = tmp_path / name
    evaluate_final_heldout(bundle, **_evaluate_kwargs(mini_dataset, inputs, authorization, output_dir))
    return inputs, authorization, bundle, output_dir


def test_resume_rejects_tampered_acknowledged_prefix(tmp_path, mini_dataset):
    inputs, authorization, bundle, output_dir = _completed_synthetic_evaluation(tmp_path, mini_dataset)
    predictions_path = output_dir / "heldout_predictions.jsonl"
    lines = predictions_path.read_bytes().splitlines(keepends=True)
    first = json.loads(lines[0])
    first["score"] = 0.5 if first["score"] != 0.5 else 0.25
    lines[0] = (json.dumps(first, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    predictions_path.write_bytes(b"".join(lines))
    with pytest.raises(HeldoutEvaluationError, match="predictions_sha256"):
        evaluate_final_heldout(bundle, **_evaluate_kwargs(mini_dataset, inputs, authorization, output_dir))


def test_resume_rejects_inconsistent_lagging_state_hash(tmp_path, mini_dataset):
    inputs, authorization, bundle, output_dir = _completed_synthetic_evaluation(tmp_path, mini_dataset)
    state_path = output_dir / "evaluation_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["completed_images"] = 10  # hash still covers all records: inconsistent state
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(HeldoutEvaluationError, match="predictions_sha256"):
        evaluate_final_heldout(bundle, **_evaluate_kwargs(mini_dataset, inputs, authorization, output_dir))


def test_resume_after_torn_append_beyond_acknowledged_prefix(tmp_path, mini_dataset):
    inputs, authorization, bundle, output_dir = _completed_synthetic_evaluation(tmp_path, mini_dataset)
    predictions_path = output_dir / "heldout_predictions.jsonl"
    lines = predictions_path.read_bytes().splitlines(keepends=True)
    acknowledged = lines[:-1]
    predictions_path.write_bytes(b"".join(acknowledged) + lines[-1][:12])
    state_path = output_dir / "evaluation_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["completed_images"] = len(acknowledged)
    state["predictions_sha256"] = hashlib.sha256(b"".join(acknowledged)).hexdigest()
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    report = evaluate_final_heldout(bundle, **_evaluate_kwargs(mini_dataset, inputs, authorization, output_dir))
    assert report["status"] == "COMPLETED"
    resumed_lines = predictions_path.read_text(encoding="utf-8").splitlines()
    assert len(resumed_lines) == MINI_COUNTS["test"]
    json.loads(resumed_lines[-1])


def _stub_cli_contract(monkeypatch, mini_dataset, inputs):
    data_report = {
        **inputs["split_report"],
        "inventory_digest_sha256": MINI_INVENTORY_DIGEST,
        "source_revision": None,
    }
    monkeypatch.setattr(evaluator_cli, "load_canonical_class_names", lambda: mini_dataset.class_names)
    monkeypatch.setattr(
        evaluator_cli,
        "verify_contract_data",
        lambda _names: (mini_dataset.rows, mini_dataset.inventory, data_report),
    )


def _cli_argv(inputs, output_dir, split_manifest, *extra):
    return [
        "--artifact-dir", str(inputs["artifact_dir"]),
        "--index-dir", str(inputs["index_dir"]),
        "--policy-path", str(inputs["policy_path"]),
        "--validation-report", str(inputs["report_path"]),
        "--output-dir", str(output_dir),
        "--split-manifest", str(split_manifest),
        *extra,
    ]


def test_cli_audit_path_enforces_pinned_split_manifest(tmp_path, mini_dataset, monkeypatch, capsys):
    # Regression (CP06-R1): the CLI passes pinned enforcement=True. Before
    # the rename fix this called a bool and crashed with TypeError instead
    # of refusing cleanly on the unpinned synthetic split manifest.
    inputs = _synthetic_inputs(tmp_path, mini_dataset)
    _stub_cli_contract(monkeypatch, mini_dataset, inputs)
    output_dir = tmp_path / "cli_audit_out"
    result = evaluator_cli.main(_cli_argv(inputs, output_dir, mini_dataset.split_manifest))
    assert result == 2
    assert "pinned" in capsys.readouterr().err
    assert not (output_dir / "heldout_predictions.jsonl").exists()


def test_cli_audit_only_completes_synthetic_audit(tmp_path, mini_dataset, monkeypatch, capsys):
    inputs = _synthetic_inputs(tmp_path, mini_dataset)
    _stub_cli_contract(monkeypatch, mini_dataset, inputs)
    monkeypatch.setattr(
        heldout_module,
        "require_pinned_split_manifest",
        lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest(),
    )
    output_dir = tmp_path / "cli_audit_ok"
    result = evaluator_cli.main(_cli_argv(inputs, output_dir, mini_dataset.split_manifest))
    assert result == 0
    captured = capsys.readouterr()
    assert "CP06 artifact audit: PASS" in captured.out
    assert "NOT_RUN" in captured.out
    assert (output_dir / "artifact_audit.json").is_file()
    assert not (output_dir / "heldout_predictions.jsonl").exists()


def test_cli_evaluator_commit_gate_binds_actual_head(tmp_path, monkeypatch, capsys):
    argv = [
        "--artifact-dir", str(tmp_path / "artifact"),
        "--index-dir", str(tmp_path / "index"),
        "--policy-path", str(tmp_path / "policy_candidate.json"),
        "--validation-report", str(tmp_path / "validation_report.json"),
        "--output-dir", str(tmp_path / "out"),
        "--evaluate-heldout",
        "--authorization-file", str(tmp_path / "authorization.json"),
    ]
    monkeypatch.setattr(evaluator_cli, "_git_head", lambda root: "a" * 40)
    monkeypatch.setattr(evaluator_cli, "_git_tree_is_clean", lambda root: True)
    assert evaluator_cli.main([*argv, "--expected-evaluator-commit", "b" * 40]) == 2
    assert "actual git HEAD" in capsys.readouterr().err

    monkeypatch.setattr(evaluator_cli, "_git_head", lambda root: None)
    assert evaluator_cli.main([*argv, "--expected-evaluator-commit", "a" * 40]) == 2
    assert "Cannot determine" in capsys.readouterr().err

    monkeypatch.setattr(evaluator_cli, "_git_head", lambda root: "a" * 40)
    monkeypatch.setattr(evaluator_cli, "_git_tree_is_clean", lambda root: None)
    assert evaluator_cli.main(argv) == 2
    assert "clean" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
