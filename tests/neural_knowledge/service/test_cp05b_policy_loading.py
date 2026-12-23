"""CP05B Part A: the service loader verifies policy evidence before use.

The validation report must sit beside the configured policy file as
``validation_report.json`` (that is how ``select_policy`` writes them).
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from src.neural_knowledge.service import components as comp

MODEL_SHA = "a" * 64
INDEX_SHA = "b" * 64
SPLIT_SHA = "c" * 64


def _policy_report(*, reviewed: bool = True, report_changes: dict | None = None):
    report = {
        "schema_version": "1.0",
        "status": "CANDIDATE_SELECTED",
        "partition": "validation",
        "inputs": {
            "model_sha256": MODEL_SHA,
            "index_sha256": INDEX_SHA,
            "split_manifest_sha256": SPLIT_SHA,
        },
        "score_type": "softmax_uncalibrated",
        "grid": {"k": 5},
        "criteria": {"min_accuracy": 0.9, "min_coverage": 0.5},
        "selected": {
            "min_agreement": 4,
            "min_score": 0.8,
            "min_similarity": 0.9,
            "accuracy_low95": 0.95,
            "coverage": 0.8,
        },
    }
    for path, value in (report_changes or {}).items():
        target = report
        keys = path.split(".")
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value
    report_bytes = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
    policy = {
        "schema_version": "1.0",
        "status": "REVIEWED" if reviewed else "CANDIDATE_PENDING_CENTRAL_REVIEW",
        "enabled": reviewed,
        "review": {"reviewer": "CP05B synthetic test", "date": "2026-12-22"} if reviewed else None,
        "model_sha256": MODEL_SHA,
        "index_sha256": INDEX_SHA,
        "split_manifest_sha256": SPLIT_SHA,
        "validation_evidence_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "selection_split": "validation",
        "score_type": "softmax_uncalibrated",
        "k": 5,
        "min_agreement": 4,
        "min_score": 0.8,
        "min_similarity": 0.9,
    }
    return policy, report_bytes


def _config(tmp_path, policy: dict, report_bytes: bytes | None):
    policy_path = tmp_path / "policy_candidate.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    if report_bytes is not None:
        (tmp_path / "validation_report.json").write_bytes(report_bytes)
    return SimpleNamespace(policy_path=policy_path)


def test_reviewed_policy_with_verifying_report_loads(tmp_path):
    policy, report_bytes = _policy_report()
    loaded_policy, loaded_report = comp._load_policy(_config(tmp_path, policy, report_bytes))
    assert loaded_policy["status"] == "REVIEWED"
    assert loaded_report == report_bytes


def test_reviewed_policy_without_report_is_rejected(tmp_path):
    policy, _report_bytes = _policy_report()
    with pytest.raises(comp._LoadFailure) as error:
        comp._load_policy(_config(tmp_path, policy, None))
    assert error.value.state.status == "invalid"


def test_reviewed_policy_with_tampered_report_is_rejected(tmp_path):
    policy, report_bytes = _policy_report()
    tampered = report_bytes.replace(b"0.95", b"0.96", 1)
    with pytest.raises(comp._LoadFailure) as error:
        comp._load_policy(_config(tmp_path, policy, tampered))
    assert error.value.state.status == "invalid"


def test_reviewed_policy_with_threshold_tamper_is_rejected(tmp_path):
    policy, report_bytes = _policy_report()
    policy = {**policy, "min_score": 0.5}  # edited after review; report unchanged
    with pytest.raises(comp._LoadFailure):
        comp._load_policy(_config(tmp_path, policy, report_bytes))


def test_reviewed_policy_bound_to_other_model_is_rejected(tmp_path):
    policy, report_bytes = _policy_report(report_changes={"inputs.model_sha256": "z" * 64})
    with pytest.raises(comp._LoadFailure):
        comp._load_policy(_config(tmp_path, policy, report_bytes))


def test_candidate_policy_loads_but_report_is_still_checked(tmp_path):
    candidate, report_bytes = _policy_report(reviewed=False)
    loaded_policy, loaded_report = comp._load_policy(_config(tmp_path, candidate, report_bytes))
    assert loaded_policy["enabled"] is False
    assert loaded_report == report_bytes

    tampered = report_bytes.replace(b"0.95", b"0.96", 1)
    with pytest.raises(comp._LoadFailure):
        comp._load_policy(_config(tmp_path, candidate, tampered))


def test_candidate_policy_without_report_still_loads(tmp_path):
    # Disabled-by-default behaviour is preserved: an unreviewed candidate may
    # be staged for review, but reasoning can never support a result from it.
    candidate, _report_bytes = _policy_report(reviewed=False)
    loaded_policy, loaded_report = comp._load_policy(_config(tmp_path, candidate, None))
    assert loaded_policy["enabled"] is False
    assert loaded_report is None
