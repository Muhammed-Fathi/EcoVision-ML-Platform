"""CP06 real-artifact API acceptance tests (owner-local, env-gated).

These tests are skipped unless the owner points them at the genuine frozen
artifacts with:

    ECOVISION_CP06_ARTIFACT_DIR      (metadata.json/best_model.pt/artifact_manifest.json)
    ECOVISION_CP06_INDEX_DIR         (cases.jsonl/case_embeddings.npz/case_index_manifest.json)
    ECOVISION_CP06_POLICY_PATH       (policy_candidate.json, report sibling beside it)

Optional: ECOVISION_CP06_EXPECTED_MODEL_SHA256, ECOVISION_CP06_DATA_ROOT,
ECOVISION_CP06_ACCEPTANCE_IMAGE, ECOVISION_CP06_SUPPORTED_IMAGE and
ECOVISION_CP06_UNCERTAIN_IMAGE. Supported/uncertain cases additionally
require the policy file itself to be REVIEWED+enabled (central activation);
CP06 does not activate it. Nothing here is executed against synthetic
stand-ins, and no owner artifact is committed to the repository.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.config import REPO_ROOT, Settings
from backend.main import create_app
from tests.neural_knowledge.service.fakes import image_bytes

ARTIFACT_DIR = Path(os.environ["ECOVISION_CP06_ARTIFACT_DIR"]) if os.getenv("ECOVISION_CP06_ARTIFACT_DIR") else None
INDEX_DIR = Path(os.environ["ECOVISION_CP06_INDEX_DIR"]) if os.getenv("ECOVISION_CP06_INDEX_DIR") else None
POLICY_PATH = Path(os.environ["ECOVISION_CP06_POLICY_PATH"]) if os.getenv("ECOVISION_CP06_POLICY_PATH") else None
EXPECTED_MODEL_SHA256 = os.getenv("ECOVISION_CP06_EXPECTED_MODEL_SHA256")
DATA_ROOT = os.getenv("ECOVISION_CP06_DATA_ROOT") or os.getenv("ECOVISION_LOCAL_PLANT_DATASET_DIR")
ACCEPTANCE_IMAGE = os.getenv("ECOVISION_CP06_ACCEPTANCE_IMAGE")
SUPPORTED_IMAGE = os.getenv("ECOVISION_CP06_SUPPORTED_IMAGE")
UNCERTAIN_IMAGE = os.getenv("ECOVISION_CP06_UNCERTAIN_IMAGE")

READY = bool(
    ARTIFACT_DIR and ARTIFACT_DIR.is_dir()
    and INDEX_DIR and INDEX_DIR.is_dir()
    and POLICY_PATH and POLICY_PATH.is_file()
)

pytestmark = pytest.mark.skipif(
    not READY,
    reason=(
        "Real CP06 artifacts not configured via ECOVISION_CP06_ARTIFACT_DIR / "
        "ECOVISION_CP06_INDEX_DIR / ECOVISION_CP06_POLICY_PATH."
    ),
)

PREDICT = "/api/v1/neural-knowledge/predict"
STATUS = "/api/v1/neural-knowledge/status"
CONTRACT_KEYS = {
    "schema_version",
    "model_sha256",
    "decision",
    "prediction",
    "similar_cases",
    "knowledge",
    "explanation",
    "reasoning",
    "limitations",
}


def _make_app(tmp_path: Path, *, enabled: bool = True, artifact_dir=None, index_dir=None, policy_path=None):
    settings = Settings(
        repo_root=REPO_ROOT,
        frontend_dist_dir=tmp_path / "no_dist",
        verify_hashes_on_startup=False,
        neural_knowledge_enabled=enabled,
        neural_artifact_dir=Path(artifact_dir or ARTIFACT_DIR),
        neural_index_dir=Path(index_dir or INDEX_DIR),
        neural_policy_path=Path(policy_path or POLICY_PATH),
        local_plant_dataset_dir=Path(DATA_ROOT) if DATA_ROOT else None,
    )
    return create_app(settings)


def _upload(client: TestClient, image_path: str | Path | None = None):
    if image_path:
        path = Path(image_path)
        payload = path.read_bytes()
        mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}.get(path.suffix.lower(), "image/jpeg")
        filename = path.name
    else:
        payload = image_bytes((60, 140, 60))
        mime = "image/png"
        filename = "leaf.png"
    return client.post(PREDICT, files={"image": (filename, payload, mime)})


def _policy() -> dict:
    return json.loads(Path(POLICY_PATH).read_text(encoding="utf-8"))


def _sibling_report_bytes() -> bytes | None:
    report_path = Path(POLICY_PATH).with_name("validation_report.json")
    return report_path.read_bytes() if report_path.is_file() else None


def _staged_policy(tmp_path: Path, policy_bytes: bytes, report_bytes: bytes | None = None) -> Path:
    """Write a policy copy in a fresh directory with its report sibling.

    The sibling ``validation_report.json`` is the policy's exact evidence
    report (copied byte-for-byte) unless ``report_bytes`` overrides it, so
    evidence verification sees the same layout as the genuine artifacts.
    """
    staged = tmp_path / "policy_candidate.json"
    staged.write_bytes(policy_bytes)
    if report_bytes is None:
        report_bytes = _sibling_report_bytes()
    if report_bytes is not None:
        (tmp_path / "validation_report.json").write_bytes(report_bytes)
    return staged


def _reviewed_enabled() -> bool:
    policy = _policy()
    review = policy.get("review") if isinstance(policy.get("review"), dict) else {}
    return bool(
        policy.get("status") == "REVIEWED"
        and policy.get("enabled") is True
        and str(review.get("reviewer", "")).strip()
        and str(review.get("date", "")).strip()
    )


def _assert_withheld(body: dict, decision: str) -> None:
    assert set(body) == CONTRACT_KEYS
    assert body["decision"] == decision
    assert body["prediction"] is None
    assert body["similar_cases"] == []
    assert body["knowledge"] is None
    assert body["explanation"]["status"] == "unavailable"
    assert body["explanation"]["overlay_png_base64"] is None


def test_real_artifacts_disabled_by_default(tmp_path):
    client = TestClient(_make_app(tmp_path, enabled=False))
    status = client.get(STATUS).json()
    assert status["enabled"] is False
    assert status["state"] == "disabled"
    assert status["can_predict"] is False
    response = _upload(client)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "NEURAL_KNOWLEDGE_DISABLED"


def test_real_artifacts_status_and_candidate_fail_closed(tmp_path):
    client = TestClient(_make_app(tmp_path))
    status_response = client.get(STATUS)
    assert status_response.status_code == 200
    status = status_response.json()
    assert status["components"]["model"]["status"] == "ok"
    if EXPECTED_MODEL_SHA256:
        assert status["model_sha256"] == EXPECTED_MODEL_SHA256

    if not ACCEPTANCE_IMAGE:
        pytest.skip("Set ECOVISION_CP06_ACCEPTANCE_IMAGE to a real validation image.")
    body = _upload(client, ACCEPTANCE_IMAGE).json()
    assert set(body) == CONTRACT_KEYS
    if not _reviewed_enabled():
        # The frozen candidate is disabled/unreviewed: genuine artifacts still
        # fail closed at R2 and withhold every diagnostic channel.
        _assert_withheld(body, "unavailable")
    elif body["decision"] == "supported":
        assert body["prediction"] is not None
        assert len(body["similar_cases"]) == int(_policy().get("k", 5))
    else:
        _assert_withheld(body, body["decision"])
        assert body["decision"] in {"uncertain", "unavailable"}


def test_real_artifact_supported_image(tmp_path):
    if not SUPPORTED_IMAGE:
        pytest.skip("Set ECOVISION_CP06_SUPPORTED_IMAGE (requires a centrally REVIEWED+enabled policy).")
    if not _reviewed_enabled():
        pytest.skip("Real supported acceptance requires central policy activation; CP06 does not activate it.")
    body = _upload(TestClient(_make_app(tmp_path)), SUPPORTED_IMAGE).json()
    assert set(body) == CONTRACT_KEYS
    assert body["decision"] == "supported"
    assert body["prediction"] is not None
    assert len(body["similar_cases"]) == int(_policy().get("k", 5))
    explanation = body["explanation"]
    assert explanation["status"] in {"ok", "unavailable"}
    if explanation["status"] == "ok":
        assert base64.b64decode(explanation["overlay_png_base64"]).startswith(b"\x89PNG")


def test_real_artifact_uncertain_image(tmp_path):
    if not UNCERTAIN_IMAGE:
        pytest.skip("Set ECOVISION_CP06_UNCERTAIN_IMAGE (requires a centrally REVIEWED+enabled policy).")
    if not _reviewed_enabled():
        pytest.skip("Real uncertain acceptance requires central policy activation; CP06 does not activate it.")
    body = _upload(TestClient(_make_app(tmp_path)), UNCERTAIN_IMAGE).json()
    _assert_withheld(body, "uncertain")


def test_corrupt_model_artifact_fails_closed(tmp_path):
    corrupt_dir = tmp_path / "corrupt_model"
    corrupt_dir.mkdir()
    for name in ("metadata.json", "best_model.pt", "artifact_manifest.json"):
        shutil.copy2(Path(ARTIFACT_DIR) / name, corrupt_dir / name)
    checkpoint = corrupt_dir / "best_model.pt"
    data = bytearray(checkpoint.read_bytes())
    data[len(data) // 2] ^= 1
    checkpoint.write_bytes(bytes(data))

    client = TestClient(_make_app(tmp_path, artifact_dir=corrupt_dir))
    status = client.get(STATUS).json()
    assert status["state"] == "invalid"
    assert status["components"]["model"]["status"] == "invalid"
    response = _upload(client, ACCEPTANCE_IMAGE)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "NEURAL_KNOWLEDGE_INVALID"
    assert str(corrupt_dir) not in response.text


def test_corrupt_index_and_policy_fail_closed(tmp_path):
    corrupt_index = tmp_path / "corrupt_index"
    shutil.copytree(INDEX_DIR, corrupt_index)
    cases = corrupt_index / "cases.jsonl"
    cases.write_bytes(cases.read_bytes() + b" ")
    client = TestClient(_make_app(tmp_path, index_dir=corrupt_index))
    status = client.get(STATUS).json()
    assert status["components"]["case_index"]["status"] == "invalid"
    _assert_withheld(_upload(client, ACCEPTANCE_IMAGE).json(), "unavailable")

    # Genuinely malformed JSON: truncating the object mid-stream. (Appending
    # trailing whitespace would NOT corrupt anything — it is valid JSON; see
    # test_policy_trailing_whitespace_does_not_activate_candidate.)
    raw_policy = Path(POLICY_PATH).read_bytes()
    corrupt_policy = tmp_path / "policy_candidate.json"
    corrupt_policy.write_bytes(raw_policy[: len(raw_policy) // 2])
    client = TestClient(_make_app(tmp_path, policy_path=corrupt_policy))
    status = client.get(STATUS).json()
    assert status["components"]["policy"]["status"] == "invalid"
    _assert_withheld(_upload(client, ACCEPTANCE_IMAGE).json(), "unavailable")


def test_policy_threshold_tamper_against_exact_report_fails_closed(tmp_path):
    report_bytes = _sibling_report_bytes()
    if report_bytes is None:
        pytest.skip("Genuine policy has no sibling validation_report.json to stage.")
    policy = _policy()
    key = next(
        (
            name
            for name in ("min_similarity", "min_score", "min_agreement", "k")
            if isinstance(policy.get(name), (int, float)) and not isinstance(policy.get(name), bool)
        ),
        None,
    )
    if key is None:
        pytest.skip("Genuine policy exposes no numeric threshold field to tamper.")
    policy[key] = policy[key] + 1 if isinstance(policy[key], int) else float(policy[key]) + 0.01
    # The evidence hash still matches the untouched report bytes, so any
    # rejection must come from the selected-threshold binding itself.
    assert hashlib.sha256(report_bytes).hexdigest() == policy["validation_evidence_sha256"]

    staged = _staged_policy(
        tmp_path,
        (json.dumps(policy, indent=2, allow_nan=False) + "\n").encode("utf-8"),
        report_bytes,
    )
    client = TestClient(_make_app(tmp_path, policy_path=staged))
    status = client.get(STATUS).json()
    assert status["components"]["policy"]["status"] == "invalid"
    _assert_withheld(_upload(client, ACCEPTANCE_IMAGE).json(), "unavailable")


def test_modified_validation_report_bytes_fail_closed(tmp_path):
    report_bytes = _sibling_report_bytes()
    if report_bytes is None:
        pytest.skip("Genuine policy has no sibling validation_report.json to stage.")
    report = json.loads(report_bytes)
    report["status"] = f"{report.get('status', '')}_tampered"
    tampered_bytes = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
    assert hashlib.sha256(tampered_bytes).hexdigest() != _policy()["validation_evidence_sha256"]

    staged = _staged_policy(tmp_path, Path(POLICY_PATH).read_bytes(), tampered_bytes)
    client = TestClient(_make_app(tmp_path, policy_path=staged))
    status = client.get(STATUS).json()
    assert status["components"]["policy"]["status"] == "invalid"
    _assert_withheld(_upload(client, ACCEPTANCE_IMAGE).json(), "unavailable")


def test_policy_trailing_whitespace_does_not_activate_candidate(tmp_path):
    if _reviewed_enabled():
        pytest.skip("Whitespace case requires the still-unreviewed candidate policy.")
    # Trailing JSON whitespace is syntactically valid: the candidate loads
    # (component ok) but remains unreviewed/disabled, so reasoning still
    # fails closed and every diagnostic channel stays withheld.
    staged = _staged_policy(tmp_path, Path(POLICY_PATH).read_bytes() + b" \n\n")
    client = TestClient(_make_app(tmp_path, policy_path=staged))
    status = client.get(STATUS).json()
    assert status["components"]["policy"]["status"] == "ok"
    assert _reviewed_enabled() is False
    _assert_withheld(_upload(client, ACCEPTANCE_IMAGE).json(), "unavailable")
