"""HTTP contract tests for the neural-knowledge routes (SIMULATED components)."""

from __future__ import annotations

import base64
import io
import json
import sys
import threading

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from src.neural_knowledge.service.components import RUNTIME_MODULE, ComponentState
from tests.neural_knowledge.service.fakes import (
    CLASS_NAMES,
    FAKE_MODEL_SHA,
    FakeExplain,
    FakeIndex,
    FakeReason,
    FakeRuntime,
    image_bytes,
)

PREDICT = "/api/v1/neural-knowledge/predict"
STATUS = "/api/v1/neural-knowledge/status"
CASES = "/api/v1/neural-knowledge/cases"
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


def _upload(client: TestClient, data: bytes | None = None, *, field: str = "image", mime: str = "image/png", **kw):
    payload = data if data is not None else image_bytes((60, 140, 60))
    return client.post(PREDICT, files={field: ("leaf.png", payload, mime)}, **kw)


def _assert_withheld(body: dict, decision: str) -> None:
    assert set(body) == CONTRACT_KEYS
    assert body["decision"] == decision
    assert body["prediction"] is None
    assert body["similar_cases"] == []
    assert body["knowledge"] is None
    assert body["explanation"]["status"] == "unavailable"
    assert body["explanation"]["overlay_png_base64"] is None
    text = json.dumps(body).lower()
    for leaked in ("apple", "scab", "healthy", "diseased", CLASS_NAMES[0].lower()):
        assert leaked not in text, leaked


# --- feature states ------------------------------------------------------------


def test_disabled_by_default_everywhere(make_app, components):
    app = make_app(components, neural_knowledge_enabled=False)
    client = TestClient(app)
    status = client.get(STATUS).json()
    assert status["enabled"] is False and status["state"] == "disabled" and status["can_predict"] is False
    assert status["model_sha256"] is None
    for response in (_upload(client), client.get(f"{CASES}/{'0' * 64}")):
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "NEURAL_KNOWLEDGE_DISABLED"
    assert components.index.calls == []


def test_settings_default_is_disabled(monkeypatch):
    from backend.config import Settings

    monkeypatch.delenv("ECOVISION_ENABLE_NEURAL_KNOWLEDGE", raising=False)
    assert Settings.from_env().neural_knowledge_enabled is False
    monkeypatch.setenv("ECOVISION_ENABLE_NEURAL_KNOWLEDGE", "nonsense")
    assert Settings.from_env().neural_knowledge_enabled is False
    monkeypatch.setenv("ECOVISION_ENABLE_NEURAL_KNOWLEDGE", "true")
    monkeypatch.setenv("ECOVISION_NEURAL_INDEX_DIR", "staging/index")
    settings = Settings.from_env()
    assert settings.neural_knowledge_enabled is True
    assert settings.neural_index_dir == settings.repo_root / "staging" / "index"


def test_enabled_without_runtime_module_is_explicitly_missing(make_app, monkeypatch):
    monkeypatch.setitem(sys.modules, RUNTIME_MODULE, None)  # simulate "not installed"
    client = TestClient(make_app(None))  # real default loader
    status = client.get(STATUS).json()
    assert status["state"] == "missing" and status["can_predict"] is False
    assert status["components"]["model"]["status"] == "missing"
    assert status["components"]["case_index"]["status"] == "not_checked"
    response = _upload(client)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "NEURAL_KNOWLEDGE_MISSING"


def test_status_reports_ready_and_limited(make_app, components):
    status = TestClient(make_app(components)).get(STATUS).json()
    assert status["state"] == "ready" and status["can_predict"] is True
    assert status["model_sha256"] == FAKE_MODEL_SHA
    assert status["score_type"] == "softmax_uncalibrated"
    assert status["thumbnails_available"] is True

    components.policy_state = ComponentState("missing", "No decision policy is configured.")
    status = TestClient(make_app(components)).get(STATUS).json()
    assert status["state"] == "limited" and status["can_predict"] is True


def test_openapi_lists_new_routes_without_changing_legacy(make_app, components):
    paths = TestClient(make_app(components)).get("/openapi.json").json()["paths"]
    assert {PREDICT, STATUS, f"{CASES}/{{case_id}}", "/api/v1/predict/images"} <= set(paths)


# --- supported results -----------------------------------------------------------


def test_supported_response_follows_contract(make_app, components, case_set):
    client = TestClient(make_app(components))
    response = _upload(client)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == CONTRACT_KEYS
    assert body["schema_version"] == "1.0" and body["decision"] == "supported"
    assert body["model_sha256"] == FAKE_MODEL_SHA
    prediction = body["prediction"]
    assert set(prediction) == {"class_id", "class_name", "score", "score_type"}
    assert prediction["class_id"] == 0 and prediction["class_name"] == CLASS_NAMES[0]
    assert 0.0 < prediction["score"] <= 1.0 and prediction["score_type"] == "softmax_uncalibrated"
    first = body["similar_cases"][0]
    assert set(first) == {"case_id", "class_id", "class_name", "cosine_similarity", "thumbnail_url"}
    assert first["thumbnail_url"] == f"{CASES}/{case_set.retrieved[0]['case_id']}"
    assert len(body["similar_cases"]) == 3

    knowledge = body["knowledge"]
    assert knowledge["description"] == "SIMULATED TEST FACT."
    assert [s.get("url") for s in knowledge["sources"]] == ["https://example.org/a", None]
    assert "internal_path" not in knowledge and "/srv/" not in response.text

    explanation = body["explanation"]
    assert explanation["method"] == "Grad-CAM" and explanation["status"] == "ok"
    assert base64.b64decode(explanation["overlay_png_base64"]).startswith(b"\x89PNG")
    assert body["reasoning"] == {"reasons": ["TEST: neighbours agree."], "applied_rules": ["test_agreement"]}
    assert any("not a field diagnosis" in item.lower() for item in body["limitations"])

    prediction_arg, cases_arg, policy_arg = components.reason_fn.calls[0]
    assert set(prediction_arg) == {"class_id", "class_name", "score", "score_type", "model_sha256"}
    assert len(cases_arg) == 3 and policy_arg == {"test_policy": True}
    assert components.runtime.model.eval_calls == 1


def test_non_local_clients_get_no_thumbnail_urls_and_cannot_fetch_cases(make_app, components, case_set):
    client = TestClient(make_app(components))
    remote = {"X-Forwarded-For": "203.0.113.9"}
    body = _upload(client, headers=remote).json()
    assert body["decision"] == "supported"
    assert all(case["thumbnail_url"] is None for case in body["similar_cases"])
    response = client.get(f"{CASES}/{case_set.retrieved[0]['case_id']}", headers=remote)
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "LOCAL_ACCESS_ONLY"
    assert client.get(STATUS, headers=remote).json()["thumbnails_available"] is False


def test_exact_training_image_is_excluded_from_its_own_evidence(make_app, components, case_set):
    client = TestClient(make_app(components))
    target = case_set.retrieved[0]["case_id"]
    body = _upload(client, case_set.images[target], mime="image/jpeg").json()
    call = components.index.calls[-1]
    assert call == {"k": 5, "exclude_case_id": target, "exclude_leaf_group": "group-0"}
    assert target not in [c["case_id"] for c in body["similar_cases"]]
    assert any("identical to an indexed training case" in r for r in body["reasoning"]["reasons"])


# --- abstention and fail-closed behaviour --------------------------------------


@pytest.mark.parametrize("decision", ["uncertain", "unavailable"])
def test_abstention_withholds_every_diagnostic_channel(make_app, components, decision):
    components.reason_fn = FakeReason(
        decision,
        reasons=[
            "Nearest cases are Apple___Apple_scab",
            "Predicted class 0 differs",
            "The classifier thinks this leaf is healthy",
            "Agreement among 2/5 neighbours is below the policy minimum",
        ],
        rules=["apple_scab_rule", "min_agreement", "class_id=0"],
    )
    body = _upload(TestClient(make_app(components))).json()
    _assert_withheld(body, decision)
    assert "Agreement among 2/5 neighbours is below the policy minimum" in body["reasoning"]["reasons"]
    assert body["reasoning"]["applied_rules"] == ["min_agreement"]
    assert components.explain_fn.calls == 0  # CAM is never computed for withheld results


def test_supported_without_policy_is_downgraded(make_app, components):
    components.policy = None
    body = _upload(TestClient(make_app(components))).json()
    _assert_withheld(body, "uncertain")
    assert any("reviewed decision policy" in r for r in body["reasoning"]["reasons"])


def test_supported_without_retrieved_cases_is_downgraded(make_app, components):
    components.index = FakeIndex([])
    _assert_withheld(_upload(TestClient(make_app(components))).json(), "uncertain")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: setattr(c, "index", None),
        lambda c: setattr(c, "reason_fn", None),
        lambda c: setattr(c, "reason_fn", FakeReason("definitely")),
        lambda c: setattr(c, "reason_fn", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom /tmp/x/y"))),
        lambda c: setattr(c, "index", FakeIndex([{**c.index.cases[0], "class_id": 3}])),
        lambda c: setattr(c, "index", FakeIndex([{**c.index.cases[0], "case_id": "f" * 64}])),
        lambda c: setattr(c, "index", FakeIndex([{**c.index.cases[0], "cosine_similarity": float("nan")}])),
    ],
    ids=["no-index", "no-reasoner", "bad-decision", "reasoner-raises", "class-mismatch", "unknown-case", "nan-sim"],
)
def test_broken_evidence_is_unavailable_never_supported(make_app, components, mutate):
    mutate(components)
    response = _upload(TestClient(make_app(components)))
    assert response.status_code == 200
    _assert_withheld(response.json(), "unavailable")
    assert "/tmp/" not in response.text and "boom" not in response.text


@pytest.mark.parametrize(
    "result",
    [
        {"status": "unavailable", "overlay_png": None, "class_id": 0, "method": "Grad-CAM", "reason": "flat map at C:\\x\\y"},
        {"status": "ok", "overlay_png": b"not a png", "class_id": 0, "method": "Grad-CAM", "reason": None},
        {"status": "ok", "overlay_png": image_bytes((1, 2, 3)), "class_id": 7, "method": "Grad-CAM", "reason": None},
        {"status": "ok", "overlay_png": image_bytes((1, 2, 3), size=2049), "class_id": 0, "method": "Grad-CAM"},
        None,
    ],
    ids=["unavailable", "not-png", "wrong-class", "too-large", "raises"],
)
def test_attribution_failures_are_reported_not_faked(make_app, components, result):
    if result is None:
        def _raise(*_args):
            raise RuntimeError("hook failure")

        components.explain_fn = _raise
    else:
        components.explain_fn = FakeExplain(result)
    body = _upload(TestClient(make_app(components))).json()
    assert body["decision"] == "supported"
    assert body["explanation"]["status"] == "unavailable"
    assert body["explanation"]["overlay_png_base64"] is None
    assert body["explanation"]["reason"]
    assert "C:\\" not in body["explanation"]["reason"]


def test_missing_facts_keep_decision_but_report_limitation(make_app, components):
    components.facts = None
    body = _upload(TestClient(make_app(components))).json()
    assert body["decision"] == "supported" and body["knowledge"] is None
    assert any("Curated reference facts are not available" in x for x in body["limitations"])


@pytest.mark.parametrize("scale", [3.0, float("nan")], ids=["not-unit", "nan"])
def test_invalid_model_output_is_an_explicit_error(make_app, components, scale):
    components.runtime = FakeRuntime(embedding_scale=scale)
    response = _upload(TestClient(make_app(components)))
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "NEURAL_KNOWLEDGE_INVALID"


def test_runtime_exception_is_sanitized(make_app, components):
    def _explode(_image):
        raise RuntimeError("failed at /home/operator/models/best_model.pt")

    components.runtime.prepare = _explode
    response = _upload(TestClient(make_app(components)))
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "NEURAL_KNOWLEDGE_INFERENCE_FAILED"
    assert "/home/" not in response.text


# --- upload safety and concurrency -----------------------------------------------


@pytest.mark.parametrize(
    ("data", "mime", "field", "status", "code"),
    [
        (None, "image/png", "file", 422, "VALIDATION_ERROR"),
        (b"", "image/png", "image", 422, "EMPTY_UPLOAD"),
        (b"\x89PNG\r\n\x1a\n broken", "image/png", "image", 422, "CORRUPT_IMAGE"),
        (b"GIF89a", "image/gif", "image", 415, "UNSUPPORTED_MEDIA_TYPE"),
    ],
    ids=["wrong-field", "empty", "corrupt", "gif"],
)
def test_upload_rejections_match_legacy_validation(make_app, components, data, mime, field, status, code):
    response = _upload(TestClient(make_app(components)), data, mime=mime, field=field)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert components.index.calls == []


def test_pixel_budget_and_body_limits_apply(make_app, components):
    client = TestClient(make_app(components, max_image_pixels=500))
    response = _upload(client, image_bytes((1, 1, 1), size=40))
    assert response.status_code == 413

    client = TestClient(make_app(components, max_image_upload_bytes=1000, multipart_overhead_bytes=500))
    response = _upload(client, b"x" * 5000)
    assert response.status_code == 413
    assert response.json()["error"]["details"]["max_image_upload_bytes"] == 1000
    assert components.index.calls == []


def test_busy_service_returns_503(make_app, components):
    app = make_app(components, inference_timeout_seconds=0.05)
    service = app.state.neural_knowledge_service
    assert service._inference_lock.acquire(timeout=1)
    try:
        response = _upload(TestClient(app))
    finally:
        service._inference_lock.release()
    assert response.status_code == 503 and response.json()["error"]["code"] == "SERVICE_BUSY"


def test_neural_inference_shares_the_classical_concurrency_limit(make_app, components):
    app = make_app(components, inference_timeout_seconds=0.05, max_concurrent_inferences=1)
    slot = app.state.prediction_service.inference_slot
    assert slot.acquire(timeout=1)  # a classical inference is in progress
    try:
        response = _upload(TestClient(app))
    finally:
        slot.release()
    assert response.status_code == 503 and response.json()["error"]["code"] == "SERVICE_BUSY"
    assert _upload(TestClient(app)).status_code == 200  # both slots were released


def test_concurrent_predictions_are_serialized(make_app, components):
    components.runtime = FakeRuntime(delay=0.05)
    app = make_app(components)
    codes: list[int] = []

    def _call():
        codes.append(_upload(TestClient(app)).status_code)

    threads = [threading.Thread(target=_call) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert codes == [200] * 4
    assert components.runtime.max_active == 1


# --- case thumbnails ---------------------------------------------------------------


def test_case_thumbnail_is_bounded_and_allowlisted(make_app, components, case_set):
    client = TestClient(make_app(components))
    case_id = case_set.retrieved[1]["case_id"]
    response = client.get(f"{CASES}/{case_id}")
    assert response.status_code == 200 and response.headers["content-type"] == "image/jpeg"
    assert response.headers["x-content-type-options"] == "nosniff"
    with Image.open(io.BytesIO(response.content)) as img:
        assert max(img.size) <= 160

    assert client.get(f"{CASES}/{'e' * 64}").status_code == 404
    for bad in ("abc", "..%2F..%2Fetc%2Fpasswd", "A" * 64):
        response = client.get(f"{CASES}/{bad}")
        assert response.status_code in (400, 404)
        assert "passwd" not in response.text


def test_case_thumbnail_rejects_changed_or_linked_files(make_app, components, case_set, tmp_path):
    client = TestClient(make_app(components))
    first, second = case_set.retrieved[0]["case_id"], case_set.retrieved[1]["case_id"]
    changed = case_set.root / CLASS_NAMES[0] / "case_0.jpg"
    changed.write_bytes(image_bytes((250, 0, 0), fmt="JPEG"))
    response = client.get(f"{CASES}/{first}")
    assert response.status_code == 409 and response.json()["error"]["code"] == "CASE_IMAGE_MISMATCH"

    outside = tmp_path / "outside.jpg"
    outside.write_bytes(case_set.images[second])
    linked = case_set.root / CLASS_NAMES[0] / "case_1.jpg"
    linked.unlink()
    try:
        linked.symlink_to(outside)
    except OSError:
        pytest.skip("Symlink creation not supported in this environment.")
    response = client.get(f"{CASES}/{second}")
    assert response.status_code == 403 and str(tmp_path) not in response.text


@pytest.mark.parametrize(
    "overrides",
    [{"local_dataset_browser_enabled": False}, {"local_plant_dataset_dir": None}],
    ids=["browser-disabled", "not-configured"],
)
def test_thumbnails_respect_local_dataset_restrictions(make_app, components, case_set, overrides):
    client = TestClient(make_app(components, **overrides))
    body = _upload(client).json()
    assert body["decision"] == "supported"
    assert all(case["thumbnail_url"] is None for case in body["similar_cases"])
    response = client.get(f"{CASES}/{case_set.retrieved[0]['case_id']}")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "LOCAL_DATASET_UNAVAILABLE"
