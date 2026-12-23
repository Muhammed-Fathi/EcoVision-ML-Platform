"""Default loader tests with STUB sibling modules injected through ``sys.modules``.

These pin the exact CP00 v1 call signatures the service uses. They are not
evidence that the real CP01-CP03 modules work with the service.
"""

from __future__ import annotations

import json
import sys
from types import ModuleType

import pytest

from src.neural_knowledge.service import components as comp
from src.neural_knowledge.service.config import NeuralServiceConfig
from tests.neural_knowledge.service.fakes import (
    CLASS_NAMES,
    FAKE_MODEL_SHA,
    FakeRuntime,
    build_case_set,
)


@pytest.fixture
def staged(tmp_path, monkeypatch):
    """Complete staged artifacts plus recording stub modules."""
    case_set = build_case_set(tmp_path)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    for name in comp.MODEL_FILES:
        (artifacts / name).write_text(json.dumps({"score_type": "temperature_scaled_softmax"}))
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    (index_dir / "cases.jsonl").write_text(case_set.cases_file.read_text())
    (index_dir / "case_embeddings.npz").write_bytes(b"stub")
    class_map = tmp_path / "class_map.json"
    class_map.write_text(json.dumps({"class_names": list(CLASS_NAMES)}))
    facts = tmp_path / "facts.json"
    facts.write_text("{}")
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"threshold": 1}))
    split = tmp_path / "split.csv"
    split.write_text("relative_path\n")

    calls: dict[str, object] = {}

    class NeuralRuntime:
        @staticmethod
        def load(artifact_dir, device="cpu"):
            calls["runtime"] = (artifact_dir, device)
            runtime = FakeRuntime()
            del runtime.score_type  # force the metadata.json fallback
            return runtime

    class CaseIndex:
        @staticmethod
        def load(index_dir, expected_model_sha256, split_manifest):
            calls["index"] = (index_dir, expected_model_sha256, split_manifest)
            return "INDEX"

    def load_facts(path, class_names):
        calls["facts"] = (path, tuple(class_names))
        return {name: {} for name in class_names}

    def reason(prediction, cases, *, policy):
        return {"decision": "uncertain", "reasons": [], "applied_rules": []}

    def explain(runtime, image, class_id):
        return {"status": "unavailable"}

    stubs = {
        comp.RUNTIME_MODULE: {"NeuralRuntime": NeuralRuntime},
        comp.RETRIEVAL_MODULE: {"CaseIndex": CaseIndex},
        comp.FACTS_MODULE: {"load_facts": load_facts},
        comp.REASONING_MODULE: {"reason": reason},
        comp.GRADCAM_MODULE: {"explain": explain},
    }
    for name, attrs in stubs.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    config = NeuralServiceConfig(
        enabled=True,
        artifact_dir=artifacts,
        index_dir=index_dir,
        policy_path=policy,
        facts_path=facts,
        split_manifest_path=split,
        class_map_path=class_map,
        dataset_dir=None,
        dataset_browser_enabled=False,
        max_image_pixels=1000,
        max_upload_bytes=1000,
        inference_timeout_seconds=1.0,
    )
    return config, calls, stubs


def _replace(config: NeuralServiceConfig, **changes) -> NeuralServiceConfig:
    return NeuralServiceConfig(**{**config.__dict__, **changes})


def test_all_components_load_with_cp00_signatures(staged):
    config, calls, _ = staged
    loaded = comp.load_components(config)
    states = (loaded.model, loaded.case_index, loaded.policy_state, loaded.facts_state, loaded.attribution)
    assert [s.status for s in states] == ["ok"] * 5
    assert loaded.score_type == "temperature_scaled_softmax"
    assert loaded.policy == {"threshold": 1} and loaded.index == "INDEX"
    assert len(loaded.case_lookup) == 3
    assert calls["runtime"] == (config.artifact_dir, "cpu")
    assert calls["index"] == (config.index_dir, FAKE_MODEL_SHA, config.split_manifest_path)
    assert calls["facts"] == (config.facts_path, CLASS_NAMES)


def test_missing_model_files_are_missing_not_loaded(staged):
    config, calls, _ = staged
    (config.artifact_dir / "best_model.pt").unlink()
    loaded = comp.load_components(config)
    assert loaded.model.status == "missing" and "runtime" not in calls
    assert loaded.case_index.status == "not_checked"


def test_missing_torch_is_reported_as_missing_dependency(staged):
    config, _, stubs = staged

    def _load(*_args, **_kwargs):
        raise ModuleNotFoundError("No module named 'torch'", name="torch")

    stubs[comp.RUNTIME_MODULE]["NeuralRuntime"].load = staticmethod(_load)
    loaded = comp.load_components(config)
    assert loaded.model.status == "missing" and loaded.model.detail.endswith("torch.")


@pytest.mark.parametrize(
    "problem", ["load_error", "class_order", "bad_sha", "bad_score_type", "no_class_map"]
)
def test_unverifiable_model_is_invalid(staged, problem):
    config, _, stubs = staged
    runtime_cls = stubs[comp.RUNTIME_MODULE]["NeuralRuntime"]
    runtime = FakeRuntime()
    if problem == "load_error":
        def _load(*_a, **_k):
            raise ValueError("checksum mismatch at /private/path")
        runtime_cls.load = staticmethod(_load)
    elif problem == "class_order":
        runtime.class_names = tuple(reversed(CLASS_NAMES))
    elif problem == "bad_sha":
        runtime.model_sha256 = "xyz"
    elif problem == "bad_score_type":
        runtime.score_type = "probability"
    else:
        config.class_map_path.unlink()
    if problem != "load_error":
        runtime_cls.load = staticmethod(lambda *_a, **_k: runtime)
    loaded = comp.load_components(config)
    assert loaded.model.status == "invalid" and loaded.runtime is None
    assert "/private" not in loaded.model.detail


@pytest.mark.parametrize(
    ("change", "component", "expected"),
    [
        ({"index_dir": None}, "case_index", "missing"),
        ({"policy_path": None}, "policy_state", "missing"),
        ({"facts_path": None}, "facts_state", "missing"),
    ],
)
def test_unconfigured_components(staged, tmp_path, change, component, expected):
    config, _, _ = staged
    if change == {"facts_path": None}:
        change = {"facts_path": tmp_path / "nope.json"}
    loaded = comp.load_components(_replace(config, **change))
    assert loaded.model.status == "ok"
    assert getattr(loaded, component).status == expected


def test_rejected_index_policy_and_facts_are_invalid(staged):
    config, _, stubs = staged

    def _reject(*_a, **_k):
        raise ValueError("hash mismatch")

    stubs[comp.RETRIEVAL_MODULE]["CaseIndex"].load = staticmethod(_reject)
    sys.modules[comp.FACTS_MODULE].load_facts = _reject
    config.policy_path.write_text("[1, 2]")
    loaded = comp.load_components(config)
    assert loaded.case_index.status == "invalid" and loaded.index is None
    assert loaded.policy_state.status == "invalid" and loaded.policy is None
    assert loaded.facts_state.status == "invalid" and loaded.facts is None


@pytest.mark.parametrize(
    "corrupt",
    [
        {"split": "test"},
        {"case_id": "0" * 64},
        {"class_id": 2},
        {"image_sha256": "short"},
    ],
    ids=["not-train", "bad-case-id", "class-mismatch", "bad-hash"],
)
def test_case_rows_violating_contract_invalidate_index(staged, corrupt):
    config, _, _ = staged
    path = config.index_dir / "cases.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[1].update(corrupt)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    loaded = comp.load_components(config)
    assert loaded.case_index.status == "invalid" and loaded.case_lookup is None


def test_absent_sibling_modules_are_missing(staged, monkeypatch):
    config, _, _ = staged
    for name in (comp.RETRIEVAL_MODULE, comp.FACTS_MODULE, comp.REASONING_MODULE, comp.GRADCAM_MODULE):
        monkeypatch.setitem(sys.modules, name, None)
    loaded = comp.load_components(config)
    assert loaded.model.status == "ok"
    for state in (loaded.case_index, loaded.policy_state, loaded.facts_state, loaded.attribution):
        assert state.status == "missing" and "not installed" in state.detail
