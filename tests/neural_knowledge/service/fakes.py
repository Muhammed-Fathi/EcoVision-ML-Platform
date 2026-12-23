"""SIMULATED test doubles for the neural-knowledge service (test harness only).

The fake runtime, index, reasoning, facts and Grad-CAM here are synthetic and
never model evidence. Case images are generated solid-colour squares.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import json
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from backend.config import REPO_ROOT
from src.neural_knowledge.service.cases import CaseLookup
from src.neural_knowledge.service.components import ComponentState, LoadedComponents

CLASS_NAMES: tuple[str, ...] = tuple(
    json.loads((REPO_ROOT / "models" / "images" / "metadata.json").read_text(encoding="utf-8"))["class_names"]
)
FAKE_MODEL_SHA = "ab" * 32
OK = ComponentState("ok", "ok (test)")


def image_bytes(color: tuple[int, int, int], fmt: str = "PNG", size: int = 32, label: str = "") -> bytes:
    buffer = io.BytesIO()
    image = Image.new("RGB", (size, size), color)
    if label:
        ImageDraw.Draw(image).text((8, size // 2 - 8), label, fill=(255, 255, 255), font=ImageFont.load_default(size // 9))
    image.save(buffer, format=fmt)
    return buffer.getvalue()


class _FakeModel:
    def __init__(self) -> None:
        self.eval_calls = 0

    def eval(self) -> None:
        self.eval_calls += 1


class FakeRuntime:
    def __init__(self, class_id: int = 0, *, embedding_scale: float = 1.0, delay: float = 0.0) -> None:
        self.class_id = class_id
        self.embedding_scale = embedding_scale
        self.delay = delay
        self.class_names = CLASS_NAMES
        self.model_sha256 = FAKE_MODEL_SHA
        self.score_type = "softmax_uncalibrated"
        self.model = _FakeModel()
        self.cam_target_layer = object()
        self.active = 0
        self.max_active = 0
        self._guard = threading.Lock()

    def prepare(self, image: Image.Image) -> np.ndarray:
        assert image.mode == "RGB"
        return np.zeros((1, 3, 224, 224), dtype=np.float32)

    def forward_tensor(self, tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        logits = np.zeros((1, len(CLASS_NAMES)), dtype=np.float32)
        logits[0, self.class_id] = 6.0
        embedding = np.zeros((1, 128), dtype=np.float32)
        embedding[0, 0] = self.embedding_scale
        with self._guard:
            self.active -= 1
        return logits, embedding

    def scores(self, logits: np.ndarray) -> np.ndarray:
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)


class FakeIndex:
    def __init__(self, cases: list[dict[str, Any]]) -> None:
        self.cases = cases
        self.calls: list[dict[str, Any]] = []

    def retrieve(self, embedding, k=5, *, exclude_case_id=None, exclude_leaf_group=None):
        assert embedding.shape == (128,) and embedding.dtype == np.float32
        self.calls.append({"k": k, "exclude_case_id": exclude_case_id, "exclude_leaf_group": exclude_leaf_group})
        return [dict(c) for c in self.cases if c["case_id"] != exclude_case_id][:k]


class FakeReason:
    def __init__(self, decision: str = "supported", reasons=None, rules=None) -> None:
        self.decision = decision
        self.reasons = reasons if reasons is not None else ["TEST: neighbours agree."]
        self.rules = rules if rules is not None else ["test_agreement"]
        self.calls: list[tuple[dict, list, dict | None]] = []

    def __call__(self, prediction, cases, *, policy, validation_report=None):
        self.calls.append((prediction, cases, policy))
        return {"decision": self.decision, "reasons": list(self.reasons), "applied_rules": list(self.rules)}


class FakeExplain:
    def __init__(self, result: dict[str, Any] | None = None) -> None:
        self.result = result
        self.calls = 0

    def __call__(self, runtime, image, class_id):
        self.calls += 1
        if self.result is not None:
            return self.result
        return {
            "status": "ok",
            "overlay_png": image_bytes((200, 30, 30)),
            "class_id": class_id,
            "method": "Grad-CAM",
            "reason": None,
        }


FAKE_FACTS = {
    CLASS_NAMES[0]: {
        "class_id": 0,
        "class_name": CLASS_NAMES[0],
        "plant": "Apple",
        "condition": "Apple scab",
        "is_healthy": False,
        "description": "SIMULATED TEST FACT.",
        "typical_visual_signs": ["SIMULATED sign"],
        "sources": [
            {"title": "Safe", "url": "https://example.org/a", "publisher": "Test"},
            {"title": "Unsafe", "url": "javascript:alert(1)"},
        ],
        "limitations": ["SIMULATED"],
        "internal_path": "/srv/secret/facts.json",
    }
}


@dataclass
class CaseSet:
    root: Path
    cases_file: Path
    retrieved: list[dict[str, Any]]
    images: dict[str, bytes] = field(default_factory=dict)  # case_id -> bytes


def build_case_set(tmp_path: Path, classes=(0, 0, 0), *, label: str = "") -> CaseSet:
    root = tmp_path / "raw" / "color"
    rows, retrieved, images = [], [], {}
    for n, class_id in enumerate(classes):
        class_name = CLASS_NAMES[class_id]
        relative = f"{class_name}/case_{n}.jpg"
        data = image_bytes((10 * n, 100, 40), fmt="JPEG", size=300, label=label)
        (root / class_name).mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes(data)
        case_id = hashlib.sha256(relative.encode()).hexdigest()
        rows.append(
            {
                "case_id": case_id,
                "relative_path": relative,
                "class_id": class_id,
                "class_name": class_name,
                "leaf_group": f"group-{n}",
                "image_sha256": hashlib.sha256(data).hexdigest(),
                "split": "train",
            }
        )
        retrieved.append(
            {"case_id": case_id, "class_id": class_id, "class_name": class_name, "cosine_similarity": 0.95 - n * 0.01}
        )
        images[case_id] = data
    cases_file = tmp_path / "cases.jsonl"
    cases_file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return CaseSet(root=root, cases_file=cases_file, retrieved=retrieved, images=images)


def make_components(case_set: CaseSet, **changes: Any) -> LoadedComponents:
    values: dict[str, Any] = {
        "model": OK,
        "case_index": OK,
        "policy_state": OK,
        "facts_state": OK,
        "attribution": OK,
        "runtime": FakeRuntime(),
        "score_type": "softmax_uncalibrated",
        "class_names": CLASS_NAMES,
        "index": FakeIndex(case_set.retrieved),
        "case_lookup": CaseLookup.load(case_set.cases_file, CLASS_NAMES),
        "reason_fn": FakeReason(),
        "policy": {"test_policy": True},
        "facts": FAKE_FACTS,
        "explain_fn": FakeExplain(),
    }
    values.update(changes)
    return LoadedComponents(**values)
