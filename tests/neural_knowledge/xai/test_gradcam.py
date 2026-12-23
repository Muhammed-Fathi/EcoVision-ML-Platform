"""Grad-CAM contracts tested on deterministic synthetic runtime fixtures only."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import threading

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from src.neural_knowledge.xai.gradcam import explain  # noqa: E402


class FixtureCNN(torch.nn.Module):
    """Tiny differentiable two-class net whose two logits use separate regions."""

    def __init__(self):
        super().__init__()
        self.features = torch.nn.Conv2d(3, 2, kernel_size=1, bias=False)
        self.pool = torch.nn.AdaptiveAvgPool2d(1)
        self.classifier = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.features.weight.zero_()
            self.features.weight[0, 0, 0, 0] = 1.0
            self.features.weight[1, 1, 0, 0] = 1.0
            self.classifier.weight.copy_(torch.tensor([[1.0, -0.25], [-0.25, 1.0]]))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)).flatten(1))


class FixtureRuntime:
    def __init__(self, *, detach_logits=False, constant_cam=False, absent_layer=False):
        self.model = FixtureCNN()
        self.model.eval()
        self.cam_target_layer = self.model.features if not absent_layer else torch.nn.Identity()
        self.class_names = ("fixture-red", "fixture-green")
        self.detach_logits = detach_logits
        self.constant_cam = constant_cam

    def prepare(self, image):
        # Contract-shaped, deterministic tensor; synthetic only, not model preprocessing.
        rgb = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
        t = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).unsqueeze(0)
        if self.constant_cam:
            t.zero_()
        return t

    def forward_tensor(self, tensor):
        logits = self.model(tensor)
        if self.detach_logits:
            logits = logits.detach()
        embedding = torch.nn.functional.normalize(torch.ones((tensor.shape[0], 128)), dim=1)
        return logits, embedding

    def scores(self, logits):
        return logits.softmax(dim=1)


def patterned_image() -> Image.Image:
    a = np.zeros((224, 224, 3), dtype=np.uint8)
    a[32:128, 24:112, 0] = 255
    a[96:200, 112:208, 1] = 240
    a[20:30, 20:210, 2] = 180
    return Image.fromarray(a, "RGB")


def test_returns_png_for_requested_logit_and_canonical_contract_keys():
    result = explain(FixtureRuntime(), patterned_image(), 0)
    assert set(result) == {"status", "overlay_png", "class_id", "method", "reason"}
    assert result == {**result, "status": "ok", "class_id": 0, "method": "Grad-CAM", "reason": None}
    assert result["overlay_png"].startswith(b"\x89PNG\r\n\x1a\n")
    rendered = Image.open(BytesIO(result["overlay_png"]))
    assert rendered.size == (224, 224)
    assert rendered.format == "PNG"


def test_target_class_changes_actual_activation_attribution():
    image = patterned_image()
    a = explain(FixtureRuntime(), image, 0)
    b = explain(FixtureRuntime(), image, 1)
    assert a["status"] == b["status"] == "ok"
    map_a = np.asarray(Image.open(BytesIO(a["overlay_png"]))).astype(np.int16)
    map_b = np.asarray(Image.open(BytesIO(b["overlay_png"]))).astype(np.int16)
    # Independent target logits emphasize separate feature channels; the
    # class-dependent image overlays must therefore differ materially.
    assert np.mean(np.abs(map_a - map_b)) > 1.0


@pytest.mark.parametrize("bad", [None, object(), "image"])
def test_invalid_image_fails_closed(bad):
    result = explain(FixtureRuntime(), bad, 0)
    assert result["status"] == "unavailable"
    assert result["overlay_png"] is None
    assert result["reason"].startswith("invalid_image:")


@pytest.mark.parametrize("class_id", [-1, True, 2, 0.5, "0"])
def test_invalid_class_fails_closed(class_id):
    result = explain(FixtureRuntime(), patterned_image(), class_id)
    assert result["status"] == "unavailable"
    assert result["overlay_png"] is None


def test_detached_target_and_missing_spatial_activation_fail_without_fake_png():
    for runtime in (FixtureRuntime(detach_logits=True), FixtureRuntime(absent_layer=True)):
        result = explain(runtime, patterned_image(), 0)
        assert result["status"] == "unavailable"
        assert result["overlay_png"] is None
        assert result["reason"]


def test_constant_activation_map_fails_closed():
    result = explain(FixtureRuntime(constant_cam=True), patterned_image(), 0)
    assert result["status"] == "unavailable"
    assert result["overlay_png"] is None
    assert "degenerate_activation" in result["reason"]


def test_hooks_gradients_and_each_module_training_state_are_restored():
    runtime = FixtureRuntime()
    runtime.model.train()
    runtime.model.pool.eval()
    runtime.model.classifier.weight.grad = torch.full_like(runtime.model.classifier.weight, 0.125)
    old_grad = runtime.model.classifier.weight.grad.clone()
    before = [m.training for m in runtime.model.modules()]
    target = runtime.cam_target_layer
    hooks_before = (len(target._forward_hooks), len(target._forward_pre_hooks), len(target._backward_hooks))
    result = explain(runtime, patterned_image(), 0)
    assert result["status"] == "ok"
    assert [m.training for m in runtime.model.modules()] == before
    assert (len(target._forward_hooks), len(target._forward_pre_hooks), len(target._backward_hooks)) == hooks_before
    assert torch.equal(runtime.model.classifier.weight.grad, old_grad)
    assert runtime.model.features.weight.grad is None


def test_outer_no_grad_and_inference_mode_are_supported():
    runtime = FixtureRuntime()
    with torch.no_grad():
        no_grad_result = explain(runtime, patterned_image(), 0)
    with torch.inference_mode():
        inference_result = explain(runtime, patterned_image(), 1)
    assert no_grad_result["status"] == inference_result["status"] == "ok"


def test_missing_runtime_and_preprocessing_errors_have_explicit_unavailable_status():
    assert explain(object(), patterned_image(), 0)["status"] == "unavailable"

    class MissingArtifact(FixtureRuntime):
        def prepare(self, image):
            raise FileNotFoundError("private local path")

    failed = explain(MissingArtifact(), patterned_image(), 0)
    assert failed["status"] == "unavailable"
    assert failed["overlay_png"] is None
    assert failed["reason"] == "model_artifact_unavailable"
    assert "private local path" not in failed["reason"]


def test_serialized_synchronized_use_leaves_no_hooks_or_cross_request_state():
    runtime = FixtureRuntime()
    gate = threading.BoundedSemaphore(1)

    def call(index):
        with gate:
            return explain(runtime, patterned_image(), index % 2)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(call, range(8)))
    assert all(r["status"] == "ok" for r in results)
    assert len(runtime.cam_target_layer._forward_hooks) == 0
    assert all(p.grad is None for p in runtime.model.parameters())


def test_three_architecture_target_layer_contracts_are_spatial_and_differentiable():
    """Structural compatibility smoke checks; random weights are not qualified models."""
    torch.manual_seed(42)
    from torchvision.models import efficientnet_b0, mobilenet_v3_small

    architectures = [
        ("Custom CNN", FixtureCNN(), lambda model: model.features),
        ("MobileNetV3-Small", mobilenet_v3_small(weights=None), lambda model: model.features[-1][0]),
        ("EfficientNet-B0", efficientnet_b0(weights=None), lambda model: model.features[-1][0]),
    ]
    for _name, model, target_fn in architectures:
        target = target_fn(model)
        captured = []
        hook = target.register_forward_hook(lambda _m, _i, out: captured.append(out))
        model.eval()
        x = torch.randn(1, 3, 224, 224, requires_grad=True)
        if _name == "Custom CNN":
            logits = model(x)
        else:
            logits = model(x)
        logits.reshape(-1)[0].backward()
        hook.remove()
        assert captured and captured[0].ndim == 4
        assert captured[0].shape[-2] > 1 and captured[0].shape[-1] > 1
        assert captured[0].grad_fn is not None
