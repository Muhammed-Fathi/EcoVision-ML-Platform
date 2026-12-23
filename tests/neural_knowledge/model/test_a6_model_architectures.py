"""Architectures, class weighting, weight provenance and config rules."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.neural_knowledge.model.architectures import build_model, count_conv_linear_macs, count_parameters
from src.neural_knowledge.model.spec import ARCHITECTURES, CAM_TARGET_LAYERS
from src.neural_knowledge.model.training import TrainConfig, class_weights, training_phases
from src.neural_knowledge.model.weights import (
    PRETRAINED_SOURCES,
    WeightsUnavailableError,
    load_pretrained_state_dict,
    verify_weight_bytes,
)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_interface_shapes_unit_embedding_and_cam_gradient(architecture):
    torch.manual_seed(0)
    model = build_model(architecture).eval()
    assert not any(getattr(m, "inplace", False) for m in model.modules())
    activations = []
    handle = model.cam_target_layer.register_forward_hook(lambda _m, _i, out: activations.append(out))
    image = torch.randn(2, 3, 224, 224)
    logits, embedding = model.forward_with_embedding(image)
    handle.remove()
    assert logits.shape == (2, 38) and embedding.shape == (2, 128)
    assert torch.allclose(embedding.norm(dim=1), torch.ones(2), atol=1e-5)
    assert model.cam_target_layer is model.get_submodule(CAM_TARGET_LAYERS[architecture])
    assert activations[0].ndim == 4 and activations[0].shape[-2:] == (7, 7)
    gradient = torch.autograd.grad(logits[0, 3], activations[0])[0]
    assert gradient.abs().sum() > 0
    assert count_parameters(model) > 1_000_000 and count_conv_linear_macs(model) > 10_000_000


def test_frozen_backbone_keeps_weights_and_batchnorm_statistics():
    model = build_model("custom_cnn")
    model.set_backbone_frozen(True)
    model.train()
    before = {k: v.clone() for k, v in model.features.state_dict().items()}
    logits = model(torch.randn(4, 3, 64, 64))
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 3])).backward()
    assert all(p.grad is None for p in model.features.parameters())
    assert model.embedding.weight.grad is not None
    assert all(torch.equal(v, model.features.state_dict()[k]) for k, v in before.items())


def test_custom_cnn_rejects_pretrained_weights():
    with pytest.raises(ValueError):
        build_model("custom_cnn", pretrained_state_dict={})
    with pytest.raises(ValueError):
        build_model("resnet50")


def test_class_weights_use_training_counts_with_unit_mean():
    labels = [0] * 100 + [1] * 25 + [2] * 4
    for scheme in ("inverse", "sqrt_inverse", "effective_number"):
        weights = class_weights(labels, scheme, num_classes=3)
        assert weights[2] > weights[1] > weights[0]
        assert float(sum(weights[c] for c in labels) / len(labels)) == pytest.approx(1.0, rel=1e-5)
    assert torch.equal(class_weights(labels, "none", num_classes=3), torch.ones(3))


def test_pretrained_weights_are_never_substituted(tmp_path):
    source = PRETRAINED_SOURCES["mobilenet_v3_small"]
    with pytest.raises(WeightsUnavailableError):
        load_pretrained_state_dict(tmp_path, source)
    (tmp_path / source.filename).write_bytes(b"not the official file")
    with pytest.raises(WeightsUnavailableError):
        load_pretrained_state_dict(tmp_path, source)
    with pytest.raises(WeightsUnavailableError):
        verify_weight_bytes(b"other", source)


def test_config_rules_and_phases():
    with pytest.raises(ValueError):
        TrainConfig(architecture="efficientnet_b0", pretrained=False).validate()
    with pytest.raises(ValueError):
        TrainConfig(architecture="custom_cnn", train_images_per_class=10).validate()
    TrainConfig(architecture="mobilenet_v3_small", run_kind="smoke", pretrained=False).validate()
    head, finetune = training_phases(TrainConfig(architecture="mobilenet_v3_small"))
    assert head.frozen_backbone and not finetune.frozen_backbone
    assert finetune.backbone_lr < finetune.head_lr
    assert [p.name for p in training_phases(TrainConfig(architecture="custom_cnn"))] == ["scratch"]
