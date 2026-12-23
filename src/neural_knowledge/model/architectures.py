"""The three compared architectures behind one embedding-classifier interface.

``features``   spatial feature extractor (its last module is the Grad-CAM layer)
``pre_head``   pooling (+ the pretrained 576->1024 layer for MobileNetV3)
``embedding``  learned projection to 128-d, then L2 normalisation
``classifier`` cosine classifier with a learned scale, so the classifier
               decides in the same geometry that cosine retrieval searches

In-place operations are disabled everywhere so that forward/backward hooks
(Grad-CAM) never hit autograd in-place errors.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from .spec import ARCHITECTURES, CAM_TARGET_LAYERS, EMBEDDING_DIM, NUM_CLASSES

INITIAL_LOGIT_SCALE = 16.0
MAX_LOGIT_SCALE = 64.0


class CosineClassifier(nn.Module):
    """``logits = s * cos(class_weight, embedding)`` for unit-norm embeddings."""

    def __init__(self, in_features: int, num_classes: int, initial_scale: float = INITIAL_LOGIT_SCALE):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.log_scale = nn.Parameter(torch.tensor(math.log(initial_scale)))

    @property
    def scale(self) -> torch.Tensor:
        return self.log_scale.clamp(max=math.log(MAX_LOGIT_SCALE)).exp()

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.scale * F.linear(embedding, F.normalize(self.weight, dim=1))


class EmbeddingClassifier(nn.Module):
    def __init__(
        self,
        *,
        architecture: str,
        features: nn.Sequential,
        pre_head: nn.Module,
        pre_head_dim: int,
        num_classes: int = NUM_CLASSES,
        embedding_dim: int = EMBEDDING_DIM,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.architecture = architecture
        self.features = features
        self.pre_head = pre_head
        self.dropout = nn.Dropout(dropout)
        self.embedding = nn.Linear(pre_head_dim, embedding_dim)
        self.classifier = CosineClassifier(embedding_dim, num_classes)
        self.cam_layer_name = CAM_TARGET_LAYERS[architecture]
        self._backbone_frozen = False

    def forward_with_embedding(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.pre_head(self.features(x))
        embedding = F.normalize(self.embedding(self.dropout(hidden)), dim=1, eps=1e-12)
        return self.classifier(embedding), embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_embedding(x)[0]

    @property
    def cam_target_layer(self) -> nn.Module:
        return self.get_submodule(self.cam_layer_name)

    def backbone_parameters(self) -> list[nn.Parameter]:
        return [*self.features.parameters(), *self.pre_head.parameters()]

    def head_parameters(self) -> list[nn.Parameter]:
        return [*self.embedding.parameters(), *self.classifier.parameters()]

    def set_backbone_frozen(self, frozen: bool) -> None:
        """Freeze weights *and* BatchNorm running statistics of the backbone."""
        self._backbone_frozen = frozen
        for parameter in self.backbone_parameters():
            parameter.requires_grad_(not frozen)
        self.train(self.training)

    def train(self, mode: bool = True) -> "EmbeddingClassifier":
        super().train(mode)
        if self._backbone_frozen:
            self.features.eval()
            self.pre_head.eval()
        return self


class _ConvBNReLU(nn.Sequential):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(),
        )


class _ResidualDown(nn.Module):
    """Two 3x3 convolutions (first with stride 2) plus an average-pool shortcut."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv1 = _ConvBNReLU(c_in, c_out, stride=2)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.shortcut = nn.Sequential(
            nn.AvgPool2d(2, ceil_mode=True),
            nn.Conv2d(c_in, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn2(self.conv2(self.conv1(x))) + self.shortcut(x))


def _custom_cnn_backbone() -> tuple[nn.Sequential, nn.Module, int]:
    features = nn.Sequential(
        _ConvBNReLU(3, 32, stride=2),  # 112x112
        _ResidualDown(32, 48),  # 56x56
        _ResidualDown(48, 96),  # 28x28
        _ResidualDown(96, 160),  # 14x14
        _ResidualDown(160, 256),  # 7x7
    )
    for module in features.modules():
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
    pre_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
    return features, pre_head, 256


def _torchvision_backbone(
    architecture: str, pretrained_state_dict: Mapping[str, Any] | None
) -> tuple[nn.Sequential, nn.Module, int]:
    from torchvision.models import efficientnet_b0, mobilenet_v3_small

    factory = mobilenet_v3_small if architecture == "mobilenet_v3_small" else efficientnet_b0
    reference = factory(weights=None)
    if pretrained_state_dict is not None:
        # strict=True proves the checkpoint matches this exact architecture.
        reference.load_state_dict(pretrained_state_dict, strict=True)
    pool = [nn.AdaptiveAvgPool2d(1), nn.Flatten(1)]
    if architecture == "mobilenet_v3_small":
        hidden_layer, activation = reference.classifier[0], reference.classifier[1]
        return reference.features, nn.Sequential(*pool, hidden_layer, activation), hidden_layer.out_features
    return reference.features, nn.Sequential(*pool), reference.classifier[1].in_features


def _disable_inplace(module: nn.Module) -> None:
    for child in module.modules():
        if getattr(child, "inplace", False):
            child.inplace = False


def build_model(
    architecture: str,
    *,
    num_classes: int = NUM_CLASSES,
    embedding_dim: int = EMBEDDING_DIM,
    dropout: float = 0.2,
    pretrained_state_dict: Mapping[str, Any] | None = None,
) -> EmbeddingClassifier:
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {architecture!r}; expected one of {ARCHITECTURES}.")
    if architecture == "custom_cnn":
        if pretrained_state_dict is not None:
            raise ValueError("The custom CNN is trained from scratch; no pretrained weights exist.")
        features, pre_head, pre_head_dim = _custom_cnn_backbone()
    else:
        features, pre_head, pre_head_dim = _torchvision_backbone(architecture, pretrained_state_dict)
    model = EmbeddingClassifier(
        architecture=architecture,
        features=features,
        pre_head=pre_head,
        pre_head_dim=pre_head_dim,
        num_classes=num_classes,
        embedding_dim=embedding_dim,
        dropout=dropout,
    )
    _disable_inplace(model)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def count_conv_linear_macs(model: nn.Module, input_size: int = 224) -> int:
    """Multiply-accumulates of Conv2d/Linear layers for one image (approximate)."""
    total = 0
    handles = []

    def conv_hook(module: nn.Conv2d, _inputs: Any, output: torch.Tensor) -> None:
        nonlocal total
        kernel = module.kernel_size[0] * module.kernel_size[1]
        total += int(output.shape[2] * output.shape[3] * output.shape[1] * kernel * module.in_channels // module.groups)

    def linear_hook(module: nn.Linear, _inputs: Any, output: torch.Tensor) -> None:
        nonlocal total
        total += module.in_features * module.out_features

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook))
    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        with torch.no_grad():
            model(torch.zeros(1, 3, input_size, input_size, device=device))
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    cosine = model.classifier.weight.numel() if isinstance(model, EmbeddingClassifier) else 0
    return total + cosine
