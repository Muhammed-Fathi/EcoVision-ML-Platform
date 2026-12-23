"""Faithful Grad-CAM overlays for the shared CP01 ``NeuralRuntime``.

PyTorch is imported lazily so legacy A1/A2/A3 imports remain torch-optional.
"""
from __future__ import annotations

from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_METHOD = "Grad-CAM"
_SIZE = (224, 224)  # NeuralRuntime contract: prepared input [1, 3, 224, 224].


def _result(status: str, class_id: int, reason: str | None, png: bytes | None = None) -> dict[str, Any]:
    return {"status": status, "overlay_png": png, "class_id": class_id,
            "method": _METHOD, "reason": reason}


def _safe_class_id(value: object) -> int:
    # bool is an int subclass, but is never a meaningful class index.
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return int(value)
    return -1


def _overlay_png(image: Image.Image, heatmap: np.ndarray, class_id: int) -> bytes:
    """Render on the 224x224 RGB input view, labelling method and target ID."""
    # CP00 runtime contract resizes to 224x224; mirror that geometry (no
    # center-crop). CP01's recorded transform remains authoritative at integration.
    base = image.convert("RGB").resize(_SIZE, resample=Image.Resampling.BILINEAR)
    # A compact, deterministic blue-to-red jet-like map; no plotting dependency.
    x = np.clip(heatmap.astype(np.float32), 0.0, 1.0)
    red = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    colors = np.rint(np.stack((red, green, blue), axis=-1) * 255).astype(np.uint8)
    color_image = Image.fromarray(colors, mode="RGB")
    blended = Image.blend(base, color_image, alpha=0.38).convert("RGB")
    draw = ImageDraw.Draw(blended)
    label = f"Grad-CAM | target class {class_id}"
    try:
        font = ImageFont.load_default()
        box = draw.textbbox((0, 0), label, font=font)
        pad = 4
        draw.rectangle((0, 0, box[2] + pad * 2, box[3] + pad * 2), fill=(0, 0, 0))
        draw.text((pad, pad), label, fill=(255, 255, 255), font=font)
    except (AttributeError, OSError):
        draw.text((4, 4), label, fill=(255, 255, 255))
    output = BytesIO()
    blended.save(output, format="PNG", optimize=False)
    return output.getvalue()


def explain(runtime: "NeuralRuntime", image: Image.Image, class_id: int) -> dict[str, Any]:
    """Explain one requested logit using the runtime's recorded CAM layer.

    Returns the exact CP00 v1 response keys. Invalid input and any unavailable
    attribution fail closed with no fabricated image. Callers must serialize
    access to the shared model: temporary hooks are not concurrency-safe.
    """
    cid = _safe_class_id(class_id)
    if not isinstance(image, Image.Image):
        return _result("unavailable", cid, "invalid_image: expected a PIL.Image.Image")
    if cid < 0:
        return _result("unavailable", cid, "invalid_class: class_id must be a non-negative integer")

    # Keep all imports of model framework inside this function: A1/A2/A3 may
    # import the package without installing PyTorch.
    try:
        import torch
    except ImportError:
        return _result("unavailable", cid, "torch_unavailable")

    layer = getattr(runtime, "cam_target_layer", None)
    model = getattr(runtime, "model", None)
    if layer is None or model is None:
        return _result("unavailable", cid, "model_artifact_unavailable: runtime or CAM target layer missing")

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    handle = None
    original_modes: list[tuple[torch.nn.Module, bool]] = []
    original_grads: list[tuple[torch.nn.Parameter, torch.Tensor | None]] = []
    try:
        class_names = getattr(runtime, "class_names", None)
        if class_names is not None and cid >= len(class_names):
            return _result("unavailable", cid, "invalid_class: class_id is outside the canonical class map")
        if not any(module is layer for module in model.modules()):
            return _result("unavailable", cid, "model_artifact_unavailable: CAM layer is not part of runtime.model")

        def capture(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
            if not isinstance(output, torch.Tensor) or output.ndim != 4:
                return output
            # Clone before downstream in-place activations (e.g. MobileNet
            # Hardswish) modify the hooked output. Clone remains differentiable.
            captured = output.clone()
            activations.append(captured)
            captured.register_hook(lambda grad: gradients.append(grad.detach().clone()))
            return captured

        handle = layer.register_forward_hook(capture)
        # Preserve every module's training/eval state. The runtime should
        # already be eval; temporarily enforce it for deterministic inference.
        original_modes = [(module, module.training) for module in model.modules()]
        original_grads = [
            (parameter, parameter.grad.detach().clone() if parameter.grad is not None else None)
            for parameter in model.parameters()
        ]
        model.eval()
        # inference_mode(False) is required when called under an outer
        # inference_mode; enable_grad alone does not restore autograd there.
        with torch.inference_mode(False), torch.enable_grad():
            tensor = runtime.prepare(image)
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 4 or tensor.shape[0] != 1:
                return _result("unavailable", cid, "invalid_image: runtime.prepare must return a single NCHW tensor")
            tensor = tensor.detach().requires_grad_(True)
            output = runtime.forward_tensor(tensor)
            if not isinstance(output, (tuple, list)) or len(output) < 1:
                return _result("unavailable", cid, "model_artifact_unavailable: forward_tensor returned no logits")
            logits = output[0]
            if not isinstance(logits, torch.Tensor) or logits.ndim != 2 or logits.shape[0] != 1:
                return _result("unavailable", cid, "model_artifact_unavailable: expected logits shaped [1, classes]")
            if cid >= logits.shape[1]:
                return _result("unavailable", cid, "invalid_class: class_id is outside the model logit range")
            if not bool(torch.isfinite(logits[0, cid]).item()):
                return _result("unavailable", cid, "missing_gradients: target logit is non-finite")
            if not activations:
                return _result("unavailable", cid, "missing_gradients: CAM layer did not produce spatial activations")
            if not logits[0, cid].requires_grad:
                return _result("unavailable", cid, "missing_gradients: target logit is detached from autograd")
            model.zero_grad(set_to_none=True)
            logits[0, cid].backward()

        if not gradients:
            return _result("unavailable", cid, "missing_gradients: target logit has no gradient at CAM layer")
        activation, gradient = activations[-1], gradients[-1]
        if activation.ndim != 4 or gradient.shape != activation.shape:
            return _result("unavailable", cid, "missing_gradients: incompatible activation and gradient shapes")
        if activation.shape[0] != 1 or activation.shape[-2] < 1 or activation.shape[-1] < 1:
            return _result("unavailable", cid, "degenerate_activation: empty or unsupported spatial activation")
        if not bool(torch.isfinite(activation).all().item()) or not bool(torch.isfinite(gradient).all().item()):
            return _result("unavailable", cid, "missing_gradients: non-finite activation or gradient")

        # Standard Grad-CAM: spatially average each channel's target-logit
        # gradient, weight actual feature maps, sum channels and apply ReLU.
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
        if not bool(torch.isfinite(cam).all().item()):
            return _result("unavailable", cid, "degenerate_activation: non-finite CAM")
        lo, hi = cam.amin(), cam.amax()
        span = float((hi - lo).item())
        if not np.isfinite(span) or span <= 1e-12:
            return _result("unavailable", cid, "degenerate_activation: constant or all-zero CAM")
        cam = (cam - lo) / (hi - lo)
        cam = torch.nn.functional.interpolate(cam, size=_SIZE[::-1], mode="bilinear", align_corners=False)
        heatmap = cam[0, 0].detach().cpu().numpy().astype(np.float32)
        if not np.isfinite(heatmap).all() or float(heatmap.max() - heatmap.min()) <= 1e-12:
            return _result("unavailable", cid, "degenerate_activation: normalized heatmap is constant")
        return _result("ok", cid, None, _overlay_png(image, heatmap, cid))
    except FileNotFoundError:
        return _result("unavailable", cid, "model_artifact_unavailable")
    except (ValueError, TypeError, RuntimeError, AttributeError, IndexError) as exc:
        # Do not expose environment paths or exception details in public reason.
        return _result("unavailable", cid, f"attribution_failed: {type(exc).__name__}")
    finally:
        if handle is not None:
            handle.remove()
        for module, was_training in original_modes:
            module.training = was_training
        if model is not None:
            try:
                model.zero_grad(set_to_none=True)
                for parameter, previous_grad in original_grads:
                    parameter.grad = previous_grad
            except (AttributeError, TypeError):
                pass
