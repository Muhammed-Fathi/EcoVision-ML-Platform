"""Deterministic inference preprocessing shared by training-time validation,
``NeuralRuntime.prepare`` and (through it) Grad-CAM.

Geometry: the **whole image** is resampled once (bilinear) to
``input_size`` x ``input_size``; nothing is cropped, so a heatmap computed on
the network input maps back onto the original image by plain resizing. Every
train and validation image checked is 256x256, for which this is a uniform
downscale (test images are not opened). Other shapes are stretched. Like the
legacy A3 inference path, EXIF orientation is not applied.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from .spec import INPUT_SIZE

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MAX_INPUT_PIXELS = 40_000_000  # same decoded-pixel budget as legacy A3

_METADATA_KEYS = {"type", "input_size", "interpolation", "mean", "std", "color_mode", "pixel_scale", "exif_transpose"}


class PreprocessingError(ValueError):
    """Raised for invalid preprocessing configuration or image input."""


@dataclass(frozen=True)
class PreprocessSpec:
    input_size: int = INPUT_SIZE
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD

    def to_metadata(self) -> dict[str, Any]:
        return {
            "type": "resize",
            "input_size": self.input_size,
            "interpolation": "bilinear",
            "mean": list(self.mean),
            "std": list(self.std),
            "color_mode": "RGB",
            "pixel_scale": "uint8/255",
            "exif_transpose": False,
        }

    @classmethod
    def from_metadata(cls, data: Any) -> "PreprocessSpec":
        if not isinstance(data, dict) or set(data) != _METADATA_KEYS:
            raise PreprocessingError(f"preprocessing must contain exactly {sorted(_METADATA_KEYS)}.")
        if (
            data["type"] != "resize"
            or data["interpolation"] != "bilinear"
            or data["color_mode"] != "RGB"
            or data["pixel_scale"] != "uint8/255"
            or data["exif_transpose"] is not False
            or data["input_size"] != INPUT_SIZE
        ):
            raise PreprocessingError("Unsupported preprocessing configuration.")
        for key in ("mean", "std"):
            values = data[key]
            if (
                not isinstance(values, list)
                or len(values) != 3
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
            ):
                raise PreprocessingError(f"{key} must be three finite numbers.")
        if min(data["std"]) <= 0:
            raise PreprocessingError("std values must be positive.")
        return cls(
            input_size=data["input_size"],
            mean=tuple(float(v) for v in data["mean"]),
            std=tuple(float(v) for v in data["std"]),
        )

    def load_rgb(self, image: Image.Image) -> Image.Image:
        """RGB copy of a PIL image after the input-size check."""
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL.Image.Image.")
        width, height = image.size
        if width <= 0 or height <= 0 or width * height > MAX_INPUT_PIXELS:
            raise PreprocessingError(f"Unsupported image size {width}x{height}.")
        return image.convert("RGB")

    def view(self, image: Image.Image) -> Image.Image:
        """The exact ``input_size`` RGB view fed to the network (before normalization)."""
        return self.load_rgb(image).resize((self.input_size, self.input_size), resample=Image.Resampling.BILINEAR)

    def normalize(self, view: Image.Image) -> np.ndarray:
        """CHW float32 array from an RGB view of size ``input_size``."""
        if view.mode != "RGB" or view.size != (self.input_size, self.input_size):
            raise PreprocessingError("normalize() expects an RGB view of the model input size.")
        array = np.asarray(view, dtype=np.float32) / 255.0
        array = (array - np.asarray(self.mean, dtype=np.float32)) / np.asarray(self.std, dtype=np.float32)
        return np.ascontiguousarray(array.transpose(2, 0, 1))

    def to_array(self, image: Image.Image) -> np.ndarray:
        return self.normalize(self.view(image))
