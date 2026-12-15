"""Deterministic image preprocessing and classical feature extraction (A3).

This module is the **single implementation** of the A3 preprocessing and feature
extraction pipeline. It is imported by the training notebook and by
``src.images.inference`` so that training features and inference features are
produced by exactly the same code path.

Design notes
------------
* Classical features only (no deep learning): HOG + HSV colour histograms +
  LBP/gray-level texture statistics.
* Config-driven: every parameter lives in :class:`FeatureConfig`. The config can
  be serialised to/from the ``input_schema`` block of ``metadata.json``.
  Inference validates the declared config explicitly — it never invents
  preprocessing parameters and never silently falls back to flattened RGB.
* Deterministic: decoding, RGB conversion, resizing and every feature are pure
  functions of the input pixels and the config (no randomness).
* Resource-aware: the original 256x256 image is resized to the configured
  working resolution immediately after decoding so that only small arrays are
  kept in memory; images are processed one at a time in batches.

Feature vector layout (default config, 64x64 working resolution)
----------------------------------------------------------------
==========  =====  ==========================================================
Block       Dims   Definition
==========  =====  ==========================================================
hog         1764   HOG on grayscale: 9 orientations, 8x8 px cells, 2x2 cells
                   per block, L2-Hys block normalisation.
hsv_h       12     Hue histogram (12 bins over [0, 1]), density-normalised.
hsv_s       8      Saturation histogram (8 bins over [0, 1]).
hsv_v       8      Value histogram (8 bins over [0, 1]).
lbp         10     Uniform LBP (P=8, R=1) histogram over bins 0..9.
gray_stats  6      mean, std, mean|dx|, mean|dy|, p05, p95 of the grayscale.
==========  =====  ==========================================================
Total       1808
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

FEATURE_EXTRACTION_NAME = "hog_color_texture"
FEATURE_EXTRACTION_VERSION = "v1"
SUPPORTED_EXTRACTORS = {FEATURE_EXTRACTION_NAME, "flatten_rgb"}

DEFAULT_IMAGE_SIZE = (64, 64)  # (width, height)
RESIZE_RESAMPLE_CHOICES = {"bilinear": "BILINEAR", "bicubic": "BICUBIC", "lanczos": "LANCZOS", "nearest": "NEAREST"}


@dataclass(frozen=True)
class FeatureConfig:
    """Explicit, serialisable configuration of the A3 preprocessing pipeline."""

    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE
    resize_resample: str = "bilinear"
    color_mode: str = "RGB"
    pixel_scale: float = 1.0 / 255.0

    hog_orientations: int = 9
    hog_pixels_per_cell: tuple[int, int] = (8, 8)
    hog_cells_per_block: tuple[int, int] = (2, 2)
    hog_block_norm: str = "L2-Hys"

    hsv_h_bins: int = 12
    hsv_s_bins: int = 8
    hsv_v_bins: int = 8

    lbp_points: int = 8
    lbp_radius: int = 1
    lbp_method: str = "uniform"
    lbp_bins: int = 10

    gray_stats_enabled: bool = True

    def validate(self) -> "FeatureConfig":
        width, height = self.image_size
        if width <= 0 or height <= 0:
            raise ValueError("image_size must contain positive integers.")
        if self.resize_resample not in RESIZE_RESAMPLE_CHOICES:
            raise ValueError(
                f"resize_resample must be one of {sorted(RESIZE_RESAMPLE_CHOICES)}; got {self.resize_resample!r}."
            )
        if self.color_mode != "RGB":
            raise ValueError(f"color_mode must be 'RGB'; got {self.color_mode!r}.")
        if self.pixel_scale <= 0:
            raise ValueError("pixel_scale must be positive.")
        if self.hog_orientations <= 0:
            raise ValueError("hog_orientations must be positive.")
        if min(self.hog_pixels_per_cell) <= 0 or min(self.hog_cells_per_block) <= 0:
            raise ValueError("HOG cell/block sizes must be positive.")
        if self.lbp_points <= 0 or self.lbp_radius <= 0:
            raise ValueError("LBP points/radius must be positive.")
        if self.hog_pixels_per_cell[0] * self.hog_cells_per_block[0] > width or self.hog_pixels_per_cell[1] * self.hog_cells_per_block[1] > height:
            raise ValueError("HOG block does not fit inside image_size.")
        return self

    # -- serialisation ---------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["image_size"] = list(self.image_size)
        data["hog_pixels_per_cell"] = list(self.hog_pixels_per_cell)
        data["hog_cells_per_block"] = list(self.hog_cells_per_block)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FeatureConfig":
        if not isinstance(data, dict):
            raise ValueError("Feature config must be a JSON object/dict.")
        cfg = cls(
            image_size=_pair(data, "image_size"),
            resize_resample=str(data["resize_resample"]),
            color_mode=str(data["color_mode"]),
            pixel_scale=float(data["pixel_scale"]),
            hog_orientations=int(data["hog_orientations"]),
            hog_pixels_per_cell=_pair(data, "hog_pixels_per_cell"),
            hog_cells_per_block=_pair(data, "hog_cells_per_block"),
            hog_block_norm=str(data["hog_block_norm"]),
            hsv_h_bins=int(data["hsv_h_bins"]),
            hsv_s_bins=int(data["hsv_s_bins"]),
            hsv_v_bins=int(data["hsv_v_bins"]),
            lbp_points=int(data["lbp_points"]),
            lbp_radius=int(data["lbp_radius"]),
            lbp_method=str(data["lbp_method"]),
            lbp_bins=int(data["lbp_bins"]),
            gray_stats_enabled=bool(data["gray_stats_enabled"]),
        )
        return cfg.validate()

    def config_sha256(self) -> str:
        """Stable digest of the configuration (used to bind feature caches)."""
        import hashlib
        import json

        payload = json.dumps(
            {"name": FEATURE_EXTRACTION_NAME, "version": FEATURE_EXTRACTION_VERSION, "config": self.to_dict()},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _pair(data: dict[str, Any], key: str) -> tuple[int, int]:
    value = data.get(key)
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"Feature config field {key!r} must be a [width, height] pair.")
    first, second = value
    if isinstance(first, bool) or isinstance(second, bool) or not isinstance(first, int) or not isinstance(second, int):
        raise ValueError(f"Feature config field {key!r} values must be integers.")
    return (int(first), int(second))


DEFAULT_FEATURE_CONFIG = FeatureConfig()


# --------------------------------------------------------------------------
# Feature-name / block metadata
# --------------------------------------------------------------------------


def feature_dimension(config: FeatureConfig = DEFAULT_FEATURE_CONFIG) -> int:
    """Exact output dimension for the given config."""
    config.validate()
    width, height = config.image_size
    cells_x = width // config.hog_pixels_per_cell[0]
    cells_y = height // config.hog_pixels_per_cell[1]
    blocks_x = cells_x - config.hog_cells_per_block[0] + 1
    blocks_y = cells_y - config.hog_cells_per_block[1] + 1
    if blocks_x <= 0 or blocks_y <= 0:
        raise ValueError("HOG configuration yields zero blocks for this image size.")
    hog_dim = (
        blocks_x
        * blocks_y
        * config.hog_cells_per_block[0]
        * config.hog_cells_per_block[1]
        * config.hog_orientations
    )
    color_dim = config.hsv_h_bins + config.hsv_s_bins + config.hsv_v_bins
    texture_dim = config.lbp_bins + (6 if config.gray_stats_enabled else 0)
    return hog_dim + color_dim + texture_dim


def feature_groups(config: FeatureConfig = DEFAULT_FEATURE_CONFIG) -> list[dict[str, Any]]:
    """Ordered feature block descriptors with [start, end) slice indices."""
    width, height = config.image_size
    cells_x = width // config.hog_pixels_per_cell[0]
    cells_y = height // config.hog_pixels_per_cell[1]
    blocks_x = cells_x - config.hog_cells_per_block[0] + 1
    blocks_y = cells_y - config.hog_cells_per_block[1] + 1
    hog_dim = (
        blocks_x
        * blocks_y
        * config.hog_cells_per_block[0]
        * config.hog_cells_per_block[1]
        * config.hog_orientations
    )
    groups: list[dict[str, Any]] = []
    start = 0

    def add(name: str, size: int, description: str) -> None:
        nonlocal start
        groups.append(
            {"name": name, "start": start, "end": start + size, "dim": size, "description": description}
        )
        start += size

    add(
        "hog",
        hog_dim,
        "HOG on grayscale (orientations=%d, pixels_per_cell=%s, cells_per_block=%s, block_norm=%s)"
        % (
            config.hog_orientations,
            config.hog_pixels_per_cell,
            config.hog_cells_per_block,
            config.hog_block_norm,
        ),
    )
    add("hsv_h", config.hsv_h_bins, "Hue histogram density (bins over [0,1])")
    add("hsv_s", config.hsv_s_bins, "Saturation histogram density (bins over [0,1])")
    add("hsv_v", config.hsv_v_bins, "Value histogram density (bins over [0,1])")
    add(
        "lbp",
        config.lbp_bins,
        "Uniform LBP (P=%d, R=%d) histogram over bins 0..%d"
        % (config.lbp_points, config.lbp_radius, config.lbp_bins - 1),
    )
    if config.gray_stats_enabled:
        add("gray_stats", 6, "[mean, std, mean|dx|, mean|dy|, p05, p95] of grayscale")
    return groups


# --------------------------------------------------------------------------
# Decoding / resizing
# --------------------------------------------------------------------------


def _pil():
    try:
        from PIL import Image  # local import keeps module import side-effect free
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Pillow is required for the A3 image pipeline.") from exc
    return Image


def _resample_enum(name: str):
    Image = _pil()
    return getattr(Image.Resampling, RESIZE_RESAMPLE_CHOICES[name])


def load_rgb_array(image: Any, config: FeatureConfig = DEFAULT_FEATURE_CONFIG) -> np.ndarray:
    """Decode any supported image input to a resized RGB float32 array in [0, 1].

    Accepted inputs: PIL image, numpy array (H, W), (H, W, 3) or (H, W, 4),
    file path (str / Path), raw image bytes. Invalid/corrupt inputs raise
    ``ValueError`` with a clear message.
    """
    Image = _pil()
    target_size = (int(config.image_size[0]), int(config.image_size[1]))
    resample = _resample_enum(config.resize_resample)

    if isinstance(image, Image.Image):
        pil = image
    elif isinstance(image, (str, Path)):
        path = Path(image)
        if not path.exists():
            raise ValueError(f"Image file not found: {path}")
        try:
            with Image.open(path) as handle:
                pil = handle.convert(config.color_mode)
        except Exception as exc:
            raise ValueError(f"Could not decode image file: {path}") from exc
    elif isinstance(image, (bytes, bytearray)):
        try:
            import io

            with Image.open(io.BytesIO(bytes(image))) as handle:
                pil = handle.convert(config.color_mode)
        except Exception as exc:
            raise ValueError("Could not decode image bytes.") from exc
    elif isinstance(image, np.ndarray):
        array = image
        if array.ndim == 2:
            array = np.stack([array] * 3, axis=-1)
        elif array.ndim == 3 and array.shape[2] == 4:
            array = array[..., :3]
        elif array.ndim != 3 or array.shape[2] != 3:
            raise ValueError(
                "numpy image array must be 2D (grayscale) or 3D with 3 or 4 channels (HWC)."
            )
        if array.dtype != np.uint8:
            if np.issubdtype(array.dtype, np.floating):
                if not np.all(np.isfinite(array)):
                    raise ValueError("numpy image array contains non-finite values.")
                max_value = float(array.max()) if array.size else 0.0
                min_value = float(array.min()) if array.size else 0.0
                if min_value < 0.0 or max_value > 255.0:
                    raise ValueError("numpy image array values must lie in [0, 255].")
                array = array.astype(np.uint8)
            else:
                array = array.astype(np.uint8)
        try:
            pil = Image.fromarray(array, mode="RGB")
        except Exception as exc:
            raise ValueError("Could not convert numpy array to an RGB image.") from exc
    else:
        raise TypeError(
            "image must be a PIL.Image.Image, numpy.ndarray, path (str/Path) or bytes."
        )

    if pil.mode != config.color_mode:
        pil = pil.convert(config.color_mode)
    resized = pil.resize(target_size, resample=resample)
    array = np.asarray(resized, dtype=np.float32) * np.float32(config.pixel_scale)
    if array.shape != (target_size[1], target_size[0], 3):
        raise ValueError(f"Unexpected decoded image shape: {array.shape}.")
    return array


# --------------------------------------------------------------------------
# Feature blocks
# --------------------------------------------------------------------------


def hog_block(rgb01: np.ndarray, config: FeatureConfig = DEFAULT_FEATURE_CONFIG) -> np.ndarray:
    """HOG descriptor computed on the grayscale version of ``rgb01``."""
    from skimage.color import rgb2gray
    from skimage.feature import hog as sk_hog

    gray = rgb2gray(rgb01)
    descriptor = sk_hog(
        gray,
        orientations=config.hog_orientations,
        pixels_per_cell=config.hog_pixels_per_cell,
        cells_per_block=config.hog_cells_per_block,
        block_norm=config.hog_block_norm,
        feature_vector=True,
    )
    return np.asarray(descriptor, dtype=np.float32)


def hsv_histogram_block(rgb01: np.ndarray, config: FeatureConfig = DEFAULT_FEATURE_CONFIG) -> np.ndarray:
    """Density-normalised HSV histograms (H, S, V)."""
    from skimage.color import rgb2hsv

    hsv = rgb2hsv(rgb01)
    blocks = []
    for channel, bins in (
        (hsv[..., 0], config.hsv_h_bins),
        (hsv[..., 1], config.hsv_s_bins),
        (hsv[..., 2], config.hsv_v_bins),
    ):
        hist, _ = np.histogram(channel, bins=bins, range=(0.0, 1.0))
        total = float(hist.sum())
        blocks.append(hist.astype(np.float32) / np.float32(total if total > 0 else 1.0))
    return np.concatenate(blocks).astype(np.float32)


def texture_block(rgb01: np.ndarray, config: FeatureConfig = DEFAULT_FEATURE_CONFIG) -> np.ndarray:
    """Uniform LBP histogram + grayscale statistics/gradient magnitudes."""
    from skimage.color import rgb2gray
    from skimage.feature import local_binary_pattern

    gray = rgb2gray(rgb01).astype(np.float32)
    gray_u8 = np.clip(gray * 255.0, 0.0, 255.0).astype(np.uint8)
    lbp_map = local_binary_pattern(
        gray_u8, P=config.lbp_points, R=config.lbp_radius, method=config.lbp_method
    )
    hist, _ = np.histogram(lbp_map, bins=config.lbp_bins, range=(0, config.lbp_bins))
    total = float(hist.sum())
    lbp_hist = hist.astype(np.float32) / np.float32(total if total > 0 else 1.0)
    if not config.gray_stats_enabled:
        return lbp_hist.astype(np.float32)

    grad_x = np.diff(gray, axis=1)
    grad_y = np.diff(gray, axis=0)
    stats = np.array(
        [
            float(gray.mean()),
            float(gray.std()),
            float(np.abs(grad_x).mean()),
            float(np.abs(grad_y).mean()),
            float(np.percentile(gray, 5)),
            float(np.percentile(gray, 95)),
        ],
        dtype=np.float32,
    )
    return np.concatenate([lbp_hist, stats]).astype(np.float32)


def extract_features_from_rgb01(
    rgb01: np.ndarray, config: FeatureConfig = DEFAULT_FEATURE_CONFIG
) -> np.ndarray:
    """Extract the full feature vector from an RGB float32 array in [0, 1]."""
    config.validate()
    if rgb01.ndim != 3 or rgb01.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {rgb01.shape}.")
    parts = [
        hog_block(rgb01, config),
        hsv_histogram_block(rgb01, config),
        texture_block(rgb01, config),
    ]
    vector = np.concatenate(parts).astype(np.float32)
    expected = feature_dimension(config)
    if vector.shape[0] != expected:
        raise ValueError(
            f"Feature extraction produced {vector.shape[0]} dims, expected {expected}."
        )
    if not np.all(np.isfinite(vector)):
        raise ValueError("Feature extraction produced non-finite values.")
    return vector


def extract_features(image: Any, config: FeatureConfig = DEFAULT_FEATURE_CONFIG) -> np.ndarray:
    """Full pipeline: decode -> RGB resize -> feature vector (float32)."""
    rgb01 = load_rgb_array(image, config)
    return extract_features_from_rgb01(rgb01, config)


def extract_feature_matrix(
    images: Iterable[Any], config: FeatureConfig = DEFAULT_FEATURE_CONFIG
) -> np.ndarray:
    """Extract features for a batch of image inputs into a (n, dim) float32 matrix."""
    vectors = [extract_features(image, config) for image in images]
    if not vectors:
        return np.zeros((0, feature_dimension(config)), dtype=np.float32)
    return np.stack(vectors, axis=0).astype(np.float32)


def flatten_rgb_feature(image: Any, image_size: Sequence[int] = (64, 64)) -> np.ndarray:
    """Legacy A0 ``flatten_rgb`` mode (kept for contract backward compatibility)."""
    rgb01 = load_rgb_array(image, FeatureConfig(image_size=(int(image_size[0]), int(image_size[1]))))
    return rgb01.flatten().astype(np.float32)


# --------------------------------------------------------------------------
# Metadata helpers (input_schema)
# --------------------------------------------------------------------------


def build_input_schema(config: FeatureConfig = DEFAULT_FEATURE_CONFIG) -> dict[str, Any]:
    """Build the ``input_schema`` block declared in ``models/images/metadata.json``."""
    config.validate()
    return {
        "input_type": "leaf_image",
        "image_size": list(config.image_size),
        "image_size_units": "[width, height] in pixels after deterministic resize",
        "color_mode": config.color_mode,
        "feature_extraction": FEATURE_EXTRACTION_NAME,
        "feature_extraction_version": FEATURE_EXTRACTION_VERSION,
        "feature_dimension": feature_dimension(config),
        "feature_groups": feature_groups(config),
        "feature_extraction_config": config.to_dict(),
        "accepted_inputs": [
            "image path (str or pathlib.Path)",
            "image bytes (bytes / bytearray)",
            "PIL.Image.Image",
            "numpy.ndarray (H,W) grayscale or (H,W,3)/(H,W,4) RGB(A)",
            "list of any of the above (batch)",
        ],
        "limits": {
            "max_input_bytes": 64 * 1024 * 1024,
            "max_image_pixels": 40_000_000,
        },
    }


def config_from_metadata(metadata: dict[str, Any]) -> FeatureConfig:
    """Extract and validate the FeatureConfig from model metadata.

    Raises ValueError when the mode is unsupported or the explicit config block
    is missing/invalid (no silent defaults).
    """
    if not isinstance(metadata, dict):
        raise ValueError("Metadata must be a JSON object/dict.")
    input_schema = metadata.get("input_schema")
    if not isinstance(input_schema, dict):
        raise ValueError("Metadata field 'input_schema' is required and must be an object/dict.")
    mode = input_schema.get("feature_extraction")
    if not isinstance(mode, str) or not mode.strip():
        raise ValueError(
            "Metadata field 'input_schema.feature_extraction' is required and must be a non-empty string."
        )
    if mode != FEATURE_EXTRACTION_NAME:
        raise ValueError(
            f"Metadata input_schema.feature_extraction={mode!r} is not the accepted A3 "
            f"feature mode {FEATURE_EXTRACTION_NAME!r}."
        )
    version = input_schema.get("feature_extraction_version", FEATURE_EXTRACTION_VERSION)
    if version != FEATURE_EXTRACTION_VERSION:
        raise ValueError(
            f"Unsupported feature_extraction_version {version!r}; expected {FEATURE_EXTRACTION_VERSION!r}."
        )
    raw_config = input_schema.get("feature_extraction_config")
    if not isinstance(raw_config, dict):
        raise ValueError(
            "Metadata field 'input_schema.feature_extraction_config' is required for "
            f"feature_extraction={mode!r} (explicit parameters; no silent defaults)."
        )
    required = set(FeatureConfig().to_dict().keys())
    missing = sorted(required - set(raw_config))
    if missing:
        raise ValueError(
            f"input_schema.feature_extraction_config is missing required keys: {missing}."
        )
    config = FeatureConfig.from_dict(raw_config).validate()
    image_size = input_schema.get("image_size")
    if image_size is not None and tuple(image_size) != tuple(config.image_size):
        raise ValueError(
            "input_schema.image_size does not match input_schema.feature_extraction_config.image_size "
            f"({image_size} vs {list(config.image_size)})."
        )
    declared_dim = input_schema.get("feature_dimension")
    if declared_dim is not None:
        actual_dim = feature_dimension(config)
        if int(declared_dim) != actual_dim:
            raise ValueError(
                f"input_schema.feature_dimension={declared_dim} does not match the configured "
                f"feature dimension {actual_dim}."
            )
    return config
