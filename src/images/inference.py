"""Inference entry point for the EcoVision plant-disease image classification project (A3).

Contract (see docs/INTERFACE_CONTRACT.md):
- Exposes `predict(input_data, *, model_path=None, metadata_path=None)`.
- Accepts an image path (str/Path), bytes, PIL.Image.Image, or numpy.ndarray.
- Returns a dict with project/model_name/predictions/n.
- Raises FileNotFoundError when the trained artifact or required metadata is missing.
- Raises ValueError/TypeError for invalid input, metadata, or unsupported preprocessing config.

No trained model is shipped in A0. This module becomes fully operational once A3
produces `models/images/best_model.joblib` and `models/images/metadata.json`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import io
import json

PROJECT_NAME = "images"
EXPECTED_TASK_TYPES = {"image_classification", "multiclass_classification"}
DEFAULT_MODEL_PATH = Path("models/images/best_model.joblib")
DEFAULT_METADATA_PATH = Path("models/images/metadata.json")
SUPPORTED_FEATURE_EXTRACTION = {"flatten_rgb", "hog_color_texture"}

# Safety limits for untrusted image inputs (used unless metadata overrides them).
DEFAULT_MAX_INPUT_BYTES = 64 * 1024 * 1024  # 64 MiB per image payload
DEFAULT_MAX_IMAGE_PIXELS = 40_000_000  # decoded pixel budget (e.g. ~6300x6300)


def _repo_root() -> Path:
    # src/images/inference.py -> src/images -> src -> repo root
    return Path(__file__).resolve().parents[2]


def _resolve_path(path: str | Path | None, default: Path) -> Path:
    if path is None:
        return _repo_root() / default
    p = Path(path)
    return p if p.is_absolute() else (_repo_root() / p)


def _load_metadata(metadata_path: Path) -> dict[str, Any]:
    if not metadata_path.exists():
        raise FileNotFoundError(
            "Image metadata file not found. "
            f"Expected: {metadata_path}. "
            "A3 must export 'models/images/metadata.json' alongside the trained model "
            "(see docs/INTERFACE_CONTRACT.md)."
        )
    try:
        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Image metadata file is not valid JSON: {metadata_path}. "
            "Re-export metadata.json from the A3 training workflow."
        ) from exc
    if not isinstance(metadata, dict):
        raise ValueError(f"Image metadata must be a JSON object/dict: {metadata_path}.")
    return metadata


def _require_non_empty_string(metadata: dict[str, Any], field: str) -> str:
    value = metadata.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Metadata field '{field}' is required and must be a non-empty string."
        )
    return value


def _require_dict(metadata: dict[str, Any], field: str) -> dict[str, Any]:
    value = metadata.get(field)
    if not isinstance(value, dict):
        raise ValueError(f"Metadata field '{field}' is required and must be an object/dict.")
    return value


def _validate_image_size(value: Any) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(
            "Metadata field 'input_schema.image_size' is required and must be a [width, height] pair."
        )
    width, height = value
    if not isinstance(width, int) or not isinstance(height, int) or isinstance(width, bool) or isinstance(height, bool):
        raise ValueError(
            "Metadata field 'input_schema.image_size' values must be integers (width, height)."
        )
    if width <= 0 or height <= 0:
        raise ValueError(
            "Metadata field 'input_schema.image_size' values must be positive integers."
        )
    return (width, height)


def _validate_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    project = _require_non_empty_string(metadata, "project")
    if project != PROJECT_NAME:
        raise ValueError(
            f"Metadata project mismatch: expected {PROJECT_NAME!r}, got {project!r}."
        )

    task_type = _require_non_empty_string(metadata, "task_type")
    if task_type not in EXPECTED_TASK_TYPES:
        raise ValueError(
            "Metadata task_type mismatch: expected one of "
            f"{sorted(EXPECTED_TASK_TYPES)!r}, got {task_type!r}."
        )

    _require_non_empty_string(metadata, "model_name")
    _require_non_empty_string(metadata, "target")
    input_schema = _require_dict(metadata, "input_schema")
    _require_dict(metadata, "output_schema")

    _validate_image_size(input_schema.get("image_size"))
    feature_extraction = input_schema.get("feature_extraction")
    if not isinstance(feature_extraction, str) or not feature_extraction.strip():
        raise ValueError(
            "Metadata field 'input_schema.feature_extraction' is required and must be a non-empty string."
        )
    if feature_extraction not in SUPPORTED_FEATURE_EXTRACTION:
        raise ValueError(
            "Unsupported input_schema.feature_extraction value "
            f"{feature_extraction!r}. Supported by this inference module: "
            f"{sorted(SUPPORTED_FEATURE_EXTRACTION)!r}. "
            "Update src/images/inference.py to match the A3 training implementation."
        )
    if feature_extraction == "hog_color_texture":
        # Validate the explicit, complete feature configuration declared in metadata.
        # config_from_metadata raises ValueError when the config block is missing,
        # incomplete, inconsistent with image_size, or has an unknown feature dimension.
        from .features import config_from_metadata

        config_from_metadata(metadata)
    elif feature_extraction == "flatten_rgb":
        # Legacy A0 mode used by the foundation contract tests only. It never has an
        # explicit config block; the trained A3 model declares hog_color_texture.
        pass

    has_class_names = isinstance(metadata.get("class_names"), list) and len(metadata.get("class_names")) > 0
    has_class_label_map = isinstance(metadata.get("class_label_map"), dict) and len(metadata.get("class_label_map")) > 0
    if not has_class_names and not has_class_label_map:
        raise ValueError(
            "Metadata must provide 'class_names' (list) or 'class_label_map' (object) "
            "for image classification inference."
        )
    return metadata


def _input_limits(metadata: dict[str, Any] | None = None) -> tuple[int, int]:
    """Return (max_input_bytes, max_image_pixels) from metadata limits or defaults."""
    max_bytes = DEFAULT_MAX_INPUT_BYTES
    max_pixels = DEFAULT_MAX_IMAGE_PIXELS
    if isinstance(metadata, dict):
        input_schema = metadata.get("input_schema")
        if isinstance(input_schema, dict):
            limits = input_schema.get("limits")
            if isinstance(limits, dict):
                candidate_bytes = limits.get("max_input_bytes")
                candidate_pixels = limits.get("max_image_pixels")
                if isinstance(candidate_bytes, int) and not isinstance(candidate_bytes, bool) and candidate_bytes > 0:
                    max_bytes = candidate_bytes
                if isinstance(candidate_pixels, int) and not isinstance(candidate_pixels, bool) and candidate_pixels > 0:
                    max_pixels = candidate_pixels
    return max_bytes, max_pixels


def _check_pixel_budget(width: int, height: int, max_image_pixels: int, source: str) -> None:
    if width <= 0 or height <= 0:
        raise ValueError(f"Image has invalid dimensions {width}x{height} ({source}).")
    if width * height > max_image_pixels:
        raise ValueError(
            f"Image is too large: {width}x{height} = {width * height} pixels exceeds the "
            f"configured limit of {max_image_pixels} pixels ({source}). "
            "Downscale the image before calling predict()."
        )


def _load_pil_image(
    value: Any,
    *,
    max_input_bytes: int = DEFAULT_MAX_INPUT_BYTES,
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
):
    """Load a single image input into a PIL RGB Image.

    Oversized payloads (bytes or decoded pixels) are rejected with ``ValueError``
    before a full decode is attempted.
    """
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Pillow is required for image inference. Install project dependencies first."
        ) from exc

    if isinstance(value, Image.Image):
        _check_pixel_budget(value.size[0], value.size[1], max_image_pixels, "PIL image")
        return value.convert("RGB")

    if isinstance(value, (str, Path)):
        path = Path(value)
        if not path.exists():
            raise ValueError(f"Image file not found: {path}")
        try:
            file_size = path.stat().st_size
        except OSError as exc:
            raise ValueError(f"Could not stat image file: {path}") from exc
        if file_size > max_input_bytes:
            raise ValueError(
                f"Image file is too large: {file_size} bytes exceeds the configured limit "
                f"of {max_input_bytes} bytes ({path})."
            )
        try:
            with Image.open(path) as img:
                width, height = img.size
                _check_pixel_budget(width, height, max_image_pixels, str(path))
                return img.convert("RGB")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Could not read image file: {path}") from exc

    if isinstance(value, (bytes, bytearray)):
        if len(value) > max_input_bytes:
            raise ValueError(
                f"Image bytes are too large: {len(value)} bytes exceeds the configured limit "
                f"of {max_input_bytes} bytes."
            )
        try:
            with Image.open(io.BytesIO(value)) as img:
                width, height = img.size
                _check_pixel_budget(width, height, max_image_pixels, "image bytes")
                return img.convert("RGB")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("Could not decode image bytes.") from exc

    try:
        import numpy as np
    except ImportError:
        np = None  # type: ignore[assignment]

    if np is not None and isinstance(value, np.ndarray):
        if value.ndim not in (2, 3) or (value.ndim == 3 and value.shape[2] not in (3, 4)):
            raise ValueError("numpy image array must be (H,W), (H,W,3) or (H,W,4).")
        _check_pixel_budget(int(value.shape[0]), int(value.shape[1]), max_image_pixels, "numpy array")
        if not (np.issubdtype(value.dtype, np.integer) or np.issubdtype(value.dtype, np.floating)):
            raise ValueError("numpy image array must contain numeric pixel values in [0, 255].")
        if not np.all(np.isfinite(value)) or np.any(value < 0) or np.any(value > 255):
            raise ValueError("numpy image array must contain finite pixel values in [0, 255].")
        try:
            return Image.fromarray(value.astype(np.uint8)).convert("RGB")
        except Exception as exc:
            raise ValueError("Could not convert numpy array to image.") from exc

    raise TypeError(
        "input_data must be a path (str/Path), bytes, PIL.Image.Image, numpy.ndarray, "
        "or a list of these for image inference."
    )


def _normalize_input(input_data: Any, metadata: dict[str, Any] | None = None) -> list:
    """Return a list of PIL images (validated against the safety limits)."""
    max_bytes, max_pixels = _input_limits(metadata)
    if isinstance(input_data, list):
        if not input_data:
            raise ValueError("input_data list is empty.")
        return [
            _load_pil_image(item, max_input_bytes=max_bytes, max_image_pixels=max_pixels)
            for item in input_data
        ]
    return [_load_pil_image(input_data, max_input_bytes=max_bytes, max_image_pixels=max_pixels)]


def _preprocess_images(images: list, metadata: dict[str, Any]):
    """Convert images to a numeric feature matrix for classical-ML inference.

    Preprocessing is driven by metadata.input_schema (explicit, no silent defaults).
    Supported feature_extraction modes:
    - "hog_color_texture": the exact A3 training pipeline (src.images.features),
      validated against the explicit ``feature_extraction_config`` block.
    - "flatten_rgb": legacy A0 mode (resize, RGB, [0,1], flatten) kept for the
      foundation contract tests only; never used as a fallback for hog models.
    """
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "numpy is required for image inference. Install project dependencies first."
        ) from exc

    input_schema = _require_dict(metadata, "input_schema")
    image_size = _validate_image_size(input_schema.get("image_size"))
    feature_extraction = input_schema.get("feature_extraction")

    if feature_extraction == "hog_color_texture":
        from .features import config_from_metadata, extract_features

        config = config_from_metadata(metadata)
        if tuple(config.image_size) != tuple(image_size):
            raise ValueError(
                "input_schema.image_size does not match the feature extraction config: "
                f"{image_size} vs {list(config.image_size)}."
            )
        vectors = [extract_features(img, config) for img in images]
        features = np.stack(vectors, axis=0).astype(np.float32)
        declared_dim = input_schema.get("feature_dimension")
        if declared_dim is not None and int(features.shape[1]) != int(declared_dim):
            raise ValueError(
                f"Feature extraction produced dimension {features.shape[1]} but metadata "
                f"declares feature_dimension={declared_dim}."
            )
        return features

    if feature_extraction == "flatten_rgb":
        vectors = []
        for img in images:
            resized = img.convert("RGB").resize(image_size)
            arr = np.asarray(resized, dtype="float32") / 255.0
            vectors.append(arr.flatten())
        return np.stack(vectors, axis=0)

    # _validate_metadata should have caught this already; keep a defensive guard.
    raise ValueError(
        f"Unsupported input_schema.feature_extraction value {feature_extraction!r}."
    )


def _to_jsonable(value: Any) -> Any:
    """Convert numpy/scalar values to plain Python types."""
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def _class_key(value: Any) -> str:
    """Stable string key for comparing class identifiers across JSON/numpy/python types."""
    value = _to_jsonable(value)
    return str(value)


def _resolve_class_labels(metadata: dict[str, Any], model_classes: list[Any]) -> list[str]:
    """Resolve display labels in model.classes_ order.

    Rules (C04):
    - model.classes_ ordering is authoritative.
    - If class_label_map is provided, it must explicitly map every model class.
    - If class_names is provided without class_label_map, it is accepted only when it
      is identical to model.classes_ (same values in same order). A same-length list
      with different values is ambiguous and rejected.
    """
    if not model_classes:
        raise ValueError("Model classes are empty; cannot resolve class labels.")

    model_keys = [_class_key(c) for c in model_classes]
    if len(set(model_keys)) != len(model_keys):
        raise ValueError("Model classes contain duplicate identifiers.")

    class_label_map = metadata.get("class_label_map")
    if class_label_map is not None:
        if not isinstance(class_label_map, dict) or not class_label_map:
            raise ValueError(
                "Metadata field 'class_label_map' must be a non-empty object mapping class IDs to labels."
            )
        normalized_map: dict[str, str] = {}
        for raw_key, raw_label in class_label_map.items():
            key = _class_key(raw_key)
            if not isinstance(raw_label, str) or not raw_label.strip():
                raise ValueError(
                    f"class_label_map value for key {raw_key!r} must be a non-empty string label."
                )
            if key in normalized_map:
                raise ValueError(f"class_label_map contains duplicate key after normalization: {key!r}.")
            normalized_map[key] = raw_label

        unknown = [k for k in normalized_map if k not in set(model_keys)]
        if unknown:
            raise ValueError(
                "class_label_map contains keys that do not match model.classes_: "
                f"{unknown}. Model classes: {model_classes!r}"
            )
        missing = [c for c, k in zip(model_classes, model_keys) if k not in normalized_map]
        if missing:
            raise ValueError(
                "class_label_map is missing entries for model.classes_: "
                f"{missing!r}. Every model class must be mapped explicitly."
            )

        labels = [normalized_map[k] for k in model_keys]
        if len(set(labels)) != len(labels):
            raise ValueError("class_label_map produces duplicate display labels, which is ambiguous.")
        return labels

    class_names = metadata.get("class_names")
    if isinstance(class_names, list) and class_names:
        if len(class_names) != len(model_classes):
            raise ValueError(
                "Metadata 'class_names' length does not match model.classes_. "
                f"len(class_names)={len(class_names)}, len(model.classes_)={len(model_classes)}."
            )
        names_as_keys = [_class_key(n) for n in class_names]
        if names_as_keys != model_keys:
            raise ValueError(
                "Metadata 'class_names' differs from model.classes_ ordering/values. "
                "Provide an explicit 'class_label_map' mapping each model class ID to its "
                "human-readable label. "
                f"model.classes_={model_classes!r}, class_names={class_names!r}"
            )
        return [str(n) if not isinstance(n, str) else n for n in class_names]

    raise ValueError(
        "Metadata must provide 'class_label_map' or 'class_names' compatible with model.classes_."
    )


def _validate_probabilities(probabilities: Any, model_classes: list[Any]) -> list[list[float]]:
    """Validate predict_proba output and return plain Python rows."""
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "numpy is required for image inference. Install project dependencies first."
        ) from exc

    arr = np.asarray(probabilities)
    if arr.ndim != 2:
        raise ValueError(
            f"predict_proba must return a 2D array; got shape {arr.shape!r}."
        )
    if arr.shape[1] != len(model_classes):
        raise ValueError(
            "predict_proba column count does not match model.classes_. "
            f"got {arr.shape[1]} columns but {len(model_classes)} classes."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("predict_proba returned non-finite values (NaN/Inf).")
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError("predict_proba returned values outside [0, 1].")
    row_sums = arr.sum(axis=1)
    if not np.all(np.isclose(row_sums, 1.0, atol=1e-6)):
        raise ValueError(
            "predict_proba rows do not sum to 1 within tolerance. "
            f"Row sums: {row_sums.tolist()!r}"
        )
    return [[float(v) for v in row] for row in arr]


def predict(
    input_data: Any,
    *,
    model_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
) -> dict[str, Any]:
    """Predict plant-disease class(es) for the given image input.

    Parameters
    ----------
    input_data:
        Image path (str/Path), bytes, PIL.Image.Image, numpy.ndarray, or a list of these.
    model_path:
        Optional override for the serialized model artifact path.
    metadata_path:
        Optional override for the metadata JSON path.

    Returns
    -------
    dict
        {
          "project": "images",
          "model_name": <str>,
          "predictions": [{"label": <str>, "confidence": <float|null>}, ...],
          "n": <int>
        }

    Confidence is returned only when the model exposes a genuine predict_proba()
    probability output. For models without predict_proba (e.g. decision_function-only
    or plain predict), confidence is null. Decision-function scores are never converted
    into fabricated probabilities.
    """
    resolved_model_path = _resolve_path(model_path, DEFAULT_MODEL_PATH)
    resolved_metadata_path = _resolve_path(metadata_path, DEFAULT_METADATA_PATH)

    if not resolved_model_path.exists():
        raise FileNotFoundError(
            "Image classification model artifact not found. "
            f"Expected: {resolved_model_path}. "
            "Train the A3 notebook and export the best model to "
            "'models/images/best_model.joblib' (see docs/INTERFACE_CONTRACT.md)."
        )

    metadata = _validate_metadata(_load_metadata(resolved_metadata_path))
    images = _normalize_input(input_data, metadata)
    features = _preprocess_images(images, metadata)

    try:
        import joblib
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "joblib is required for image inference. Install project dependencies first."
        ) from exc

    model = joblib.load(resolved_model_path)
    preds = model.predict(features)

    if not hasattr(model, "classes_"):
        raise ValueError(
            "Image classification model must expose 'classes_' for safe class-label alignment."
        )
    model_classes = [_to_jsonable(c) for c in list(model.classes_)]
    labels = _resolve_class_labels(metadata, model_classes)
    class_key_to_index = {_class_key(class_id): idx for idx, class_id in enumerate(model_classes)}
    class_key_to_label = {_class_key(class_id): label for class_id, label in zip(model_classes, labels)}
    class_key_to_name = {_class_key(class_id): class_key for class_id, class_key in zip(model_classes, model_classes)}

    # Optional per-class detail table (plant / disease / healthy / class id) declared
    # in metadata. When present it must cover every model class explicitly.
    class_details = metadata.get("class_details")
    normalized_details: dict[str, dict[str, Any]] | None = None
    if class_details is not None:
        if not isinstance(class_details, dict) or not class_details:
            raise ValueError(
                "Metadata field 'class_details' must be a non-empty object keyed by model class."
            )
        normalized_details = {_class_key(k): v for k, v in class_details.items()}
        missing_detail = [key for key in class_key_to_name.values() if key not in normalized_details]
        if missing_detail:
            raise ValueError(
                "Metadata field 'class_details' is missing entries for model classes: "
                f"{missing_detail}."
            )

    probabilities: list[list[float]] | None = None
    if hasattr(model, "predict_proba"):
        probabilities = _validate_probabilities(model.predict_proba(features), model_classes)

    predictions: list[dict[str, Any]] = []
    for i, raw_pred in enumerate(list(preds)):
        pred_value = _to_jsonable(raw_pred)
        key = _class_key(pred_value)
        if key not in class_key_to_index:
            raise ValueError(
                f"Model prediction {pred_value!r} is not present in model.classes_ {model_classes!r}."
            )

        confidence: float | None = None
        if probabilities is not None:
            confidence = float(probabilities[i][class_key_to_index[key]])

        entry: dict[str, Any] = {
            "label": class_key_to_label[key],
            "confidence": confidence,
        }
        if normalized_details is not None:
            detail = normalized_details[key]
            if not isinstance(detail, dict):
                raise ValueError(
                    f"Metadata 'class_details' entry for {key!r} must be an object/dict."
                )
            entry["class_id"] = detail.get("class_id", class_key_to_index[key])
            entry["class_name"] = key
            entry["plant"] = detail.get("plant")
            entry["disease"] = detail.get("disease")
            entry["is_healthy"] = detail.get("is_healthy")
        predictions.append(entry)

    return {
        "project": PROJECT_NAME,
        "model_name": metadata["model_name"],
        "predictions": predictions,
        "n": len(images),
    }
