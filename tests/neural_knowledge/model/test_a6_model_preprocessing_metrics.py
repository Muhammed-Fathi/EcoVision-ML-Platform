"""Preprocessing geometry/metadata and validation metrics (no torch)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from src.neural_knowledge.model.metrics import compute_metrics, expected_calibration_error, fit_temperature, softmax
from src.neural_knowledge.model.preprocessing import IMAGENET_MEAN, IMAGENET_STD, PreprocessingError, PreprocessSpec

SPEC = PreprocessSpec()


def test_metadata_round_trip_is_strict():
    metadata = SPEC.to_metadata()
    assert PreprocessSpec.from_metadata(metadata) == SPEC
    for change in ({"extra": 1}, {"type": "center_crop"}, {"exif_transpose": True}, {"std": [0, 1, 1]},
                   {"mean": [float("nan"), 0, 0]}, {"input_size": 256}):
        with pytest.raises(PreprocessingError):
            PreprocessSpec.from_metadata({**metadata, **change})


def test_whole_image_is_kept_without_cropping():
    image = Image.new("RGB", (640, 320), (0, 0, 0))
    image.paste((255, 0, 0), (600, 280, 640, 320))  # bottom-right corner marker
    view = SPEC.view(image)
    assert view.size == (224, 224) and view.mode == "RGB"
    assert view.getpixel((223, 223))[0] > 200 and view.getpixel((0, 0)) == (0, 0, 0)


def test_view_matches_plain_full_image_resize_used_for_overlays():
    """CP03 draws heatmaps on a full-image bilinear resize; keep that alignment."""
    rng = np.random.default_rng(1)
    image = Image.fromarray(rng.integers(0, 256, size=(333, 517, 3), dtype=np.uint8), mode="RGB")
    expected = image.convert("RGB").resize((224, 224), resample=Image.Resampling.BILINEAR)
    assert np.array_equal(np.asarray(SPEC.view(image)), np.asarray(expected))


@pytest.mark.parametrize("mode", ["RGBA", "L", "P", "CMYK"])
def test_modes_are_converted_to_rgb(mode):
    array = SPEC.to_array(Image.new(mode, (50, 30)))
    assert array.shape == (3, 224, 224) and array.dtype == np.float32 and np.isfinite(array).all()


def test_normalisation_values():
    array = SPEC.to_array(Image.new("RGB", (256, 256), (255, 128, 0)))
    for channel, value in enumerate((255, 128, 0)):
        expected = (value / 255.0 - IMAGENET_MEAN[channel]) / IMAGENET_STD[channel]
        assert array[channel].mean() == pytest.approx(expected, abs=1e-5)


def test_invalid_inputs_fail():
    with pytest.raises(TypeError):
        SPEC.view(np.zeros((10, 10, 3)))
    with pytest.raises(PreprocessingError):
        SPEC.view(Image.new("1", (6400, 6300)))


def test_metrics_known_values():
    names = ["a", "b", "c"]
    result = compute_metrics(np.array([0, 0, 1, 1, 2, 2]), np.array([0, 0, 1, 0, 2, 1]), names)
    assert result["accuracy"] == pytest.approx(4 / 6)
    assert result["balanced_accuracy"] == pytest.approx((1.0 + 0.5 + 0.5) / 3)
    assert result["macro_f1"] == pytest.approx((0.8 + 0.5 + 2 / 3) / 3)
    assert [row["support"] for row in result["per_class"]] == [2, 2, 2]
    assert np.asarray(result["confusion_matrix"]).sum() == 6


def test_temperature_scaling_softens_overconfident_logits():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 5, size=2000)
    predictions = np.where(rng.random(2000) < 0.7, labels, (labels + 1) % 5)
    logits = np.eye(5)[predictions] * 12.0  # ~100% confident, ~70% right
    report = fit_temperature(logits, labels)
    assert report["temperature"] > 1.0 and report["adopted"]
    assert report["ece_calibrated"] < report["ece_uncalibrated"]
    assert expected_calibration_error(softmax(logits), labels) == pytest.approx(report["ece_uncalibrated"])
