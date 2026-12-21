"""Unit tests for src/compress.py (a tiny model, so they run on a CPU in seconds)."""

import numpy as np
import pytest

pytest.importorskip("tensorflow")

from src import compress  # noqa: E402  (needs TensorFlow)


def test_agreement():
    ref = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]])
    other = np.array([[0.8, 0.2], [0.3, 0.7], [0.4, 0.6]])
    result = compress.agreement(ref, other)
    assert result["same_prediction"] == pytest.approx(2 / 3)
    assert result["max_abs_prob_diff"] == pytest.approx(0.2)


def test_agreement_rejects_different_shapes():
    with pytest.raises(ValueError):
        compress.agreement(np.zeros((3, 2)), np.zeros((2, 2)))


def test_unknown_mode_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        compress.convert(tmp_path, "int4", tmp_path / "m.tflite")


@pytest.fixture
def tiny_model_dir(tmp_path):
    """A saved model with the same artefacts as models/, but only a few parameters."""
    import keras

    from src.predict import save_artifacts

    keras.utils.set_random_seed(0)
    inputs = keras.Input((8, 8, 3))
    x = keras.layers.RandomFlip()(inputs)  # like the in-model augmentation: must be off at inference
    x = keras.layers.Conv2D(4, 3, activation="relu")(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    outputs = keras.layers.Dense(3, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    config = {"data": {"image_size": [8, 8], "classes": ["a", "b", "c"]}}
    save_artifacts(model, config, tmp_path)
    return tmp_path, model


@pytest.mark.parametrize("mode", compress.MODES)
def test_converted_model_matches_keras(tiny_model_dir, tmp_path, mode):
    model_dir, model = tiny_model_dir
    path = compress.convert(model_dir, mode, tmp_path / f"{mode}.tflite")
    image = np.random.default_rng(0).random((8, 8, 3), dtype=np.float32)
    expected = model(image[None], training=False).numpy()[0]
    got = compress.TFLiteModel(path)(image)
    assert got.shape == (3,)
    assert got.sum() == pytest.approx(1.0, abs=1e-3)
    assert np.abs(got - expected).max() < (1e-5 if mode == "float32" else 0.05)
