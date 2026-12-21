"""Verify Model B and its experiment settings without downloading data or weights."""

import numpy as np
import pytest

keras = pytest.importorskip("keras")
tf = pytest.importorskip("tensorflow")

from src.config import load_config
from src.gradient_step import gradient_tape_step
from src.models import build_model
from src.train import parse_args


BASE_CONFIG = "configs/resnet50_frozen.yaml"


def test_resnet50_input_preprocessing_and_frozen_classifier(monkeypatch):
    original_resnet50 = keras.applications.ResNet50

    def resnet50_without_download(**kwargs):
        assert kwargs["weights"] == "imagenet"
        assert kwargs["include_top"] is False
        return original_resnet50(**{**kwargs, "weights": None})

    monkeypatch.setattr(keras.applications, "ResNet50", resnet50_without_download)
    model = build_model(load_config(BASE_CONFIG))
    backbone = model.get_layer("resnet50")

    assert model.input_shape == (None, 224, 224, 3)
    assert backbone.output_shape == (None, 7, 7, 2048)
    assert not backbone.trainable_weights
    assert model.count_params() == 23_850_887
    assert sum(np.prod(weight.shape) for weight in model.trainable_weights) == 263_175

    images = np.empty((1, 224, 224, 3), dtype=np.float32)
    images[...] = [1.0, 0.5, 0.0]
    preprocessing = keras.Model(model.input, model.get_layer("resnet_preprocessing").output)
    expected = keras.applications.resnet50.preprocess_input(images * 255.0)
    np.testing.assert_allclose(preprocessing(images).numpy(), expected, atol=1e-5)

    probabilities = model(images, training=False).numpy()
    assert probabilities.shape == (1, 7)
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), [1.0], atol=1e-6)


@pytest.mark.parametrize(
    ("file_name", "setting", "value"),
    [
        ("resnet50_frozen_head_64.yaml", "head_units", 64),
        ("resnet50_frozen_no_dropout.yaml", "dropout", 0.0),
    ],
)
def test_model_b_ablations_change_one_setting(file_name, setting, value):
    reference = load_config(BASE_CONFIG)
    variant = load_config(f"configs/{file_name}")
    assert variant["experiment"]["name"] != reference["experiment"]["name"]
    reference["experiment"]["name"] = variant["experiment"]["name"]
    reference["model"][setting] = value
    assert variant == reference


@pytest.mark.parametrize(
    ("flag", "wrong_path"),
    [("--save-weights", "weights.keras"), ("--save-history", "history.json")],
)
def test_artifact_extension_checked_before_training(flag, wrong_path, capsys):
    with pytest.raises(SystemExit) as exc_info:
        parse_args(["--config", BASE_CONFIG, flag, wrong_path])
    assert exc_info.value.code == 2
    assert flag in capsys.readouterr().err


def test_manual_step_reduces_loss_on_a_synthetic_batch():
    model = keras.Sequential([
        keras.Input(shape=(2,)),
        keras.layers.Dense(7, activation="softmax", kernel_initializer="zeros"),
    ])
    images = tf.constant([[1.0, 0.0], [0.0, 1.0]])
    labels = tf.one_hot([0, 1], depth=7)
    before, after = gradient_tape_step(model, keras.optimizers.SGD(0.1), images, labels)
    assert float(after) < float(before)
