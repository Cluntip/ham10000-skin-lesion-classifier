"""Verify the checkpoint handoff and Model C's trainable layers."""

import numpy as np
import pytest

keras = pytest.importorskip("keras")
tf = pytest.importorskip("tensorflow")

from src.config import load_config
from src.models import build_model, build_resnet50_frozen, load_model_from_weights
from src.train import build_optimizer


CONFIG = "configs/resnet50_finetune.yaml"


def test_model_c_requires_an_existing_model_b_checkpoint(tmp_path):
    """Report the required setting and missing files before building ResNet-50."""
    config = load_config(CONFIG)
    with pytest.raises(ValueError, match="model.frozen_weights"):
        build_model(config)

    config["model"]["frozen_weights"] = tmp_path / "missing.weights.h5"
    with pytest.raises(FileNotFoundError, match="missing.weights.h5"):
        build_model(config)


def test_model_c_loads_model_b_and_fine_tunes_only_the_last_block(tmp_path):
    """Start with identical predictions and update only the selected weights."""
    keras.utils.set_random_seed(42)
    config = load_config(CONFIG, ["data.image_size=[32, 32]"])
    frozen = build_resnet50_frozen(config, weights=None)
    checkpoint = tmp_path / "model_b.weights.h5"
    frozen.save_weights(checkpoint)

    images = tf.random.uniform((2, 32, 32, 3))
    expected = frozen(images, training=False).numpy()
    config["model"]["frozen_weights"] = checkpoint
    model = build_model(config)
    backbone = model.get_layer("resnet50")

    np.testing.assert_allclose(model(images, training=False).numpy(), expected, atol=1e-6)
    assert model.count_params() == 23_850_887
    assert sum(int(np.prod(weight.shape)) for weight in model.trainable_weights) == 4_722_695
    assert {layer.name for layer in backbone.layers if layer.trainable_weights} == {
        "conv5_block3_1_conv",
        "conv5_block3_2_conv",
        "conv5_block3_3_conv",
    }
    assert all(
        not layer.trainable
        for layer in backbone.layers
        if isinstance(layer, keras.layers.BatchNormalization)
    )

    earlier_kernel = backbone.get_layer("conv1_conv").kernel
    last_kernel = backbone.get_layer("conv5_block3_3_conv").kernel
    moving_mean = backbone.get_layer("conv5_block3_3_bn").moving_mean
    classifier_kernel = model.get_layer("class_probabilities").kernel
    earlier_before, last_before, mean_before, classifier_before = (
        weight.numpy() for weight in (earlier_kernel, last_kernel, moving_mean, classifier_kernel)
    )

    model.compile(
        optimizer=build_optimizer(config["train"]),
        loss="categorical_crossentropy",
    )
    loss = model.train_on_batch(images, tf.one_hot([0, 1], depth=7))

    assert np.isfinite(loss)
    np.testing.assert_array_equal(earlier_kernel.numpy(), earlier_before)
    np.testing.assert_array_equal(moving_mean.numpy(), mean_before)
    assert not np.array_equal(last_kernel.numpy(), last_before)
    assert not np.array_equal(classifier_kernel.numpy(), classifier_before)

    fine_tuned = tmp_path / "model_c.weights.h5"
    model.save_weights(fine_tuned)
    checkpoint.unlink()
    reloaded = load_model_from_weights(config, fine_tuned)
    np.testing.assert_allclose(
        reloaded(images, training=False).numpy(),
        model(images, training=False).numpy(),
        atol=1e-6,
    )
