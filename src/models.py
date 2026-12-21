"""Baselines and neural architectures.

``build_model`` picks the builder named by ``config["model"]["name"]``, so
a new architecture only needs a new function and one entry in
``MODEL_BUILDERS``.

Owners: Tech Lead (baselines and Model A), Model Architect (Models B and C).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import keras

from src.config import resolve_path


def _input_shape(config: dict) -> tuple[int, int, int]:
    """Image input shape ``(height, width, 3)`` from the config."""
    height, width = config["data"]["image_size"]
    return (int(height), int(width), 3)


def build_logreg_baseline(config: dict) -> keras.Model:
    """Learned baseline 1: multinomial logistic regression on pixels.

    Architecture: ``Input -> Flatten -> Dense(n_classes, softmax)``.
    No hidden layer, no Dropout — this is the simplest learned model; every
    later model must beat it.

    Hand parameter count (Dense = inputs × units + units) at 224×224×3 over
    7 classes: ``150528 × 7 + 7 = 1,053,703``. Check against
    ``model.summary()``; the count scales with ``data.image_size``.

    Args:
        config: The project configuration.

    Returns:
        An uncompiled Keras model with a 7-way softmax output.
    """
    n_classes = len(config["data"]["classes"])
    inputs = keras.Input(shape=_input_shape(config))
    outputs = keras.layers.Dense(n_classes, activation="softmax")(keras.layers.Flatten()(inputs))
    return keras.Model(inputs, outputs, name="logreg_baseline")


def build_mlp_baseline(config: dict) -> keras.Model:
    """Learned baseline 2: single-hidden-layer MLP on pixels.

    Architecture: ``Input -> Flatten -> Dense(128, relu) -> Dropout ->
    Dense(n_classes, softmax)``. Spec section 3.3 allows "a
    single-hidden-layer MLP" as the learned baseline.

    Hand parameter count at 224×224×3, 128 hidden units, 7 classes:
    ``150528 × 128 + 128 = 19,267,712`` for the hidden layer plus
    ``128 × 7 + 7 = 903`` for the output, ``19,268,615`` total.

    Args:
        config: The project configuration.

    Returns:
        An uncompiled Keras model with a 7-way softmax output.
    """
    n_classes = len(config["data"]["classes"])
    dropout = float(config["model"].get("dropout", 0.3))
    inputs = keras.Input(shape=_input_shape(config))
    x = keras.layers.Flatten()(inputs)
    x = keras.layers.Dense(128, activation="relu")(x)
    x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="mlp_baseline")


def build_custom_cnn(config: dict) -> keras.Model:
    """Model A: a small CNN trained from scratch (owner: Tech Lead).

    Architecture (all Conv2D ``3×3, same`` padding, ReLU; ``2×2`` max-pool):

    ``Input(224×224×3) -> [Conv32 -> Pool] -> [Conv64 -> Pool] ->
    [Conv128 -> Pool] -> Conv128 -> GlobalAveragePooling ->
    Dense128/ReLU -> Dropout -> Dense7/softmax``.

    Output shapes at 224×224: ``224²×32 -> 112²×32 -> 112²×64 -> 56²×64 ->
    56²×128 -> 28²×128 -> 28²×128 -> 128 -> 128 -> 7``.

    Hand parameter counts (Conv2D = (F×F×C_in + 1) × filters):

    - Conv1: ``(3×3×3 + 1) × 32 = 896``
    - Conv2: ``(3×3×32 + 1) × 64 = 18,496``
    - Conv3: ``(3×3×64 + 1) × 128 = 73,856``
    - Conv4: ``(3×3×128 + 1) × 128 = 147,584``
    - Dense128: ``128 × 128 + 128 = 16,512``
    - Output: ``128 × 7 + 7 = 903``
    - Total: ``258,247``. Must match ``model.summary()``.

    Justification: 3×3 kernels + pooling are the standard scratch-CNN recipe;
    GAP instead of a large Flatten keeps the head small so one run fits in
    <30 min on a free Colab GPU; Dropout + early stopping (see
    ``src/train.py``) regularise the majority-class overfit.

    Args:
        config: The project configuration.

    Returns:
        An uncompiled Keras model with a 7-way softmax output.
    """
    n_classes = len(config["data"]["classes"])
    dropout = float(config["model"].get("dropout", 0.3))
    inputs = keras.Input(shape=_input_shape(config))

    x = keras.layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = keras.layers.MaxPooling2D()(x)
    x = keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = keras.layers.MaxPooling2D()(x)
    x = keras.layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = keras.layers.MaxPooling2D()(x)
    x = keras.layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(128, activation="relu")(x)
    x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="custom_cnn")


def build_resnet50_frozen(config: dict, *, weights: str | None = "imagenet") -> keras.Model:
    """Build Model B with a frozen ResNet-50 backbone and a trainable classifier.

    Use weights=None to inspect the architecture or rebuild it to load a
    complete checkpoint without downloading the ImageNet weights first.
    """
    input_shape = _input_shape(config)
    backbone = keras.applications.ResNet50(
        include_top=False,
        weights=weights,
        input_shape=input_shape,
    )
    backbone.trainable = False

    inputs = keras.Input(shape=input_shape, dtype="float32", name="image")
    # Match Keras ResNet-50 preprocessing on RGB inputs scaled to [0, 1].
    # Built-in operations keep the exported model loadable in a fresh process.
    features = keras.ops.flip(inputs, axis=-1)
    features = keras.layers.Rescaling(
        scale=255.0,
        offset=(-103.939, -116.779, -123.68),
        name="resnet_preprocessing",
    )(features)
    features = backbone(features, training=False)
    features = keras.layers.GlobalAveragePooling2D(name="global_average_pool")(features)
    features = keras.layers.Dense(
        config["model"].get("head_units", 128), activation="relu", name="classifier_hidden"
    )(features)
    features = keras.layers.Dropout(config["model"]["dropout"], name="classifier_dropout")(features)
    outputs = keras.layers.Dense(
        len(config["data"]["classes"]), activation="softmax", name="class_probabilities"
    )(features)
    return keras.Model(inputs, outputs, name="ham10000_resnet50")


def build_resnet50_finetune(config: dict) -> keras.Model:
    """Load Model B's checkpoint and unfreeze the last residual block.

    The classifier remains trainable. Batch normalization and all earlier
    backbone layers stay frozen. The shared trainer compiles the model after
    these trainability settings have been applied.
    """
    checkpoint = config["model"].get("frozen_weights")
    if not checkpoint:
        raise ValueError("Set model.frozen_weights to a trained Model B checkpoint.")
    weights_path = resolve_path(checkpoint)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model B checkpoint not found at {weights_path}.")

    model = build_resnet50_frozen(config, weights=None)
    model.load_weights(weights_path)

    backbone = model.get_layer("resnet50")
    backbone.trainable = True
    for layer in backbone.layers:
        layer.trainable = layer.name.startswith("conv5_block3_") and isinstance(
            layer, keras.layers.Conv2D
        )

    return model


MODEL_BUILDERS: dict[str, Callable[[dict], keras.Model]] = {
    "logreg": build_logreg_baseline,
    "mlp": build_mlp_baseline,
    "custom_cnn": build_custom_cnn,
    "resnet50_frozen": build_resnet50_frozen,
    "resnet50_finetune": build_resnet50_finetune,
}


def build_model(config: dict) -> keras.Model:
    """Build the neural model named in ``config["model"]["name"]``.

    Args:
        config: The project configuration.

    Returns:
        An uncompiled Keras model.

    Raises:
        ValueError: If the model name is not in ``MODEL_BUILDERS``.
    """
    name = config["model"]["name"]
    if name not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(MODEL_BUILDERS)}.")
    return MODEL_BUILDERS[name](config)


def load_model_from_weights(config: dict, weights_path: str | Path) -> keras.Model:
    """Restore a complete checkpoint for inference and evaluation."""
    path = resolve_path(weights_path)
    if config["model"]["name"] in {"resnet50_finetune", "resnet50_frozen"}:
        model = build_resnet50_frozen(config, weights=None)
    else:
        model = build_model(config)
    model.load_weights(path)
    return model
