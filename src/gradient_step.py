"""Manual training step for the Model Architect's GradientTape demonstration."""

import keras
import tensorflow as tf


def gradient_tape_step(
    model: keras.Model,
    optimizer: keras.optimizers.Optimizer,
    images: tf.Tensor,
    labels: tf.Tensor,
) -> tuple[tf.Tensor, tf.Tensor]:
    """Update a model on one training batch and return comparable before/after losses.

    Labels are one-hot encoded in the configured class order. The update uses
    training mode. Both reported losses use inference mode on the same batch
    so Dropout does not randomize the comparison.
    """
    loss_fn = keras.losses.CategoricalCrossentropy()
    before = loss_fn(labels, model(images, training=False))
    with tf.GradientTape() as tape:
        predictions = model(images, training=True)
        loss = loss_fn(labels, predictions)

    variables = model.trainable_weights
    gradients = tape.gradient(loss, variables)
    optimizer.apply_gradients(zip(gradients, variables))
    after = loss_fn(labels, model(images, training=False))
    return before, after
