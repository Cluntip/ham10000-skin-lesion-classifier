"""Training entry point for the neural models.

Usage::

    python -m src.train --config configs/base.yaml
    python -m src.train --config configs/base.yaml --set train.batch_size=64 --seed 7

The script only ever touches the train and validation splits. The test split
is reserved for ``src/evaluate.py`` and is used once, at the end.

Owner: Tech Lead (entry point). Experiment logging and learning-curve plots
are added by the Experimentation Engineer.
"""

from __future__ import annotations

import argparse
from time import perf_counter
from typing import Sequence

import keras
import numpy as np
import pandas as pd

from src import data, models, tracking
from src.config import load_config, resolve_path, set_seed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments.

    Args:
        argv: Argument list; ``None`` means ``sys.argv[1:]``.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Train one experiment configuration.")
    parser.add_argument("--config", required=True, help="Path to a YAML file in configs/.")
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="Override config values, e.g. --set train.learning_rate=0.0001",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override experiment.seed.")
    parser.add_argument("--author", default=None, help="Who runs it (default: $EXPERIMENT_AUTHOR or git user).")
    parser.add_argument("--notes", default="", help="Remark stored in the experiment log.")
    parser.add_argument("--factor", help="Dotted config key varied in this experiment.")
    parser.add_argument(
        "--validation-report", action="store_true",
        help="Log validation precision, recall, F1 and support for each class.",
    )
    parser.add_argument("--no-log", action="store_true", help="Do not record this run in experiments/.")
    parser.add_argument(
        "--save-weights", metavar="PATH", help="Save trained weights to a .weights.h5 file."
    )
    parser.add_argument(
        "--save-history", metavar="PATH", help="Save per-epoch training and validation metrics to CSV."
    )
    args = parser.parse_args(argv)
    if args.save_weights is not None and not args.save_weights.endswith(".weights.h5"):
        parser.error("--save-weights requires a path ending in .weights.h5")
    if args.save_history is not None and not args.save_history.endswith(".csv"):
        parser.error("--save-history requires a path ending in .csv")
    return args


def build_optimizer(train_cfg: dict) -> keras.optimizers.Optimizer:
    """Create the optimizer named in the config.

    Args:
        train_cfg: The ``train`` section of the config.

    Returns:
        A Keras optimizer.

    Raises:
        ValueError: If the optimizer name is unknown.
    """
    name = train_cfg["optimizer"]
    lr = train_cfg["learning_rate"]
    if name == "sgd":
        return keras.optimizers.SGD(learning_rate=lr)
    if name == "sgd_momentum":
        return keras.optimizers.SGD(learning_rate=lr, momentum=train_cfg["momentum"])
    if name == "adam":
        return keras.optimizers.Adam(learning_rate=lr)
    raise ValueError(f"Unknown optimizer {name!r}; use sgd, sgd_momentum or adam.")


def build_callbacks(train_cfg: dict) -> list[keras.callbacks.Callback]:
    """Create the training callbacks.

    Early stopping monitors the validation loss and restores the best weights.

    Args:
        train_cfg: The ``train`` section of the config.

    Returns:
        The list of callbacks passed to ``model.fit``.
    """
    return [
        EpochTimer(),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=train_cfg["early_stopping_patience"],
            restore_best_weights=True,
        ),
    ]


class EpochTimer(keras.callbacks.Callback):
    """Record wall time for each training epoch, including validation."""

    def on_epoch_begin(self, epoch, logs=None):
        """Start the clock for this epoch."""
        self.started = perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        """Add the epoch's duration to the logs as ``epoch_seconds``."""
        logs["epoch_seconds"] = perf_counter() - self.started


def train(config: dict) -> tuple[keras.Model, keras.callbacks.History]:
    """Train one model on the train split and validate on the validation split.

    Args:
        config: A configuration loaded with :func:`src.config.load_config`.

    Returns:
        The trained model and its Keras training history.
    """
    set_seed(config["experiment"]["seed"])
    train_cfg = config["train"]

    data_cfg = config["data"]
    augment_in_model = data_cfg.get("input_pipeline") == "cached" and data_cfg["augmentation"]
    datasets = data.make_datasets(config, splits=("train", "val"), augment_in_model=augment_in_model)
    model = models.build_model(config)
    fit_model = model
    if augment_in_model:
        augmentation = data.training_augmentation(config["experiment"]["seed"])
        fit_model = keras.Model(model.input, model(augmentation(model.input)), name=model.name)

    optimizer = build_optimizer(train_cfg)

    def compile_model(target):
        """Compile ``target`` with the configured optimizer, cross-entropy and macro-F1."""
        target.compile(
            optimizer=optimizer,
            loss="categorical_crossentropy",
            metrics=["accuracy", keras.metrics.F1Score(average="macro", name="macro_f1")],
        )

    compile_model(fit_model)
    class_weight = data.compute_class_weights(config) if data_cfg["class_weights"] else None
    history = fit_model.fit(
        datasets["train"],
        validation_data=datasets["val"],
        epochs=train_cfg["epochs"],
        callbacks=build_callbacks(train_cfg),
        class_weight=class_weight,
    )
    if fit_model is not model:
        # Keep the original classifier graph and checkpoint layout for inference.
        compile_model(model)
        history.set_model(model)
        model.history = history
    return model, history


def validation_class_metrics(model: keras.Model, config: dict) -> dict[str, float]:
    """Score the restored classifier on the unaugmented validation split."""
    from sklearn.metrics import precision_recall_fscore_support

    classes = config["data"]["classes"]
    validation = data.make_datasets(config, splits=("val",))["val"]
    targets, predictions = [], []
    for images, labels in validation:
        targets.append(np.argmax(labels, axis=1))
        predictions.append(np.argmax(model(images, training=False), axis=1))

    scores = precision_recall_fscore_support(
        np.concatenate(targets), np.concatenate(predictions),
        labels=range(len(classes)), zero_division=0,
    )
    return {
        f"val_{metric}_{label}": float(value)
        for metric, values in zip(("precision", "recall", "f1", "support"), scores, strict=True)
        for label, value in zip(classes, values, strict=True)
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point: load the config, train, log the run and save outputs.

    Every run is recorded in ``experiments/`` (run record, learning curves and
    the experiment table) with :func:`src.tracking.log_run`, unless
    ``--no-log`` is given. ``--save-history`` and ``--save-weights`` also
    write the history CSV and the trained weights to the given paths.
    """
    args = parse_args(argv)
    config = load_config(args.config, args.set)
    if args.seed is not None:
        config["experiment"]["seed"] = args.seed
    if args.factor is not None:
        tracking.get_by_path(config, args.factor)

    with tracking.Timer() as timer:
        model, history = train(config)

    metrics = validation_class_metrics(model, config) if args.validation_report else None
    if not args.no_log:
        tracking.log_run(
            config,
            model=model,
            history=history.history,
            metrics=metrics,
            train_time_s=timer.seconds,
            config_file=args.config,
            author=args.author,
            factor=args.factor,
            notes=args.notes,
        )
    elif metrics is not None:
        print(pd.Series(metrics).to_string())

    if args.save_history is not None:
        history_path = resolve_path(args.save_history)
        history_path.parent.mkdir(parents=True, exist_ok=True)
        epochs = [epoch + 1 for epoch in history.epoch]
        pd.DataFrame(history.history, index=epochs).to_csv(history_path, index_label="epoch")

    if args.save_weights is not None:
        weights_path = resolve_path(args.save_weights)
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        model.save_weights(weights_path)


if __name__ == "__main__":
    main()
