"""Make the deployed model smaller and faster, and measure what it costs.

The spec's bonus list includes "model-size and speed optimization with
measured results". This module converts the exported Keras model
(``final_model.keras``) to TensorFlow Lite in three ways:

* ``float32``       same numbers, TFLite runtime only (the reference),
* ``float16``       weights stored as 16-bit floats (about half the size),
* ``dynamic_int8``  weights stored as 8-bit integers (about a quarter).

Each converted model is scored on the **validation** split with exactly the
same image reading and preprocessing as training and ``src.predict``
(``src.data.load_image``), written like any other evaluation
(``experiments/eval/<name>_val/``), and timed on the CPU. The test split is
not allowed here: the compressed model is a deployment choice, so it is made
on validation like every other choice.

Usage::

    python -m src.compress --model-dir models/candidate                 # all three modes
    python -m src.compress --model-dir models/candidate --modes float16 --benchmark 50

Owner: Evaluation & Deployment Engineer.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from src.config import resolve_path

MODES = ("float32", "float16", "dynamic_int8")


def convert(model_dir: str | Path, mode: str, out_path: str | Path) -> Path:
    """Convert the exported model to a ``.tflite`` file.

    The converter traces the model in inference mode, so dropout and any
    augmentation layers are switched off, as in ``src.predict``. (Converting
    a hand-written ``tf.function`` instead gave NaN outputs for ResNet-50 in
    TF 2.21; ``from_keras_model`` reproduces the Keras probabilities.)

    Args:
        model_dir: Folder with ``final_model.keras`` and ``inference_config.json``.
        mode: One of :data:`MODES`.
        out_path: Where to write the ``.tflite`` file.

    Returns:
        ``out_path``.
    """
    import tensorflow as tf

    from src.predict import load_artifacts

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    model, _ = load_artifacts(model_dir)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if mode == "float16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    elif mode == "dynamic_int8":
        # No representative data: weights become int8, activations stay float.
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(converter.convert())
    return out_path


class TFLiteModel:
    """A converted model that predicts one preprocessed image at a time."""

    def __init__(self, path: str | Path, num_threads: int | None = None):
        """Load the ``.tflite`` file.

        Args:
            path: The ``.tflite`` file.
            num_threads: CPU threads for the interpreter (``None``: TFLite's default).
        """
        import tensorflow as tf

        self.interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=num_threads)
        self._input = self.interpreter.get_input_details()[0]["index"]
        # The Keras input has a free batch size; fix it to one image.
        shape = self.interpreter.get_input_details()[0]["shape"]
        self.interpreter.resize_tensor_input(self._input, [1, *shape[1:]])
        self.interpreter.allocate_tensors()
        self._output = self.interpreter.get_output_details()[0]["index"]

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Class probabilities of one preprocessed image ``(h, w, 3)``."""
        self.interpreter.set_tensor(self._input, np.asarray(image, dtype=np.float32)[None])
        self.interpreter.invoke()
        probs = self.interpreter.get_tensor(self._output)[0].copy()
        if not np.isfinite(probs).all():
            raise FloatingPointError("The converted model returned NaN or infinite probabilities.")
        return probs


def predict_split(model: TFLiteModel, frame, config: dict) -> np.ndarray:
    """Probabilities for every image of a split, read with ``src.data.load_image``.

    Args:
        model: The converted model.
        frame: Split metadata with an ``image_path`` column.
        config: The inference config (it holds the preprocessing settings).

    Returns:
        ``float32`` array ``(n_images, n_classes)``.
    """
    from src import data

    return np.stack([model(data.load_image(str(p), config).numpy()) for p in frame["image_path"]])


def benchmark(model: TFLiteModel, image_path: str, config: dict, n_runs: int = 50, warmup: int = 5) -> dict:
    """Time one prediction (image reading included, as in ``src.predict.benchmark``).

    Args:
        model: The converted model.
        image_path: Any image to predict repeatedly.
        config: The inference config.
        n_runs: Number of timed predictions.
        warmup: Number of untimed predictions first.

    Returns:
        ``{"mean_ms", "std_ms", "median_ms", "n_runs"}``.
    """
    from src import data

    def once():
        model(data.load_image(image_path, config).numpy())

    for _ in range(warmup):
        once()
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        once()
        times.append((time.perf_counter() - start) * 1000)
    return {"mean_ms": float(np.mean(times)), "std_ms": float(np.std(times)),
            "median_ms": float(np.median(times)), "n_runs": n_runs}


def agreement(reference: np.ndarray, other: np.ndarray) -> dict:
    """How closely a compressed model follows the original one.

    Args:
        reference: Probabilities of the original model ``(n, n_classes)``.
        other: Probabilities of the compressed model, same shape.

    Returns:
        ``{"same_prediction": share of images with the same predicted class,
        "max_abs_prob_diff": largest probability difference}``.
    """
    reference, other = np.asarray(reference), np.asarray(other)
    if reference.shape != other.shape:
        raise ValueError(f"Shapes differ: {reference.shape} vs {other.shape}")
    return {"same_prediction": float(np.mean(reference.argmax(1) == other.argmax(1))),
            "max_abs_prob_diff": float(np.abs(reference - other).max())}


def run(model_dir: str, modes: Sequence[str], reference: str | None, n_runs: int, out_dir: str) -> list[dict]:
    """Convert, score on validation, compare with the original and time each mode.

    Args:
        model_dir: Folder with the exported model.
        modes: Modes to try (see :data:`MODES`).
        reference: Evaluation folder of the original model on validation
            (its ``probabilities.npy`` is compared), or ``None``.
        n_runs: Timed predictions per mode.
        out_dir: Where the ``.tflite`` files and ``compression.json`` go.

    Returns:
        One result dictionary per mode.
    """
    from src.evaluate import evaluate_predictions, evaluation_splits
    from src.predict import load_artifacts

    _, config = load_artifacts(model_dir)
    class_names = config["data"]["classes"]
    val = evaluation_splits(config)["val"]
    y_true = val["dx"].map({c: i for i, c in enumerate(class_names)}).to_numpy(dtype=int)
    eval_root = resolve_path(config["paths"]["experiments_dir"]) / "eval"
    ref_probs = np.load(Path(reference) / "probabilities.npy") if reference else None
    keras_mb = (Path(model_dir) / "final_model.keras").stat().st_size / 1e6

    results = []
    for mode in modes:
        path = convert(model_dir, mode, Path(out_dir) / f"model_{mode}.tflite")
        model = TFLiteModel(path)
        probs = predict_split(model, val, config)
        name = f"tflite_{mode}"
        metrics = evaluate_predictions(y_true, probs, class_names, eval_root / f"{name}_val", name=name, metadata=val)
        result = {"mode": mode, "size_mb": path.stat().st_size / 1e6, "keras_size_mb": keras_mb,
                  "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"],
                  "cpu": benchmark(model, str(val["image_path"].iloc[0]), config, n_runs)}
        if ref_probs is not None:
            result.update(agreement(ref_probs, probs))
        print(json.dumps(result, indent=2), flush=True)
        results.append(result)
    Path(out_dir, "compression.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description="Compress the exported model and measure it on validation.")
    parser.add_argument("--model-dir", default="models", help="Folder with final_model.keras (default: models).")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES), help="Conversions to try.")
    parser.add_argument("--reference", default=None,
                        help="Evaluation folder of the original model on validation, to compare predictions.")
    parser.add_argument("--benchmark", type=int, default=50, help="Timed CPU predictions per mode.")
    parser.add_argument("--out-dir", default="experiments/compression", help="Where the .tflite files go.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    args = parse_args(argv)
    run(args.model_dir, args.modes, args.reference, args.benchmark, args.out_dir)


if __name__ == "__main__":
    main()
