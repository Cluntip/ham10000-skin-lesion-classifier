"""Evaluate frozen HAM10000 classifiers on a separate dermoscopy cohort."""

from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from src.config import load_config, resolve_path
from src.evaluate import compute_metrics, plot_confusion_matrix


def load_manifest(path: Path, class_names: list[str]) -> list[dict[str, str]]:
    """Require all configured classes and one image per distinct lesion."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if {row["dx"] for row in rows} != set(class_names):
        raise ValueError("The external manifest must cover the configured class set.")
    if any(
        re.fullmatch(r"ISIC_\d{7}", row["image_id"]) is None or not row["lesion_id"]
        for row in rows
    ):
        raise ValueError("The external manifest contains an invalid image or lesion ID.")
    for column in ("image_id", "lesion_id"):
        if len({row[column] for row in rows}) != len(rows):
            raise ValueError(f"The external manifest contains duplicate {column} values.")
    return rows


def main() -> None:
    """Load saved weights and score every external image with seven-class argmax."""
    import keras
    import tensorflow as tf

    from src.data import load_image
    from src.models import load_model_from_weights

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="docs/results/bcn20000_external_cohort.csv")
    parser.add_argument("--images", default="data/raw/bcn20000_external")
    parser.add_argument("--output", default="experiments/eval/bcn20000_external")
    parser.add_argument(
        "--model", nargs=3, action="append", required=True, metavar=("NAME", "CONFIG", "WEIGHTS"),
        help="A model label, its resolved architecture configuration and saved checkpoint. Repeatable.",
    )
    args = parser.parse_args()
    models = [
        (name, load_config(config), resolve_path(weights)) for name, config, weights in args.model
    ]
    names = [name for name, _, _ in models]
    if len(set(names)) != len(names) or any(re.fullmatch(r"[A-Za-z0-9_-]+", name) is None for name in names):
        parser.error("Model names must be distinct and contain only letters, numbers, hyphens or underscores.")
    image_config = models[0][1]
    class_names = image_config["data"]["classes"]
    for _, config, _ in models:
        for key in ("classes", "image_size"):
            if config["data"][key] != image_config["data"][key]:
                parser.error(f"All compared models must use the same data.{key}.")

    input_manifest = resolve_path(args.manifest)
    rows = load_manifest(input_manifest, class_names)
    image_dir = resolve_path(args.images)
    images = tf.stack([
        load_image(str(image_dir / f"{item['image_id']}.jpg"), image_config) for item in rows
    ])
    labels = np.array([class_names.index(item["dx"]) for item in rows], dtype=np.int64)
    output = resolve_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    results = {
        "cohort_sha256": hashlib.sha256(input_manifest.read_text(encoding="utf-8").encode()).hexdigest(),
        "tensorflow_version": tf.__version__,
        "device": "GPU" if tf.config.list_physical_devices("GPU") else "CPU",
        "decision_rule": "seven-class argmax with original HAM10000 output classes",
        "models": {},
    }
    for name, config, checkpoint in models:
        print(f"Evaluating {name} on {len(rows)} external images", flush=True)
        model = load_model_from_weights(config, checkpoint)
        predictions = np.concatenate([
            model(images[start:start + 16], training=False).numpy()
            for start in range(0, len(rows), 16)
        ])
        metrics = compute_metrics(labels, predictions, class_names)
        with checkpoint.open("rb") as handle:
            weight_sha = hashlib.file_digest(handle, "sha256").hexdigest()
        results["models"][name] = {
            "checkpoint": checkpoint.name,
            "checkpoint_sha256": weight_sha,
            "metrics": metrics,
        }
        plot_confusion_matrix(
            np.asarray(metrics["confusion_matrix"]), class_names,
            output / f"{name}_confusion.png", title=f"{name} on external BCN20000 images",
        )
        with (output / f"{name}_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image_id", "true_class", "predicted_class", *class_names])
            for item, probabilities in zip(rows, predictions, strict=True):
                writer.writerow([item["image_id"], item["dx"], class_names[probabilities.argmax()], *probabilities])
        print(f"{name}: macro-F1 {metrics['macro_f1']:.4f}, accuracy {metrics['accuracy']:.2%}", flush=True)
        del model
        keras.backend.clear_session()

    (output / "metrics.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
