"""Sklearn baselines for HAM10000 (CPU-only, no TensorFlow needed).

Produces the ``.npy`` probability files consumed by
``src/evaluate.py --probs`` (owner: Youssef) and ``notebooks/03_baseline_evaluation.ipynb``:

    python -m src.baselines --config configs/base.yaml --model logreg
    python -m src.baselines --config configs/base.yaml --model mlp
    python -m src.evaluate --config configs/base.yaml --probs experiments/logreg_baseline_val.npy

Two baselines per spec section 3.3:

1. ``majority`` — trivial baseline. Every sample gets the training-set class
   frequencies, so the prediction is always the majority class (``nv``).
2. ``logreg`` / ``mlp`` — learned baselines. Downsampled images (default
   64x64 RGB, see ``BASELINE_IMAGE_SIZE``) are flattened, standardised with a
   scaler fitted on the **training split only**, then classified with
   logistic regression or a single-hidden-layer MLP (128 units).

The evaluated split defaults to ``val``. Pass ``--split test`` only once, at
the end, for the final comparison (test-set discipline).

Row order matches ``src.data._prepared_splits`` (and therefore
``src/evaluate.py:evaluation_splits`` and ``src/data.py:make_datasets`` for
the unshuffled val/test splits), so saved ``.npy`` files line up with labels.

Owner: Baseline & Analysis Engineer (Ammar).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.config import load_config, resolve_path

#: Downsampled size for the sklearn baselines. 224px flattened is ~150k
#: features, too slow for a CPU baseline; 64px (12,288 features) trains in
#: minutes on Colab CPU and still beats the majority baseline honestly.
BASELINE_IMAGE_SIZE: tuple[int, int] = (64, 64)

BASELINE_MODELS: tuple[str, ...] = ("majority", "logreg", "mlp")


def majority_baseline_probs(
    train_labels: np.ndarray, n_samples: int, n_classes: int
) -> np.ndarray:
    """Probabilities of the trivial baseline: training-set class frequencies.

    Every sample gets the same vector, so the predicted class is always the
    majority class and every ROC AUC is 0.5. Kept identical to
    ``src/evaluate.py:majority_baseline_probs`` (Youssef's branch) so the two
    branches compose.

    Args:
        train_labels: Integer labels of the training split.
        n_samples: Number of samples in the evaluated split.
        n_classes: Number of classes.

    Returns:
        Array of shape ``(n_samples, n_classes)`` with rows summing to 1.
    """
    prior = np.bincount(np.asarray(train_labels).astype(int), minlength=n_classes).astype(float)
    total = prior.sum()
    if total <= 0:
        raise ValueError("Cannot build a majority baseline from zero training labels.")
    prior /= total
    return np.tile(prior, (n_samples, 1))


def load_feature_matrix(
    frame: pd.DataFrame,
    class_ids: dict[str, int],
    image_size: tuple[int, int] = BASELINE_IMAGE_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Load one split's images as flattened feature rows.

    Uses PIL directly (no TensorFlow), so this runs on CPU. Mirrors
    ``src/data.py:load_image`` semantics: RGB, bilinear resize, scale to
    [0, 1].

    Args:
        frame: One split from ``src.data._prepared_splits`` with ``dx`` and
            ``image_path`` columns, in evaluation row order.
        class_ids: Mapping from diagnosis name to integer label.
        image_size: ``(height, width)`` to resize to before flattening.

    Returns:
        ``(X, y)`` with ``X`` of shape ``(n, h*w*3)`` float32 and ``y`` of
        shape ``(n,)`` int.
    """
    height, width = image_size
    n = len(frame)
    X = np.empty((n, height * width * 3), dtype=np.float32)
    y = frame["dx"].map(class_ids).to_numpy(dtype=int)
    for i, path in enumerate(frame["image_path"].tolist()):
        with Image.open(path) as img:
            img = img.convert("RGB").resize((width, height), Image.BILINEAR)
            X[i] = np.asarray(img, dtype=np.float32).ravel() / 255.0
    return X, y


def train_sklearn_baseline(
    X_train: np.ndarray, y_train: np.ndarray, model: str, seed: int
):
    """Fit the scaler (train only) and the sklearn classifier.

    Args:
        X_train: Training features, shape ``(n, features)``.
        y_train: Training integer labels, shape ``(n,)``.
        model: ``"logreg"`` or ``"mlp"``.
        seed: Random seed for reproducibility.

    Returns:
        ``(scaler, classifier)`` fitted on the training split.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    if model == "logreg":
        clf = LogisticRegression(max_iter=1000, random_state=seed)
    elif model == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(128,),
            activation="relu",
            max_iter=300,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown sklearn baseline {model!r}; choose from ('logreg', 'mlp').")
    clf.fit(X_scaled, y_train)
    return scaler, clf


def predict_probs(
    scaler: StandardScaler, clf, X: np.ndarray, n_classes: int
) -> np.ndarray:
    """Predict class probabilities, aligned to ``0..n_classes-1`` columns.

    sklearn's ``predict_proba`` omits unseen classes; this re-inserts zero
    columns so the output always has one column per YAML class.

    Args:
        scaler: Fitted scaler from :func:`train_sklearn_baseline`.
        clf: Fitted classifier with ``predict_proba``.
        X: Features for the evaluated split.
        n_classes: Number of YAML classes.

    Returns:
        Array of shape ``(len(X), n_classes)`` with rows summing to 1.
    """
    proba = clf.predict_proba(scaler.transform(X))
    full = np.zeros((len(X), n_classes), dtype=float)
    full[:, np.asarray(clf.classes_).astype(int)] = proba
    return full


def run_baseline(
    config: dict,
    model: str = "logreg",
    split: str = "val",
    image_size: tuple[int, int] = BASELINE_IMAGE_SIZE,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Train on the train split and predict probabilities for one split.

    Args:
        config: Project configuration from :func:`src.config.load_config`.
        model: ``"majority"``, ``"logreg"`` or ``"mlp"``.
        split: Which split to predict (``"val"`` by default, ``"test"`` once).
        image_size: Downsampled size for the sklearn features.

    Returns:
        ``(y_true, y_prob, summary)`` where ``summary`` holds accuracy and
        macro-F1 on the evaluated split plus the training accuracy of the
        majority class share (sanity check).
    """
    from src import data

    if model not in BASELINE_MODELS:
        raise ValueError(f"Unknown baseline {model!r}; choose from {BASELINE_MODELS}.")
    if split not in ("val", "test"):
        raise ValueError(f"Split must be 'val' or 'test', got {split!r}.")

    classes: list[str] = list(config["data"]["classes"])
    class_ids = {name: i for i, name in enumerate(classes)}
    seed = int(config["experiment"]["seed"])
    splits = {name: frame.reset_index(drop=True) for name, frame in data._prepared_splits(config).items()}

    y_train_ids = splits["train"]["dx"].map(class_ids).to_numpy(dtype=int)
    target = splits[split]
    y_true = target["dx"].map(class_ids).to_numpy(dtype=int)

    if model == "majority":
        y_prob = majority_baseline_probs(y_train_ids, len(target), len(classes))
    else:
        X_train, y_train = load_feature_matrix(splits["train"], class_ids, image_size)
        X_eval, _ = load_feature_matrix(target, class_ids, image_size)
        scaler, clf = train_sklearn_baseline(X_train, y_train, model, seed)
        y_prob = predict_probs(scaler, clf, X_eval, len(classes))

    y_pred = y_prob.argmax(axis=1)
    summary = {
        "model": f"{model}_baseline",
        "split": split,
        "n_train": int(len(splits["train"])),
        "n_eval": int(len(target)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "majority_share_train": float((y_train_ids == y_train_ids.max()).mean())
        if len(y_train_ids)
        else 0.0,
    }
    return y_true, y_prob, summary


def default_out_path(config: dict, model: str, split: str) -> Path:
    """Default ``.npy`` output path under the experiments directory."""
    return resolve_path(config["paths"]["experiments_dir"]) / f"{model}_baseline_{split}.npy"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train a CPU baseline and save validation probabilities.")
    parser.add_argument("--config", required=True, help="Path to a YAML file in configs/.")
    parser.add_argument("--model", choices=list(BASELINE_MODELS), default="logreg")
    parser.add_argument(
        "--split", choices=["val", "test"], default="val",
        help="Split to predict. 'test' is for the FINAL comparison only, once.",
    )
    parser.add_argument("--out", default=None, help="Output .npy path (default: experiments/<model>_baseline_<split>.npy).")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Config overrides.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point: train baseline, save ``.npy``, print metrics."""
    args = parse_args(argv)
    config = load_config(args.config, args.set)
    _, y_prob, summary = run_baseline(config, model=args.model, split=args.split)
    out_path = resolve_path(args.out) if args.out else default_out_path(config, args.model, args.split)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, y_prob)
    print(f"Model: {summary['model']}  split: {summary['split']}")
    print(f"  train samples: {summary['n_train']}  eval samples: {summary['n_eval']}")
    print(f"  accuracy:  {summary['accuracy']:.4f}")
    print(f"  macro-F1:  {summary['macro_f1']:.4f}  (primary metric)")
    print(f"Wrote probabilities to {out_path}  shape={y_prob.shape}")
    print("Evaluate with: python -m src.evaluate --config "
          f"{args.config} --probs {out_path.relative_to(resolve_path('.')) if out_path.is_relative_to(resolve_path('.')) else out_path}")


if __name__ == "__main__":
    main()
