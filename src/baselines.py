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

Every validation run is also recorded in the experiment table
(``experiments/runs/`` and ``experiments/experiment_log.csv``) through
``src.tracking``, like the neural runs. Test runs are never logged there.

Row order matches ``src.data._prepared_splits`` (and therefore
``src/evaluate.py:evaluation_splits`` and ``src/data.py:make_datasets`` for
the unshuffled val/test splits), so saved ``.npy`` files line up with labels.

Owner: Baseline & Analysis Engineer (Ammar).
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.config import load_config, resolve_path

#: Downsampled size for the sklearn baselines. 224px flattened is ~150k
#: features, too slow for a CPU baseline; 64px (12,288 features) trains in
#: minutes on Colab CPU and still beats the majority baseline honestly.
BASELINE_IMAGE_SIZE: tuple[int, int] = (64, 64)

BASELINE_MODELS: tuple[str, ...] = ("majority", "logreg", "mlp")

#: Number of BLAS threads for the sklearn baselines. The results depend on it
#: (floating-point sums are split differently), so it is fixed: 2 matches the
#: free Colab CPU of the reported run, and gives the same numbers on any machine.
BASELINE_BLAS_THREADS = 2

#: Training settings of each baseline, as recorded in the experiment table
#: (they mirror :func:`train_sklearn_baseline` and sklearn's defaults).
BASELINE_SETTINGS: dict[str, dict] = {
    "majority": {"optimizer": "", "learning_rate": "", "batch_size": ""},
    "logreg": {"optimizer": "lbfgs", "learning_rate": "", "batch_size": "full", "max_iter": 1000, "l2_C": 1.0},
    "mlp": {"optimizer": "adam", "learning_rate": 0.001, "batch_size": 200, "max_iter": 300,
            "early_stopping": True, "n_iter_no_change": 10, "hidden_units": 128},
}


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
        n_params = 0
    else:
        X_train, y_train = load_feature_matrix(splits["train"], class_ids, image_size)
        X_eval, _ = load_feature_matrix(target, class_ids, image_size)
        with threadpool_limits(limits=BASELINE_BLAS_THREADS):  # same numbers on every machine
            scaler, clf = train_sklearn_baseline(X_train, y_train, model, seed)
            y_prob = predict_probs(scaler, clf, X_eval, len(classes))
        n_params = count_sklearn_params(clf)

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
        "params": int(n_params),
        "image_size": list(image_size),
    }
    return y_true, y_prob, summary


def count_sklearn_params(clf) -> int:
    """Number of learned weights and biases of a fitted sklearn classifier.

    Logistic regression: ``(features + 1) x classes``. MLP: the same formula
    per layer, as for a Keras ``Dense`` layer.

    Args:
        clf: A fitted ``LogisticRegression`` or ``MLPClassifier``.

    Returns:
        The parameter count.
    """
    if hasattr(clf, "coefs_"):
        return int(sum(w.size for w in clf.coefs_) + sum(b.size for b in clf.intercepts_))
    return int(clf.coef_.size + clf.intercept_.size)


def log_baseline_run(
    config: dict,
    model: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    summary: dict,
    train_time_s: float,
    config_file: str | None = None,
) -> dict:
    """Record one validation baseline run in the experiment table.

    The run config describes the baseline itself (sklearn settings, 64x64
    inputs, no class weights or augmentation), so the table does not show the
    CNN's optimizer or batch size for it.

    Args:
        config: Project configuration the baseline was run with.
        model: ``"majority"``, ``"logreg"`` or ``"mlp"``.
        y_true: Validation labels.
        y_prob: Validation probabilities from :func:`run_baseline`.
        summary: The summary from :func:`run_baseline`.
        train_time_s: Wall-clock time of training and prediction.
        config_file: The config file the run was started from.

    Returns:
        The run record written by :func:`src.tracking.log_run`.
    """
    from src import tracking

    classes = list(config["data"]["classes"])
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_prob.argmax(axis=1), labels=list(range(len(classes))), zero_division=0
    )
    metrics = {"val_accuracy": summary["accuracy"], "val_macro_f1": summary["macro_f1"]}
    for i, name in enumerate(classes):
        metrics[f"val_precision_{name}"] = float(precision[i])
        metrics[f"val_recall_{name}"] = float(recall[i])
        metrics[f"val_f1_{name}"] = float(f1[i])

    run_config = copy.deepcopy(config)
    run_config["experiment"]["name"] = summary["model"]
    run_config["model"] = {"name": summary["model"]}
    run_config["train"] = dict(BASELINE_SETTINGS[model])
    run_config["data"].update(image_size=summary["image_size"], class_weights=False, augmentation=False)
    n = summary["params"]
    return tracking.log_run(
        run_config,
        metrics=metrics,
        params={"total": n, "trainable": n, "non_trainable": 0},
        train_time_s=train_time_s,
        study="baselines",
        config_file=config_file,
        notes=f"sklearn baseline on {summary['image_size'][0]}x{summary['image_size'][1]} RGB pixels (src/baselines.py)",
    )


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
    parser.add_argument("--no-log", action="store_true", help="Do not record the run in the experiment table.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point: train baseline, save ``.npy``, print metrics, log the run."""
    from src import tracking

    args = parse_args(argv)
    config = load_config(args.config, args.set)
    with tracking.Timer() as timer:
        y_true, y_prob, summary = run_baseline(config, model=args.model, split=args.split)
    if args.split == "val" and not args.no_log:  # test numbers are reported once at the end, never logged as runs
        record = log_baseline_run(config, args.model, y_true, y_prob, summary, timer.seconds, config_file=args.config)
        print(f"Logged run {record['run_id']} in experiments/experiment_log.csv")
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
