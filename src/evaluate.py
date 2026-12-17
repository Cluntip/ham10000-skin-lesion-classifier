"""Evaluation and error analysis.

Computes accuracy, the confusion matrix, per-class precision / recall / F1,
macro-F1 and one-vs-rest ROC curves with AUC, plus the clinically important
recalls (melanoma, and malignant-vs-benign), and collects the most confident
mistakes for the error analysis.

Two ways to use it:

* From Python, with predictions you already have (baselines, notebooks)::

      from src.evaluate import evaluate_predictions
      evaluate_predictions(y_true, y_prob, class_names, out_dir, metadata=df)

* From the command line, with a saved Keras model::

      python -m src.evaluate --config configs/base.yaml --baseline majority            # trivial baseline, validation split
      python -m src.evaluate --config configs/base.yaml --probs experiments/logreg_val.npy  # any saved probabilities
      python -m src.evaluate --config configs/base.yaml --model path/to/model.keras        # a saved Keras model
      python -m src.evaluate --config configs/resnet50_frozen.yaml --weights experiments/checkpoints/resnet50_frozen_seed42.weights.h5  # weights saved by src.train
      python -m src.evaluate --config configs/resnet50_frozen.yaml --weights <w> --mel-threshold 0.3  # proposed fix
      python -m src.evaluate --config configs/base.yaml --summary                          # comparison table and figures only
      python -m src.evaluate --config configs/final.yaml --split test                      # final model, test split (once)

The **validation** split is the default. The test split must be asked for
explicitly with ``--split test`` and is used once, at the end, for the final
model and the baselines (spec section 3.6 and the test-set discipline rule).

This module imports TensorFlow and ``src.data`` only inside :func:`main`, so
the metric functions can be unit-tested without TensorFlow.

Owner: Evaluation & Deployment Engineer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

#: Classes that are malignant or pre-malignant in HAM10000. Missing one of
#: these (predicting a benign class instead) is the most expensive error.
MALIGNANT_CLASSES: tuple[str, ...] = ("akiec", "bcc", "mel")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _check_inputs(y_true: np.ndarray, y_prob: np.ndarray, class_names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Validate shapes and return ``y_true`` as int and ``y_prob`` as float arrays."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float)
    if y_prob.ndim != 2 or y_prob.shape[0] != y_true.shape[0]:
        raise ValueError(f"y_prob must have shape (n, n_classes); got {y_prob.shape} for {y_true.shape[0]} labels.")
    if y_prob.shape[1] != len(class_names):
        raise ValueError(f"y_prob has {y_prob.shape[1]} columns but there are {len(class_names)} class names.")
    return y_true, y_prob


def malignant_recall(y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str]) -> float:
    """Share of malignant lesions that the model sends to *any* malignant class.

    This is the screening question "did we flag it for a biopsy?": confusing
    melanoma with basal cell carcinoma is still a correct referral, while
    calling it a nevus is a miss.

    Args:
        y_true: Integer class labels, shape ``(n,)``.
        y_pred: Integer predicted labels, shape ``(n,)``.
        class_names: Class names in label order.

    Returns:
        The recall in ``[0, 1]``, or ``nan`` if there are no malignant samples.
    """
    malignant_ids = [i for i, c in enumerate(class_names) if c in MALIGNANT_CLASSES]
    is_malignant = np.isin(y_true, malignant_ids)
    if not is_malignant.any():
        return float("nan")
    return float(np.isin(y_pred[is_malignant], malignant_ids).mean())


def compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, class_names: list[str], y_pred: np.ndarray | None = None
) -> dict:
    """Compute the full classification metric set.

    Args:
        y_true: Integer class labels, shape ``(n,)``.
        y_prob: Predicted class probabilities, shape ``(n, n_classes)``.
        class_names: Class names in label order.
        y_pred: Predicted labels. ``None`` (default) means the most probable
            class; pass the output of :func:`threshold_predictions` to score a
            different decision rule. The AUCs always use ``y_prob``.

    Returns:
        A JSON-serialisable dictionary with the overall metrics
        (``accuracy``, ``balanced_accuracy``, ``macro_f1``, ``weighted_f1``,
        ``macro_auc_ovr``, ``melanoma_recall``, ``malignant_recall``), a
        ``per_class`` table (precision, recall, F1, AUC, support) and the raw
        ``confusion_matrix`` (rows = true class, columns = predicted class).
    """
    y_true, y_prob = _check_inputs(y_true, y_prob, class_names)
    n_classes = len(class_names)
    labels = list(range(n_classes))
    y_pred = y_prob.argmax(axis=1) if y_pred is None else np.asarray(y_pred).astype(int).ravel()

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    per_class_auc = []
    for i in labels:
        positives = y_true == i
        # AUC is undefined when a class is absent (or is the only class).
        if positives.all() or not positives.any():
            per_class_auc.append(float("nan"))
        else:
            per_class_auc.append(float(roc_auc_score(positives, y_prob[:, i])))
    present = [a for a in per_class_auc if not np.isnan(a)]

    per_class = {
        name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "auc": per_class_auc[i],
            "support": int(support[i]),
        }
        for i, name in enumerate(class_names)
    }

    return {
        "n_samples": int(y_true.shape[0]),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        # Mean of the one-vs-rest AUCs over the classes present in y_true.
        "macro_auc_ovr": float(np.mean(present)) if present else float("nan"),
        "melanoma_recall": per_class["mel"]["recall"] if "mel" in per_class else float("nan"),
        "malignant_recall": malignant_recall(y_true, y_pred, class_names),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "class_names": list(class_names),
    }


def most_common_confusions(cm: np.ndarray, class_names: Sequence[str], top: int = 5) -> pd.DataFrame:
    """List the largest off-diagonal cells of a confusion matrix.

    Args:
        cm: Confusion matrix, rows = true class, columns = predicted class.
        class_names: Class names in label order.
        top: How many confusions to return.

    Returns:
        A table with columns ``true``, ``predicted``, ``count`` and
        ``share_of_true`` (count divided by the number of samples of the true
        class), sorted by ``count`` descending.
    """
    cm = np.asarray(cm)
    rows = []
    for i, true_name in enumerate(class_names):
        row_total = cm[i].sum()
        for j, pred_name in enumerate(class_names):
            if i != j and cm[i, j] > 0:
                rows.append(
                    {
                        "true": true_name,
                        "predicted": pred_name,
                        "count": int(cm[i, j]),
                        "share_of_true": float(cm[i, j] / row_total) if row_total else 0.0,
                    }
                )
    table = pd.DataFrame(rows, columns=["true", "predicted", "count", "share_of_true"])
    return table.sort_values("count", ascending=False).head(top).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Error analysis
# ---------------------------------------------------------------------------


def find_worst_errors(y_true: np.ndarray, y_prob: np.ndarray, k: int = 20) -> np.ndarray:
    """Return the indices of the ``k`` most confident misclassifications.

    "Most confident" means the highest predicted probability for the (wrong)
    predicted class: these are the mistakes the model is surest about, and
    usually the most informative ones (look-alike classes or label noise).

    Args:
        y_true: Integer class labels, shape ``(n,)``.
        y_prob: Predicted class probabilities, shape ``(n, n_classes)``.
        k: Number of samples to return.

    Returns:
        Indices into the evaluated split, most confident first. Fewer than
        ``k`` are returned if there are fewer mistakes.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = y_prob.argmax(axis=1)
    wrong = np.flatnonzero(y_pred != y_true)
    confidence = y_prob[wrong, y_pred[wrong]]
    # Stable sort so ties keep dataset order (reproducible tables).
    order = np.argsort(-confidence, kind="stable")
    return wrong[order[:k]]


def build_error_table(
    indices: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
    metadata: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Describe selected samples for the error analysis.

    Args:
        indices: Sample indices, e.g. from :func:`find_worst_errors`.
        y_true: Integer class labels, shape ``(n,)``.
        y_prob: Predicted class probabilities, shape ``(n, n_classes)``.
        class_names: Class names in label order.
        metadata: Optional per-sample metadata in the **same row order** as
            ``y_true`` (e.g. the evaluated split from ``src.data``). Useful
            columns such as ``image_id``, ``lesion_id``, ``image_path``,
            ``dx_type``, ``age``, ``sex`` and ``localization`` are copied.

    Returns:
        One row per sample with the true and predicted class, the confidence,
        the probability given to the true class, the top-3 classes, and an
        empty ``failure_category`` / ``explanation`` column to fill in by
        hand while looking at the images.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float)
    names = np.asarray(class_names)
    rows = []
    for idx in indices:
        probs = y_prob[idx]
        pred = int(probs.argmax())
        top3 = np.argsort(-probs)[:3]
        rows.append(
            {
                "index": int(idx),
                "true": names[y_true[idx]],
                "predicted": names[pred],
                "confidence": float(probs[pred]),
                "p_true": float(probs[y_true[idx]]),
                "top3": ", ".join(f"{names[c]}={probs[c]:.2f}" for c in top3),
            }
        )
    table = pd.DataFrame(rows, columns=["index", "true", "predicted", "confidence", "p_true", "top3"])

    if metadata is not None and len(table):
        keep = [c for c in ("image_id", "lesion_id", "image_path", "dx_type", "age", "sex", "localization") if c in metadata]
        extra = metadata.iloc[table["index"].to_numpy()][keep].reset_index(drop=True)
        table = pd.concat([table, extra], axis=1)

    table["failure_category"] = ""
    table["explanation"] = ""
    return table


def error_rate_by(metadata: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, column: str) -> pd.DataFrame:
    """Error rate grouped by one metadata column (e.g. ``dx_type`` or ``localization``).

    Helps explain *why* the model fails: for example, if lesions confirmed
    only by "consensus" are misclassified more often than those confirmed by
    histopathology, label noise is a likely cause.

    Args:
        metadata: Per-sample metadata in the same row order as ``y_true``.
        y_true: Integer class labels.
        y_pred: Integer predicted labels.
        column: The metadata column to group by.

    Returns:
        A table with ``n`` and ``error_rate`` per group, highest error first.
    """
    wrong = np.asarray(y_pred) != np.asarray(y_true)
    frame = pd.DataFrame({column: metadata[column].to_numpy(), "wrong": wrong})
    table = frame.groupby(column, dropna=False)["wrong"].agg(n="size", error_rate="mean")
    return table.sort_values("error_rate", ascending=False).reset_index()


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _pyplot():
    """Import Matplotlib with a non-interactive backend (works on servers and in tests)."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    return plt


def plot_confusion_matrix(cm: np.ndarray, class_names: Sequence[str], path: str | Path, title: str = "") -> Path:
    """Save the confusion matrix, raw counts and row-normalised (recall) side by side.

    Args:
        cm: Confusion matrix, rows = true class, columns = predicted class.
        class_names: Class names in label order.
        path: Output PNG path.
        title: Figure title.

    Returns:
        The path of the saved figure.
    """
    plt = _pyplot()
    cm = np.asarray(cm)
    row_sums = cm.sum(axis=1, keepdims=True)
    normalised = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, matrix, fmt, subtitle in (
        (axes[0], cm, "d", "Counts"),
        (axes[1], normalised, ".2f", "Normalised by true class (diagonal = recall)"),
    ):
        im = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(len(class_names)), class_names, rotation=45)
        ax.set_yticks(range(len(class_names)), class_names)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(subtitle)
        threshold = matrix.max() / 2 if matrix.size else 0
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(
                    j, i, format(matrix[i, j], fmt), ha="center", va="center",
                    color="white" if matrix[i, j] > threshold else "black", fontsize=8,
                )
        fig.colorbar(im, ax=ax, fraction=0.046)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_roc_curves(y_true: np.ndarray, y_prob: np.ndarray, class_names: Sequence[str], path: str | Path, title: str = "") -> Path:
    """Save one-vs-rest ROC curves (one per class) with their AUC in the legend.

    Args:
        y_true: Integer class labels, shape ``(n,)``.
        y_prob: Predicted class probabilities, shape ``(n, n_classes)``.
        class_names: Class names in label order.
        path: Output PNG path.
        title: Figure title.

    Returns:
        The path of the saved figure.
    """
    plt = _pyplot()
    y_true, y_prob = _check_inputs(y_true, y_prob, class_names)
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, name in enumerate(class_names):
        positives = y_true == i
        if positives.all() or not positives.any():
            continue
        fpr, tpr, _ = roc_curve(positives, y_prob[:, i])
        auc = roc_auc_score(positives, y_prob[:, i])
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title(title or "One-vs-rest ROC curves")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_error_gallery(error_table: pd.DataFrame, path: str | Path, n_cols: int = 5) -> Path | None:
    """Save a grid of the misclassified images with their true / predicted class.

    Needs an ``image_path`` column in ``error_table`` (pass ``metadata`` to
    :func:`build_error_table`).

    Args:
        error_table: Output of :func:`build_error_table`.
        path: Output PNG path.
        n_cols: Images per row.

    Returns:
        The path of the saved figure, or ``None`` if there is nothing to draw.
    """
    if error_table.empty or "image_path" not in error_table:
        return None
    from PIL import Image

    plt = _pyplot()
    n_rows = int(np.ceil(len(error_table) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3.3 * n_rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, row in zip(axes.ravel(), error_table.itertuples()):
        with Image.open(row.image_path) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(f"#{row.index}  true={row.true}\npred={row.predicted} ({row.confidence:.2f})", fontsize=9)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# One call that writes everything for one model
# ---------------------------------------------------------------------------


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: list[str],
    out_dir: str | Path,
    name: str = "model",
    metadata: pd.DataFrame | None = None,
    k_errors: int = 20,
    y_pred: np.ndarray | None = None,
) -> dict:
    """Evaluate one model's predictions and write every artefact to ``out_dir``.

    Writes ``metrics.json``, ``confusion_matrix.png``, ``roc_curves.png``,
    ``top_confusions.csv``, ``worst_errors.csv``, (if image paths are in
    ``metadata``) ``worst_errors.png``, and the raw predictions
    ``labels.npy`` / ``probabilities.npy``. The raw predictions let
    :func:`compare_models` draw several models in one figure later without
    running the models again. Works for the neural models and the baselines
    alike, because it only needs probabilities.

    Args:
        y_true: Integer class labels, shape ``(n,)``.
        y_prob: Predicted class probabilities, shape ``(n, n_classes)``.
        class_names: Class names in label order.
        out_dir: Folder for the outputs (created if needed).
        name: Model name used in titles.
        metadata: Optional per-sample metadata, same row order as ``y_true``.
        k_errors: How many confident mistakes to collect.
        y_pred: Optional predicted labels for a decision rule other than the
            most probable class (see :func:`threshold_predictions`).

    Returns:
        The metrics dictionary from :func:`compute_metrics`.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = compute_metrics(y_true, y_prob, class_names, y_pred=y_pred)
    metrics["model"] = name
    np.save(out_dir / "labels.npy", np.asarray(y_true).astype(int))
    np.save(out_dir / "probabilities.npy", np.asarray(y_prob, dtype=np.float32))
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cm = np.asarray(metrics["confusion_matrix"])
    plot_confusion_matrix(cm, class_names, out_dir / "confusion_matrix.png", title=name)
    plot_roc_curves(y_true, y_prob, class_names, out_dir / "roc_curves.png", title=f"{name}: one-vs-rest ROC")
    most_common_confusions(cm, class_names, top=10).to_csv(out_dir / "top_confusions.csv", index=False)

    errors = build_error_table(find_worst_errors(y_true, y_prob, k_errors), y_true, y_prob, class_names, metadata)
    errors.to_csv(out_dir / "worst_errors.csv", index=False)
    plot_error_gallery(errors, out_dir / "worst_errors.png")
    return metrics


def format_summary(metrics: dict) -> str:
    """One-screen text summary of a metrics dictionary (for the console and logs)."""
    lines = [
        f"Model: {metrics.get('model', '?')}   samples: {metrics['n_samples']}",
        f"  macro-F1          {metrics['macro_f1']:.4f}   (primary metric)",
        f"  melanoma recall   {metrics['melanoma_recall']:.4f}",
        f"  malignant recall  {metrics['malignant_recall']:.4f}",
        f"  accuracy          {metrics['accuracy']:.4f}",
        f"  balanced accuracy {metrics['balanced_accuracy']:.4f}",
        f"  macro AUC (OvR)   {metrics['macro_auc_ovr']:.4f}",
        "",
        f"  {'class':<7}{'prec':>7}{'recall':>8}{'f1':>7}{'auc':>7}{'n':>6}",
    ]
    for name, m in metrics["per_class"].items():
        lines.append(f"  {name:<7}{m['precision']:>7.3f}{m['recall']:>8.3f}{m['f1']:>7.3f}{m['auc']:>7.3f}{m['support']:>6d}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Baselines and comparison table
# ---------------------------------------------------------------------------


def majority_baseline_probs(train_labels: np.ndarray, n_samples: int, n_classes: int) -> np.ndarray:
    """Probabilities of the trivial baseline: the training-set class frequencies.

    Every sample gets the same vector, so the predicted class is always the
    majority class (``nv``) and every ROC AUC is exactly 0.5. Using the class
    *frequencies* (instead of a one-hot vector) keeps the probabilities
    honest: this is the best a model can do without looking at the image.

    Args:
        train_labels: Integer labels of the **training** split.
        n_samples: Number of samples in the evaluated split.
        n_classes: Number of classes.

    Returns:
        An array of shape ``(n_samples, n_classes)``.
    """
    prior = np.bincount(np.asarray(train_labels).astype(int), minlength=n_classes).astype(float)
    prior /= prior.sum()
    return np.tile(prior, (n_samples, 1))


def summarize_evaluations(eval_root: str | Path, split: str = "val") -> pd.DataFrame:
    """Collect every ``metrics.json`` under ``eval_root`` into one comparison table.

    Args:
        eval_root: Folder that holds one sub-folder per evaluation
            (``<name>_<split>/metrics.json``).
        split: Only folders ending in ``_<split>`` are included.

    Returns:
        One row per model with the headline metrics, best macro-F1 first.
    """
    rows = []
    for path in sorted(Path(eval_root).glob(f"*_{split}/metrics.json")):
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        rows.append(
            {
                "model": m.get("model", path.parent.name),
                "macro_f1": m["macro_f1"],
                "melanoma_recall": m["melanoma_recall"],
                "malignant_recall": m["malignant_recall"],
                "accuracy": m["accuracy"],
                "balanced_accuracy": m["balanced_accuracy"],
                "macro_auc_ovr": m["macro_auc_ovr"],
                "n_samples": m["n_samples"],
            }
        )
    columns = ["model", "macro_f1", "melanoma_recall", "malignant_recall", "accuracy",
               "balanced_accuracy", "macro_auc_ovr", "n_samples"]
    table = pd.DataFrame(rows, columns=columns)
    return table.sort_values("macro_f1", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Comparing several models (Models A, B, C and the baselines)
# ---------------------------------------------------------------------------


def load_evaluation(eval_dir: str | Path) -> tuple[dict, np.ndarray, np.ndarray]:
    """Read back one evaluation folder written by :func:`evaluate_predictions`.

    Args:
        eval_dir: A ``<name>_<split>`` folder.

    Returns:
        ``(metrics, y_true, y_prob)``.

    Raises:
        FileNotFoundError: If the folder has no saved predictions (it was
            written before they were saved; evaluate the model again).
    """
    eval_dir = Path(eval_dir)
    with open(eval_dir / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    if not (eval_dir / "probabilities.npy").exists():
        raise FileNotFoundError(f"{eval_dir} has no probabilities.npy; evaluate the model again.")
    return metrics, np.load(eval_dir / "labels.npy"), np.load(eval_dir / "probabilities.npy")


def per_class_table(evaluations: dict[str, dict], metric: str = "recall") -> pd.DataFrame:
    """One row per model, one column per class, for one per-class metric.

    Shows *which* classes each model gets wrong, e.g. whether a model that
    beats another on macro-F1 does it by finding more melanomas or only by
    being better on the easy ``nv`` class.

    Args:
        evaluations: Model name -> metrics dictionary from :func:`compute_metrics`.
        metric: ``"precision"``, ``"recall"``, ``"f1"`` or ``"auc"``.

    Returns:
        A table indexed by model name.
    """
    rows = {name: {c: m["per_class"][c][metric] for c in m["class_names"]} for name, m in evaluations.items()}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("model")


def plot_metric_comparison(
    table: pd.DataFrame,
    path: str | Path,
    metrics: Sequence[str] = ("macro_f1", "melanoma_recall", "malignant_recall", "balanced_accuracy"),
    title: str = "",
) -> Path:
    """Grouped bar chart of the headline metrics, one group per metric, one bar per model.

    Args:
        table: Output of :func:`summarize_evaluations` (needs a ``model`` column).
        path: Output PNG path.
        metrics: Columns of ``table`` to draw.
        title: Figure title.

    Returns:
        The path of the saved figure.
    """
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(max(7, 2.2 * len(metrics)), 4.5))
    n_models = max(len(table), 1)
    width = 0.8 / n_models
    x = np.arange(len(metrics))
    for i, (_, row) in enumerate(table.iterrows()):
        values = [row[m] for m in metrics]
        bars = ax.bar(x + (i - (n_models - 1) / 2) * width, values, width, label=row["model"])
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
    ax.set_xticks(x, [m.replace("_", " ") for m in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title(title or "Model comparison")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_roc_comparison(
    predictions: dict[str, tuple[np.ndarray, np.ndarray]],
    class_names: Sequence[str],
    class_name: str,
    path: str | Path,
    title: str = "",
) -> Path:
    """One-vs-rest ROC curve of a single class, one curve per model.

    Args:
        predictions: Model name -> ``(y_true, y_prob)``.
        class_names: Class names in label order.
        class_name: The class to draw, e.g. ``"mel"``.
        path: Output PNG path.
        title: Figure title.

    Returns:
        The path of the saved figure.
    """
    plt = _pyplot()
    k = list(class_names).index(class_name)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for name, (y_true, y_prob) in predictions.items():
        positives = np.asarray(y_true) == k
        if positives.all() or not positives.any():
            continue
        fpr, tpr, _ = roc_curve(positives, y_prob[:, k])
        ax.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(positives, y_prob[:, k]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel(f"True positive rate ({class_name} recall)")
    ax.set_title(title or f"ROC for {class_name} vs rest, all models")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_confusion_grid(evaluations: dict[str, dict], path: str | Path, title: str = "") -> Path:
    """Row-normalised confusion matrices of several models side by side.

    Args:
        evaluations: Model name -> metrics dictionary (needs ``confusion_matrix``
            and ``class_names``).
        path: Output PNG path.
        title: Figure title.

    Returns:
        The path of the saved figure.
    """
    plt = _pyplot()
    n = max(len(evaluations), 1)
    cols = min(n, 3)  # at most 3 per row, so the figure still fits a report page
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 5 * rows), squeeze=False)
    for ax in axes.flat[len(evaluations):]:
        ax.axis("off")
    for ax, (name, m) in zip(axes.flat, evaluations.items()):
        cm = np.asarray(m["confusion_matrix"], dtype=float)
        rows = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        names = m["class_names"]
        ax.set_xticks(range(len(names)), names, rotation=45)
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(f"{name}\nmacro-F1 {m['macro_f1']:.3f}, mel recall {m['melanoma_recall']:.2f}", fontsize=10)
        for i in range(norm.shape[0]):
            for j in range(norm.shape[1]):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def compare_models(eval_root: str | Path, split: str = "val", names: Sequence[str] | None = None) -> Path:
    """Write the side-by-side comparison of every evaluated model of one split.

    Reads the ``<name>_<split>`` folders written by :func:`evaluate_predictions`
    and writes into ``<eval_root>/comparison_<split>/``:

    * ``summary.csv`` (headline metrics, best macro-F1 first),
    * ``per_class_recall.csv`` and ``per_class_f1.csv``,
    * ``metrics.png`` (grouped bars), ``confusion_matrices.png`` (one
      row-normalised matrix per model), ``roc_mel.png`` (melanoma ROC of
      every model; only models whose predictions were saved).

    Args:
        eval_root: Folder that holds the evaluation sub-folders.
        split: ``"val"`` or ``"test"``.
        names: Only these models (folder names without ``_<split>``), in this
            order; ``None`` means all of them.

    Returns:
        The comparison folder.
    """
    eval_root = Path(eval_root)
    folders = sorted(eval_root.glob(f"*_{split}/metrics.json"))
    if names is not None:
        wanted = {f"{n}_{split}" for n in names}
        folders = [f for f in folders if f.parent.name in wanted]
        order = {f"{n}_{split}": i for i, n in enumerate(names)}
        folders.sort(key=lambda f: order[f.parent.name])

    evaluations: dict[str, dict] = {}
    predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for metrics_file in folders:
        with open(metrics_file, encoding="utf-8") as f:
            m = json.load(f)
        name = m.get("model", metrics_file.parent.name)
        evaluations[name] = m
        if (metrics_file.parent / "probabilities.npy").exists():
            _, y_true, y_prob = load_evaluation(metrics_file.parent)
            predictions[name] = (y_true, y_prob)

    out = eval_root / f"comparison_{split}"
    out.mkdir(parents=True, exist_ok=True)
    if not evaluations:
        return out

    table = summarize_evaluations(eval_root, split)
    table = table[table["model"].isin(evaluations)].reset_index(drop=True)
    table.to_csv(out / "summary.csv", index=False)
    per_class_table(evaluations, "recall").to_csv(out / "per_class_recall.csv")
    per_class_table(evaluations, "f1").to_csv(out / "per_class_f1.csv")
    plot_metric_comparison(table, out / "metrics.png", title=f"Model comparison ({split} split)")
    plot_confusion_grid(evaluations, out / "confusion_matrices.png", title=f"Confusion matrices, normalised by true class ({split} split)")
    class_names = next(iter(evaluations.values()))["class_names"]
    if predictions and "mel" in class_names:
        plot_roc_comparison(predictions, class_names, "mel", out / "roc_mel.png",
                            title=f"Melanoma vs rest ROC ({split} split)")
    return out


#: Categories for the hand-filled ``failure_category`` column of
#: ``worst_errors.csv`` (see report/evaluation_and_deployment_plan.md, section 4).
FAILURE_CATEGORIES: tuple[str, ...] = (
    "look_alike",       # visually similar classes, e.g. mel vs nv
    "image_quality",    # hair, ruler, ink, vignetting, blur, lighting
    "rare_class",       # df / vasc: too few training images
    "label_noise",      # diagnosis not confirmed by histology, label looks doubtful
    "unusual_pattern",  # atypical site, age or appearance
    "other",
)


def failure_category_counts(error_table: pd.DataFrame) -> pd.Series:
    """Count the hand-filled failure categories of an error table.

    Args:
        error_table: ``worst_errors.csv`` after the ``failure_category``
            column has been filled in.

    Returns:
        Number of errors per category (all categories, zeros included), plus
        ``"unlabelled"`` for empty cells.

    Raises:
        ValueError: If a cell holds a category that is not in
            :data:`FAILURE_CATEGORIES` (usually a typo).
    """
    filled = error_table["failure_category"].fillna("").astype(str).str.strip()
    unknown = sorted(set(filled[filled != ""]) - set(FAILURE_CATEGORIES))
    if unknown:
        raise ValueError(f"Unknown failure categories {unknown}; use one of {FAILURE_CATEGORIES}.")
    counts = filled[filled != ""].value_counts().reindex(FAILURE_CATEGORIES, fill_value=0)
    counts["unlabelled"] = int((filled == "").sum())
    return counts


# ---------------------------------------------------------------------------
# Proposed fix: a lower decision threshold for melanoma
# ---------------------------------------------------------------------------


def threshold_predictions(y_prob: np.ndarray, class_index: int, threshold: float) -> np.ndarray:
    """Predict ``class_index`` whenever its probability reaches ``threshold``.

    Every other sample keeps its most probable class. With a threshold below
    0.5 the model calls melanoma earlier, which trades some false alarms
    (benign lesions sent to a biopsy) for fewer missed melanomas, the most
    expensive error in this project.

    Args:
        y_prob: Predicted class probabilities, shape ``(n, n_classes)``.
        class_index: The class to favour, e.g. the index of ``"mel"``.
        threshold: Probability from which that class is predicted.

    Returns:
        Integer predicted labels, shape ``(n,)``.
    """
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = y_prob.argmax(axis=1)
    y_pred[y_prob[:, class_index] >= threshold] = class_index
    return y_pred


def threshold_sweep(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
    class_name: str = "mel",
    thresholds: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Score every candidate threshold for one class (validation data only).

    Args:
        y_true: Integer class labels, shape ``(n,)``.
        y_prob: Predicted class probabilities, shape ``(n, n_classes)``.
        class_names: Class names in label order.
        class_name: The class whose threshold is varied.
        thresholds: Candidates; default 0.05, 0.10, ..., 0.95.

    Returns:
        One row per threshold with the class's recall and precision, the
        macro-F1, the malignant recall and the number of samples predicted
        as that class.
    """
    k = list(class_names).index(class_name)
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.951, 0.05), 2)
    rows = []
    for t in thresholds:
        m = compute_metrics(y_true, y_prob, list(class_names), y_pred=threshold_predictions(y_prob, k, t))
        rows.append({
            "threshold": float(t),
            f"{class_name}_recall": m["per_class"][class_name]["recall"],
            f"{class_name}_precision": m["per_class"][class_name]["precision"],
            "macro_f1": m["macro_f1"],
            "malignant_recall": m["malignant_recall"],
            f"n_predicted_{class_name}": int(np.asarray(m["confusion_matrix"])[:, k].sum()),
        })
    return pd.DataFrame(rows)


def choose_threshold(sweep: pd.DataFrame, baseline_macro_f1: float, class_name: str = "mel",
                     max_macro_f1_drop: float = 0.02) -> float:
    """Pick the threshold with the highest recall that keeps macro-F1 close to the default rule.

    The rule, fixed before looking at any test data: maximise the recall of
    ``class_name`` among the thresholds whose macro-F1 is at most
    ``max_macro_f1_drop`` below the macro-F1 of the plain argmax rule. Ties
    go to the larger threshold (fewer false alarms).

    Args:
        sweep: Output of :func:`threshold_sweep` on the **validation** split.
        baseline_macro_f1: Validation macro-F1 of the argmax rule.
        class_name: The class whose threshold is chosen.
        max_macro_f1_drop: Largest macro-F1 loss accepted for the extra recall.

    Returns:
        The chosen threshold.
    """
    ok = sweep[sweep["macro_f1"] >= baseline_macro_f1 - max_macro_f1_drop]
    if ok.empty:
        return 0.5
    best = ok[f"{class_name}_recall"].max()
    return float(ok[ok[f"{class_name}_recall"] == best]["threshold"].max())


def plot_threshold_sweep(sweep: pd.DataFrame, path: str | Path, chosen: float | None = None,
                         class_name: str = "mel", title: str = "") -> Path:
    """Plot recall, precision and macro-F1 against the decision threshold.

    Args:
        sweep: Output of :func:`threshold_sweep`.
        path: Output PNG path.
        chosen: Threshold to mark with a vertical line.
        class_name: The class of the sweep.
        title: Figure title.

    Returns:
        The path of the saved figure.
    """
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(sweep["threshold"], sweep[f"{class_name}_recall"], marker="o", label=f"{class_name} recall")
    ax.plot(sweep["threshold"], sweep[f"{class_name}_precision"], marker="o", label=f"{class_name} precision")
    ax.plot(sweep["threshold"], sweep["macro_f1"], marker="o", label="macro-F1")
    if chosen is not None:
        ax.axvline(chosen, color="k", linestyle="--", linewidth=1, label=f"chosen = {chosen:.2f}")
    ax.set_xlabel(f"decision threshold for {class_name}")
    ax.set_ylabel("score")
    ax.set_ylim(0, 1.02)
    ax.set_title(title or f"{class_name} threshold sweep")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Final model: several seeds
# ---------------------------------------------------------------------------


def summarize_seeds(eval_root: str | Path, names: Sequence[str], split: str = "val") -> pd.DataFrame:
    """Mean and standard deviation of the headline metrics over several runs.

    The spec asks for the final configuration with at least 3 seeds, reported
    as mean ± standard deviation. Each seed is evaluated on its own (one
    ``<name>_<split>`` folder per seed); this function combines them.

    Args:
        eval_root: Folder that holds the evaluation sub-folders.
        names: The evaluation names of the seeds, e.g.
            ``["final_s42", "final_s7", "final_s123"]``.
        split: ``"val"`` or ``"test"``.

    Returns:
        One row per metric with ``mean``, ``std`` (sample standard deviation,
        ``ddof=1``), ``n_seeds`` and a ready-to-print ``mean ± std`` text.
    """
    metrics = ["macro_f1", "melanoma_recall", "malignant_recall", "accuracy", "balanced_accuracy", "macro_auc_ovr"]
    values = {m: [] for m in metrics}
    for name in names:
        with open(Path(eval_root) / f"{name}_{split}" / "metrics.json", encoding="utf-8") as f:
            run = json.load(f)
        for m in metrics:
            values[m].append(run[m])
    rows = []
    for m in metrics:
        v = np.asarray(values[m], dtype=float)
        std = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        rows.append({"metric": m, "mean": float(v.mean()), "std": std, "n_seeds": len(v),
                     "mean ± std": f"{v.mean():.3f} ± {std:.3f}"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments.

    Args:
        argv: Argument list; ``None`` means ``sys.argv[1:]``.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Evaluate a model or baseline on the validation or test split.")
    parser.add_argument("--config", required=True, help="Path to a YAML file in configs/.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", default=None, help="Saved .keras model (default: models/final_model.keras).")
    source.add_argument(
        "--weights", default=None,
        help="A .weights.h5 file saved by `src.train --save-weights`; the architecture is built from --config.",
    )
    source.add_argument("--baseline", choices=["majority"], default=None, help="Evaluate a built-in trivial baseline.")
    source.add_argument(
        "--probs", default=None,
        help="A .npy file of predicted probabilities (n_samples, n_classes) in the split's row order, "
             "e.g. saved by a baseline script.",
    )
    source.add_argument(
        "--summary", action="store_true",
        help="Only refresh the comparison table and figures of past evaluations.",
    )
    parser.add_argument(
        "--split", choices=["val", "test"], default="val",
        help="Split to evaluate. 'test' is for the FINAL model and the baselines only, once.",
    )
    parser.add_argument("--name", default=None, help="Name for titles and the output folder.")
    parser.add_argument("--k-errors", type=int, default=20, help="Number of confident mistakes to collect.")
    parser.add_argument(
        "--mel-threshold", type=float, default=None,
        help="Predict melanoma when its probability reaches this value (chosen on the validation split).",
    )
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Config overrides.")
    return parser.parse_args(argv)


def evaluation_splits(config: dict) -> dict[str, pd.DataFrame]:
    """The cleaned train / val / test metadata, in the same row order as ``make_datasets``.

    ``src.data.make_datasets`` builds its splits from the *cleaned* metadata
    (exact duplicate rows removed), so the evaluation must use the same
    frames, or the labels and the metadata rows would not line up.

    Args:
        config: The project configuration.

    Returns:
        A dictionary with keys ``"train"``, ``"val"`` and ``"test"``.
    """
    from src import data

    return {name: frame.reset_index(drop=True) for name, frame in data._prepared_splits(config).items()}


def load_model_for_evaluation(config: dict, model_path: str | None = None, weights_path: str | None = None):
    """Load the model to evaluate, from a full ``.keras`` file or from weights.

    ``src.train --save-weights`` saves only the weights, so for those the
    architecture is rebuilt with ``models.build_model(config)`` (the config
    must be the one the model was trained with) and the weights are loaded
    into it.

    Args:
        config: The project configuration.
        model_path: A saved ``.keras`` model, or ``None``.
        weights_path: A ``.weights.h5`` file, or ``None``. With neither,
            ``models/final_model.keras`` is used.

    Returns:
        ``(model, default_name)``.
    """
    import keras

    from src.config import resolve_path

    if weights_path:
        from src import models

        path = resolve_path(weights_path)
        model = models.build_model(config)
        model.load_weights(path)
        return model, path.name.removesuffix(".weights.h5")
    path = resolve_path(model_path) if model_path else resolve_path(config["paths"]["models_dir"]) / "final_model.keras"
    return keras.models.load_model(path, compile=False), path.stem


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point: evaluate one model or baseline and write the report files.

    Outputs go to ``<experiments_dir>/eval/<name>_<split>/``; the comparison
    table of every evaluation of that split is refreshed in
    ``<experiments_dir>/eval/summary_<split>.csv``, and the side-by-side
    figures in ``<experiments_dir>/eval/comparison_<split>/`` (see
    :func:`compare_models`).
    """
    from src.config import load_config, resolve_path

    args = parse_args(argv)
    config = load_config(args.config, args.set)
    class_names = list(config["data"]["classes"])
    class_ids = {c: i for i, c in enumerate(class_names)}
    eval_root = resolve_path(config["paths"]["experiments_dir"]) / "eval"

    if not args.summary:
        splits = evaluation_splits(config)
        metadata = splits[args.split]
        y_true = metadata["dx"].map(class_ids).to_numpy(dtype=int)

        if args.baseline == "majority":
            name = args.name or "majority_baseline"
            train_labels = splits["train"]["dx"].map(class_ids).to_numpy(dtype=int)
            y_prob = majority_baseline_probs(train_labels, len(y_true), len(class_names))
        elif args.probs:
            name = args.name or Path(args.probs).stem
            y_prob = np.load(resolve_path(args.probs))
        else:
            from src import data

            model, name = load_model_for_evaluation(config, args.model, args.weights)
            name = args.name or name
            # make_datasets does not shuffle val / test, so the predictions
            # come out in the same row order as `metadata`; checked below.
            dataset = data.make_datasets(config)[args.split]
            y_prob = model.predict(dataset, verbose=1)
            dataset_labels = np.concatenate([np.argmax(labels, axis=1) for _, labels in dataset])
            if not np.array_equal(dataset_labels, y_true):
                raise RuntimeError("Dataset order does not match the metadata order; is the split shuffled?")

        if len(y_prob) != len(y_true):
            raise RuntimeError(f"Got {len(y_prob)} predictions but the {args.split} split has {len(y_true)} samples.")

        y_pred = None
        if args.mel_threshold is not None:
            y_pred = threshold_predictions(y_prob, class_names.index("mel"), args.mel_threshold)
            if not args.name:
                name = f"{name}_mel{args.mel_threshold:g}"
        out_dir = eval_root / f"{name}_{args.split}"
        metrics = evaluate_predictions(
            y_true, y_prob, class_names, out_dir, name=name, metadata=metadata, k_errors=args.k_errors, y_pred=y_pred
        )
        print(format_summary(metrics))
        print(f"\nWrote evaluation files to {out_dir}")

    table = summarize_evaluations(eval_root, args.split)
    eval_root.mkdir(parents=True, exist_ok=True)
    table.to_csv(eval_root / f"summary_{args.split}.csv", index=False)
    print(f"\nAll evaluations on the {args.split} split:")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"Comparison figures and per-class tables in {compare_models(eval_root, args.split)}")


if __name__ == "__main__":
    main()
