"""Unit tests for src/evaluate.py (no TensorFlow needed)."""

import json

import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    FAILURE_CATEGORIES,
    build_error_table,
    compare_models,
    compute_metrics,
    error_rate_by,
    evaluate_predictions,
    failure_category_counts,
    find_worst_errors,
    load_evaluation,
    majority_baseline_probs,
    malignant_recall,
    most_common_confusions,
    per_class_table,
    summarize_evaluations,
)

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def one_hot_probs(labels, n_classes=7, confidence=0.9):
    """Probabilities that put `confidence` on the given labels."""
    probs = np.full((len(labels), n_classes), (1 - confidence) / (n_classes - 1))
    probs[np.arange(len(labels)), labels] = confidence
    return probs


def test_perfect_predictions_score_one():
    y = np.repeat(np.arange(7), 3)
    m = compute_metrics(y, one_hot_probs(y), CLASSES)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["macro_auc_ovr"] == 1.0
    assert m["melanoma_recall"] == 1.0
    assert m["malignant_recall"] == 1.0
    assert np.array_equal(np.diag(m["confusion_matrix"]), [3] * 7)
    json.dumps(m)  # must be JSON-serialisable


def test_majority_baseline_has_high_accuracy_but_low_macro_f1():
    # 90 nv + 10 mel; always predicting nv is the trivial baseline.
    y = np.array([5] * 90 + [4] * 10)
    m = compute_metrics(y, one_hot_probs(np.full(100, 5)), CLASSES)
    assert m["accuracy"] == pytest.approx(0.9)
    assert m["melanoma_recall"] == 0.0
    assert m["macro_f1"] < 0.5


def test_malignant_recall_counts_malignant_confusions_as_referrals():
    y_true = np.array([4, 4, 1, 5])  # mel, mel, bcc, nv
    y_pred = np.array([1, 5, 1, 5])  # mel->bcc (still referred), mel->nv (missed)
    assert malignant_recall(y_true, y_pred, CLASSES) == pytest.approx(2 / 3)


def test_wrong_shapes_raise():
    with pytest.raises(ValueError):
        compute_metrics(np.array([0, 1]), np.zeros((3, 7)), CLASSES)
    with pytest.raises(ValueError):
        compute_metrics(np.array([0, 1]), np.zeros((2, 5)), CLASSES)


def test_find_worst_errors_orders_by_confidence():
    y_true = np.array([0, 1, 2, 3])
    y_prob = np.array(
        [
            [0.9, 0.1, 0, 0, 0, 0, 0],    # correct
            [0.6, 0.4, 0, 0, 0, 0, 0],    # wrong, confidence 0.6
            [0.95, 0, 0.05, 0, 0, 0, 0],  # wrong, confidence 0.95
            [0, 0, 0, 1.0, 0, 0, 0],      # correct
        ]
    )
    assert find_worst_errors(y_true, y_prob, k=5).tolist() == [2, 1]
    assert find_worst_errors(y_true, y_prob, k=1).tolist() == [2]


def test_most_common_confusions():
    cm = np.zeros((7, 7), dtype=int)
    cm[4, 5] = 8   # mel -> nv
    cm[2, 4] = 3   # bkl -> mel
    table = most_common_confusions(cm, CLASSES, top=2)
    assert table.iloc[0][["true", "predicted", "count"]].tolist() == ["mel", "nv", 8]
    assert len(table) == 2


def test_error_table_and_rate_by_use_metadata():
    y_true = np.array([4, 5, 4])
    y_prob = one_hot_probs(np.array([5, 5, 4]))
    meta = pd.DataFrame({"image_id": ["a", "b", "c"], "dx_type": ["histo", "consensus", "histo"]})
    table = build_error_table(find_worst_errors(y_true, y_prob), y_true, y_prob, CLASSES, meta)
    assert table.loc[0, "image_id"] == "a"
    assert table.loc[0, "true"] == "mel" and table.loc[0, "predicted"] == "nv"
    assert "failure_category" in table

    rates = error_rate_by(meta, y_true, y_prob.argmax(1), "dx_type")
    assert rates.set_index("dx_type").loc["histo", "error_rate"] == pytest.approx(0.5)


def test_evaluate_predictions_writes_all_files(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 7, size=60)
    probs = rng.dirichlet(np.ones(7), size=60)
    evaluate_predictions(y, probs, CLASSES, tmp_path, name="random")
    for name in ("metrics.json", "confusion_matrix.png", "roc_curves.png", "top_confusions.csv", "worst_errors.csv",
                 "labels.npy", "probabilities.npy"):
        assert (tmp_path / name).exists(), name
    _, y_back, probs_back = load_evaluation(tmp_path)
    assert np.array_equal(y_back, y)
    assert np.allclose(probs_back, probs, atol=1e-6)


def test_majority_baseline_predicts_majority_with_chance_auc():
    train = np.array([5] * 8 + [4] * 2)
    probs = majority_baseline_probs(train, n_samples=4, n_classes=7)
    assert probs.shape == (4, 7)
    assert np.allclose(probs.sum(axis=1), 1)
    m = compute_metrics(np.array([5, 4, 5, 1]), probs, CLASSES)
    assert m["melanoma_recall"] == 0.0
    assert m["per_class"]["nv"]["auc"] == 0.5


def test_summarize_evaluations_sorts_by_macro_f1(tmp_path):
    y = np.repeat(np.arange(7), 3)
    evaluate_predictions(y, one_hot_probs(y), CLASSES, tmp_path / "good_val", name="good")
    evaluate_predictions(y, one_hot_probs(np.full(21, 5)), CLASSES, tmp_path / "majority_val", name="majority")
    evaluate_predictions(y, one_hot_probs(y), CLASSES, tmp_path / "final_test", name="final")
    table = summarize_evaluations(tmp_path, "val")
    assert table["model"].tolist() == ["good", "majority"]


def test_cli_majority_baseline_end_to_end(tmp_path):
    """Fake HAM10000 folder -> Ghada's splits -> majority baseline evaluation (no TensorFlow)."""
    from PIL import Image

    from src.evaluate import main

    raw = tmp_path / "raw"
    (raw / "images").mkdir(parents=True)
    rows = []
    for c, dx in enumerate(CLASSES):
        n_lesions = 20 if dx == "nv" else 6
        for k in range(n_lesions):
            image_id = f"ISIC_{c}{k:03d}"
            Image.new("RGB", (8, 6)).save(raw / "images" / f"{image_id}.jpg")
            rows.append({"lesion_id": f"HAM_{c}{k:03d}", "image_id": image_id, "dx": dx, "dx_type": "histo"})
    pd.DataFrame(rows).to_csv(raw / "HAM10000_metadata.csv", index=False)

    main([
        "--config", "configs/base.yaml", "--baseline", "majority",
        "--set", f"data.raw_dir={raw.as_posix()}", f"paths.experiments_dir={(tmp_path / 'exp').as_posix()}",
    ])
    out = tmp_path / "exp" / "eval" / "majority_baseline_val"
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["per_class"]["nv"]["recall"] == 1.0
    assert metrics["melanoma_recall"] == 0.0
    assert (tmp_path / "exp" / "eval" / "summary_val.csv").exists()
    assert (tmp_path / "exp" / "eval" / "comparison_val" / "metrics.png").exists()


def _three_models(root):
    """A perfect model, a model that misses every melanoma, and the majority baseline."""
    y = np.repeat(np.arange(7), 4)
    misses_mel = np.where(y == 4, 5, y)  # mel -> nv
    evaluate_predictions(y, one_hot_probs(y), CLASSES, root / "model_a_val", name="model_a")
    evaluate_predictions(y, one_hot_probs(misses_mel), CLASSES, root / "model_b_val", name="model_b")
    evaluate_predictions(y, one_hot_probs(np.full(len(y), 5)), CLASSES, root / "majority_val", name="majority")
    return y


def test_per_class_table_shows_which_class_fails(tmp_path):
    _three_models(tmp_path)
    evaluations = {n: json.loads((tmp_path / f"{n}_val" / "metrics.json").read_text()) for n in ("model_a", "model_b")}
    recall = per_class_table(evaluations, "recall")
    assert list(recall.columns) == CLASSES
    assert recall.loc["model_a", "mel"] == 1.0
    assert recall.loc["model_b", "mel"] == 0.0
    assert recall.loc["model_b", "bcc"] == 1.0


def test_compare_models_writes_tables_and_figures(tmp_path):
    _three_models(tmp_path)
    evaluate_predictions(np.arange(7), one_hot_probs(np.arange(7)), CLASSES, tmp_path / "final_test", name="final")
    out = compare_models(tmp_path, "val")
    for name in ("summary.csv", "per_class_recall.csv", "per_class_f1.csv", "metrics.png",
                 "confusion_matrices.png", "roc_mel.png"):
        assert (out / name).exists(), name
    summary = pd.read_csv(out / "summary.csv")
    assert summary["model"].tolist() == ["model_a", "model_b", "majority"]  # best macro-F1 first, no test rows

    only_two = compare_models(tmp_path, "val", names=["majority", "model_a"])
    assert pd.read_csv(only_two / "per_class_recall.csv")["model"].tolist() == ["majority", "model_a"]


def test_failure_category_counts():
    table = pd.DataFrame({"failure_category": ["look_alike", "look_alike", "rare_class", "", None]})
    counts = failure_category_counts(table)
    assert counts["look_alike"] == 2
    assert counts["rare_class"] == 1
    assert counts["unlabelled"] == 2
    assert set(FAILURE_CATEGORIES) <= set(counts.index)
    with pytest.raises(ValueError, match="lookalike"):
        failure_category_counts(pd.DataFrame({"failure_category": ["lookalike"]}))


def test_threshold_predictions_favours_the_class():
    from src.evaluate import threshold_predictions

    probs = np.array([[0.1, 0.0, 0.0, 0.0, 0.35, 0.55, 0.0],   # nv by argmax, mel at 0.35
                      [0.0, 0.0, 0.0, 0.0, 0.10, 0.90, 0.0]])
    assert threshold_predictions(probs, 4, 0.5).tolist() == [5, 5]
    assert threshold_predictions(probs, 4, 0.3).tolist() == [4, 5]


def test_compute_metrics_uses_given_predictions():
    y = np.array([4, 5, 5])
    probs = one_hot_probs(np.array([5, 5, 5]))
    assert compute_metrics(y, probs, CLASSES)["melanoma_recall"] == 0.0
    m = compute_metrics(y, probs, CLASSES, y_pred=np.array([4, 5, 5]))
    assert m["melanoma_recall"] == 1.0
    assert m["per_class"]["mel"]["auc"] == compute_metrics(y, probs, CLASSES)["per_class"]["mel"]["auc"]


def test_threshold_sweep_and_choice_trade_recall_for_precision():
    from src.evaluate import choose_threshold, threshold_sweep

    rng = np.random.default_rng(0)
    y = np.repeat([4, 5], [40, 160])
    probs = rng.dirichlet(np.ones(7), size=len(y)) * 0.3
    probs[:, 5] += 0.5
    probs[y == 4, 4] += rng.uniform(0.1, 0.45, size=40)   # melanomas: mel prob below nv
    probs /= probs.sum(1, keepdims=True)
    sweep = threshold_sweep(y, probs, CLASSES, "mel")
    assert sweep["mel_recall"].is_monotonic_decreasing          # lower threshold, more melanomas found
    base = compute_metrics(y, probs, CLASSES)["macro_f1"]
    t = choose_threshold(sweep, base, "mel", max_macro_f1_drop=0.02)
    chosen = sweep.set_index("threshold").loc[t]
    assert chosen["macro_f1"] >= base - 0.02
    assert chosen["mel_recall"] >= compute_metrics(y, probs, CLASSES)["melanoma_recall"]


def test_summarize_seeds_reports_mean_and_std(tmp_path):
    from src.evaluate import summarize_seeds

    y = np.repeat(np.arange(7), 4)
    for seed, flip in (("s1", 0), ("s2", 2), ("s3", 4)):
        pred = y.copy()
        pred[:flip] = 5
        evaluate_predictions(y, one_hot_probs(pred), CLASSES, tmp_path / f"final_{seed}_val", name=f"final_{seed}")
    table = summarize_seeds(tmp_path, ["final_s1", "final_s2", "final_s3"], "val").set_index("metric")
    accs = [1.0, 26 / 28, 24 / 28]
    assert table.loc["accuracy", "mean"] == pytest.approx(np.mean(accs))
    assert table.loc["accuracy", "std"] == pytest.approx(np.std(accs, ddof=1))
    assert table.loc["accuracy", "n_seeds"] == 3
