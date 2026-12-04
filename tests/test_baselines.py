"""Tests for src/baselines.py and the Keras baseline / Model A builders (owner: Ammar)."""

import numpy as np
import pandas as pd
import pytest

from src.baselines import (
    BASELINE_IMAGE_SIZE,
    load_feature_matrix,
    majority_baseline_probs,
    predict_probs,
    train_sklearn_baseline,
)


def test_majority_baseline_predicts_majority_class():
    train_labels = np.array([5, 5, 5, 4, 1])
    probs = majority_baseline_probs(train_labels, n_samples=4, n_classes=7)
    assert probs.shape == (4, 7)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    # Every row is the train prior; argmax is class 5 (nv in the real ordering).
    assert (probs.argmax(axis=1) == 5).all()
    np.testing.assert_allclose(probs[0, 5], 0.6)


def test_majority_baseline_rejects_empty_train_labels():
    with pytest.raises(ValueError):
        majority_baseline_probs(np.array([], dtype=int), n_samples=2, n_classes=7)


def test_load_feature_matrix_scales_to_unit_range(tmp_path):
    from PIL import Image

    for name in ("ISIC_a", "ISIC_b"):
        Image.new("RGB", (8, 6), color=(255, 0, 0)).save(tmp_path / f"{name}.jpg")
    frame = pd.DataFrame(
        {
            "image_id": ["ISIC_a", "ISIC_b"],
            "lesion_id": ["les_1", "les_2"],
            "dx": ["nv", "mel"],
            "image_path": [tmp_path / "ISIC_a.jpg", tmp_path / "ISIC_b.jpg"],
        }
    )
    X, y = load_feature_matrix(frame, {"nv": 5, "mel": 4}, image_size=(4, 5))
    assert X.shape == (2, 4 * 5 * 3)
    assert X.dtype == np.float32
    assert X.min() >= 0.0 and X.max() <= 1.0
    assert y.tolist() == [5, 4]


def test_sklearn_baselines_output_valid_probabilities():
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(60, 48)).astype(float)
    y_train = np.array([i % 3 for i in range(60)])
    X_eval = rng.normal(size=(10, 48))
    for model in ("logreg", "mlp"):
        scaler, clf = train_sklearn_baseline(X_train, y_train, model, seed=42)
        probs = predict_probs(scaler, clf, X_eval, n_classes=3)
        assert probs.shape == (10, 3)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_sklearn_baseline_rejects_unknown_model():
    with pytest.raises(ValueError, match="Unknown sklearn baseline"):
        train_sklearn_baseline(np.zeros((4, 4)), np.zeros(4, dtype=int), "resnet", seed=0)


def test_predict_probs_reinserts_unseen_classes():
    from sklearn.dummy import DummyClassifier

    X_train = np.zeros((6, 4))
    y_train = np.array([0, 0, 2, 2, 2, 2])  # class 1 never seen in training
    clf = DummyClassifier(strategy="prior").fit(X_train, y_train)
    full = predict_probs(_IdentityScaler(), clf, np.zeros((3, 4)), n_classes=3)
    assert full.shape == (3, 3)
    assert (full[:, 1] == 0).all()


class _IdentityScaler:
    """Test-only scaler that leaves features untouched."""

    def transform(self, X):
        return np.asarray(X, dtype=float)


def _baseline_config(image_size=(32, 32)):
    return {
        "experiment": {"seed": 42},
        "data": {
            "classes": ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"],
            "image_size": list(image_size),
        },
        "model": {"dropout": 0.3},
    }


def test_keras_logreg_builder_output_and_param_count():
    keras = pytest.importorskip("keras")
    from src.models import build_logreg_baseline

    config = _baseline_config((32, 32))
    model = build_logreg_baseline(config)
    assert model.output_shape == (None, 7)
    # Dense = inputs × units + units.
    assert model.count_params() == 32 * 32 * 3 * 7 + 7
    prob = model.predict(np.zeros((1, 32, 32, 3), dtype=np.float32), verbose=0)
    np.testing.assert_allclose(prob.sum(), 1.0, atol=1e-5)


def test_keras_custom_cnn_hand_count_matches_summary():
    pytest.importorskip("keras")
    from src.models import build_custom_cnn

    config = _baseline_config((224, 224))
    model = build_custom_cnn(config)
    assert model.output_shape == (None, 7)
    # Hand count from the docstring; must match model.summary().
    assert model.count_params() == 258247


def test_build_model_dispatches_to_new_builders():
    pytest.importorskip("keras")
    from src.models import build_model

    for name in ("logreg", "mlp", "custom_cnn"):
        model = build_model(_baseline_config((32, 32)) | {"model": {"name": name, "dropout": 0.3}})
        assert model.output_shape == (None, 7)
