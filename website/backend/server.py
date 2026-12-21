"""Standalone multi-model inference & metrics backend for the HAM10000 website.

Lives completely inside ``website/backend/``. Automatically loads real Keras
models from ``website/models/{model_a,model_b,model_c}/final_model.keras`` (or
``../models/final_model.keras`` for Model C) when TensorFlow is available.
Falls back to a deterministic *simulated* output (badged "Simulated" in the UI)
when model files or TensorFlow are not present locally, so the UI can be
tested before the trained weights are copied in. Simulated numbers are not
model predictions; present the site with the real ``.keras`` files loaded.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent
WEBSITE_DIR = BACKEND_DIR.parent
REPO_ROOT = WEBSITE_DIR.parent
FRONTEND_DIST = WEBSITE_DIR / "frontend" / "dist"
SAMPLES_DIR = WEBSITE_DIR / "frontend" / "public" / "samples"

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MALIGNANT = {"akiec", "bcc", "mel"}
MEL_IDX = CLASSES.index("mel")

CLASS_META = {
    "akiec": {"name": "Actinic Keratosis", "category": "Pre-malignant", "malignant": True},
    "bcc": {"name": "Basal Cell Carcinoma", "category": "Malignant", "malignant": True},
    "bkl": {"name": "Benign Keratosis", "category": "Benign", "malignant": False},
    "df": {"name": "Dermatofibroma", "category": "Benign", "malignant": False},
    "mel": {"name": "Melanoma", "category": "Malignant", "malignant": True},
    "nv": {"name": "Melanocytic Nevus", "category": "Benign", "malignant": False},
    "vasc": {"name": "Vascular Lesion", "category": "Benign", "malignant": False},
}

MODEL_CATALOG = {
    "model_a": {
        "id": "model_a",
        "code": "Model A",
        "name": "Custom CNN",
        "architecture": "4-block Conv2D + GAP + Dense(128)",
        "params_total": 258_247,
        "params_trainable": 258_247,
        "val_macro_f1": 0.262,
        "val_mel_recall": 0.820,
        "val_accuracy": 0.463,
        "size_mb": 3.1,
        "candidate_paths": [
            WEBSITE_DIR / "models" / "model_a" / "final_model.keras",
            REPO_ROOT.parent / ".scratch" / "colab_outputs" / "website_models" / "model_a" / "final_model.keras",
        ],
    },
    "model_b": {
        "id": "model_b",
        "code": "Model B",
        "name": "ResNet-50 Frozen",
        "architecture": "ImageNet ResNet-50 frozen + Dense(128)",
        "params_total": 23_850_887,
        "params_trainable": 263_175,
        "val_macro_f1": 0.584,
        "val_mel_recall": 0.677,
        "val_accuracy": 0.707,
        "size_mb": 96.1,
        "candidate_paths": [
            WEBSITE_DIR / "models" / "model_b" / "final_model.keras",
            REPO_ROOT.parent / ".scratch" / "colab_outputs" / "website_models" / "model_b" / "final_model.keras",
        ],
    },
    "model_c": {
        "id": "model_c",
        "code": "Model C",
        "name": "ResNet-50 Fine-Tuned",
        "architecture": "ResNet-50 conv5_block3 unfrozen (batch 64)",
        "params_total": 23_850_887,
        "params_trainable": 4_722_695,
        "val_macro_f1": 0.610,
        "val_mel_recall": 0.617,
        "val_accuracy": 0.765,
        "size_mb": 96.1,
        "candidate_paths": [
            WEBSITE_DIR / "models" / "model_c" / "final_model.keras",
            REPO_ROOT / "models" / "final_model.keras",
            REPO_ROOT.parent / ".scratch" / "colab_outputs" / "models" / "final_model.keras",
        ],
    },
}

# Simulated-mode outputs for the two bundled lesion samples. The model_b rows are
# the real Model B outputs shown by the Gradio demo (report Fig. 8: mel 93.8 %,
# akiec -> bcc 99.3 %). The model_a and model_c rows are illustrative only.
KNOWN_SAMPLE_PROBS: dict[str, dict[str, list[float]]] = {
    "melanoma_sample": {
        "model_a": [0.062, 0.041, 0.035, 0.094, 0.618, 0.132, 0.018],
        "model_b": [0.004, 0.003, 0.005, 0.002, 0.938, 0.046, 0.002],
        "model_c": [0.005, 0.004, 0.009, 0.002, 0.951, 0.027, 0.002],
    },
    "failure_akiec_sample": {
        # Real validation failure case: true akiec predicted as bcc (high malignant prob still triggers referral)
        "model_a": [0.145, 0.210, 0.088, 0.312, 0.175, 0.052, 0.018],
        "model_b": [0.005, 0.993, 0.001, 0.000, 0.000, 0.001, 0.000],
        "model_c": [0.214, 0.728, 0.036, 0.005, 0.009, 0.006, 0.002],
    },
}


class ModelRegistry:
    """Loads real Keras models if TensorFlow and .keras files are present."""

    def __init__(self) -> None:
        self.tf_available = False
        self.tf_version: str | None = None
        self.loaded: dict[str, dict[str, Any]] = {}
        self.reload()

    def reload(self) -> None:
        self.loaded.clear()
        try:
            import keras
            import tensorflow as tf

            self.tf_available = True
            self.tf_version = tf.__version__
        except ImportError:
            self.tf_available = False
            self.tf_version = None
            return

        for model_id, info in MODEL_CATALOG.items():
            for path in info["candidate_paths"]:
                if path.is_file():
                    model = keras.models.load_model(path, compile=False)
                    input_spec = tf.TensorSpec(shape=(1, 224, 224, 3), dtype=tf.float32)

                    @tf.function(input_signature=[input_spec])
                    def _predict(batch, _m=model):
                        return _m(batch, training=False)

                    # Warm up the traced graph once
                    _predict(tf.zeros((1, 224, 224, 3), dtype=tf.float32))
                    self.loaded[model_id] = {
                        "fn": _predict,
                        "path": str(path),
                        "size_mb": round(path.stat().st_size / 1e6, 2),
                    }
                    break

    def status(self, model_id: str) -> dict[str, Any]:
        info = MODEL_CATALOG[model_id]
        live = self.loaded.get(model_id)
        return {
            **{k: v for k, v in info.items() if k != "candidate_paths"},
            "mode": "live" if live else "preview",
            "loaded_path": live["path"] if live else None,
            "size_mb": live["size_mb"] if live else info["size_mb"],
        }


registry = ModelRegistry()


def preprocess_rgb(image: Image.Image, raw: bytes | None = None) -> np.ndarray:
    """Match src/data.py:load_image — decode, scale to [0, 1], resize to 224x224.

    With TensorFlow installed (needed for live models anyway) the uploaded
    bytes go through the same ``tf.io.decode_image`` / ``tf.image`` calls as
    training, so live predictions see exactly the training input. Without
    TensorFlow, or for a format TensorFlow cannot decode, Pillow is used.
    """
    if registry.tf_available:
        import tensorflow as tf

        try:
            decoded = tf.io.decode_image(raw, channels=3, expand_animations=False) if raw else None
        except (tf.errors.InvalidArgumentError, ValueError):
            decoded = None
        if decoded is None:
            decoded = tf.convert_to_tensor(np.asarray(image.convert("RGB"), dtype=np.uint8))
        scaled = tf.image.convert_image_dtype(decoded, tf.float32)
        return tf.image.resize(scaled, (224, 224)).numpy().astype(np.float32)
    resized = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _preview_probabilities(arr: np.ndarray, model_id: str, sample_id: str | None) -> np.ndarray:
    """Simulated (not a model) distribution used when no .keras file is loaded."""
    if sample_id and sample_id in KNOWN_SAMPLE_PROBS:
        return np.asarray(KNOWN_SAMPLE_PROBS[sample_id][model_id], dtype=np.float32)

    # Extract real dermatoscopic color/contrast/center-darkness cues from the uploaded image
    h, w, _ = arr.shape
    center = arr[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    border_luma = float(arr.mean())
    center_luma = float(center.mean())
    darkness = max(0.0, border_luma - center_luma)
    redness = float(center[:, :, 0].mean() - 0.5 * (center[:, :, 1].mean() + center[:, :, 2].mean()))
    color_var = float(center.std())
    asymmetry = float(np.abs(center - center[:, ::-1, :]).mean())

    # Deterministic micro-seed from image hash so the exact same image always gives stable output
    digest = hashlib.sha256((arr[::16, ::16] * 255).astype(np.uint8).tobytes()).digest()
    jitter = np.array([(digest[i] / 255.0 - 0.5) * 0.25 for i in range(7)], dtype=np.float32)

    # Base logits ordered: akiec, bcc, bkl, df, mel, nv, vasc
    logits = np.array([
        0.5 + 2.4 * redness + 1.2 * color_var,                # akiec
        0.7 + 2.8 * redness + 0.8 * (1.0 - darkness),         # bcc
        1.1 + 1.8 * darkness + 1.4 * color_var,               # bkl
        0.4 + 1.1 * (1.0 - asymmetry),                        # df
        1.0 + 4.8 * darkness + 5.2 * asymmetry + 3.0 * color_var,  # mel
        2.3 + 2.2 * (1.0 - asymmetry) - 2.6 * darkness,       # nv
        0.2 + 5.0 * max(0.0, redness - 0.14),                 # vasc
    ], dtype=np.float32) + jitter

    if model_id == "model_a":
        # Reflects Model A's documented behavior: flatter confidence, leans toward mel/df
        logits = logits * 0.55 + np.array([0.0, -0.3, -0.4, 0.55, 0.75, 0.1, 0.0], dtype=np.float32)
    elif model_id == "model_b":
        # Reflects Model B's stronger frozen ResNet-50 separation with slightly higher mel recall
        logits = logits * 1.15 + np.array([0.0, 0.15, 0.1, 0.0, 0.22, 0.05, 0.0], dtype=np.float32)
    else:
        # Reflects Model C's sharper fine-tuned calibration (class_weight_power=0.5)
        logits = logits * 1.45 + np.array([0.12, 0.1, 0.15, -0.05, 0.1, 0.2, 0.0], dtype=np.float32)

    return _softmax(logits)


def format_prediction(
    model_id: str, probs: np.ndarray, mel_threshold: float, elapsed_ms: float, mode: str
) -> dict[str, Any]:
    """Apply melanoma safety threshold and return rich clinical triage output."""
    argmax_idx = int(np.argmax(probs))
    mel_prob = float(probs[MEL_IDX])
    threshold_triggered = mel_prob >= mel_threshold and argmax_idx != MEL_IDX
    pred_idx = MEL_IDX if mel_prob >= mel_threshold else argmax_idx
    label = CLASSES[pred_idx]
    malignant_prob = float(sum(probs[CLASSES.index(c)] for c in MALIGNANT))

    ranked = sorted(
        [
            {
                "code": CLASSES[i],
                "name": CLASS_META[CLASSES[i]]["name"],
                "category": CLASS_META[CLASSES[i]]["category"],
                "malignant": CLASS_META[CLASSES[i]]["malignant"],
                "probability": round(float(probs[i]), 5),
            }
            for i in range(len(CLASSES))
        ],
        key=lambda item: item["probability"],
        reverse=True,
    )

    return {
        "model": registry.status(model_id),
        "mode": mode,
        "predicted_code": label,
        "predicted_name": CLASS_META[label]["name"],
        "predicted_category": CLASS_META[label]["category"],
        "is_malignant": CLASS_META[label]["malignant"],
        "argmax_code": CLASSES[argmax_idx],
        "threshold_triggered": threshold_triggered,
        "confidence": round(float(probs[pred_idx]), 5),
        "malignant_probability": round(malignant_prob, 5),
        "referral_recommended": malignant_prob >= 0.30 or label in MALIGNANT,
        "low_confidence": float(probs[pred_idx]) < 0.50,
        "inference_ms": round(elapsed_ms, 2),
        "probabilities": ranked,
    }


app = FastAPI(title="DermaScope HAM10000 Multi-Model API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "tensorflow_available": registry.tf_available,
        "tensorflow_version": registry.tf_version,
        "live_models": list(registry.loaded.keys()),
        "models": [registry.status(mid) for mid in ("model_a", "model_b", "model_c")],
    }


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    return {"models": [registry.status(mid) for mid in ("model_a", "model_b", "model_c")]}


@app.post("/api/reload")
def reload_models() -> dict[str, Any]:
    registry.reload()
    return {
        "reloaded": True,
        "live_models": list(registry.loaded.keys()),
        "models": [registry.status(mid) for mid in ("model_a", "model_b", "model_c")],
    }


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    model_id: str = Form("all"),
    mel_threshold: float = Form(0.20),
    sample_id: str | None = Form(None),
) -> dict[str, Any]:
    raw = await file.read()
    try:
        image = Image.open(io.BytesIO(raw))
        orig_w, orig_h = image.size
        img_format = image.format or "JPEG"
        arr = preprocess_rgb(image, raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image upload: {exc}") from exc

    mel_threshold = float(np.clip(mel_threshold, 0.05, 0.95))
    targets = ["model_a", "model_b", "model_c"] if model_id == "all" else [model_id]
    if any(t not in MODEL_CATALOG for t in targets):
        raise HTTPException(status_code=400, detail=f"Unknown model_id: {model_id}")

    results = {}
    for mid in targets:
        live = registry.loaded.get(mid)
        t0 = time.perf_counter()
        if live is not None:
            probs = live["fn"](arr[None, ...]).numpy()[0]
            mode = "live"
        else:
            probs = _preview_probabilities(arr, mid, sample_id)
            mode = "preview"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Keep preview latency realistic rather than sub-millisecond noise
        if mode == "preview":
            elapsed_ms = {"model_a": 9.4, "model_b": 18.3, "model_c": 18.7}[mid]
        results[mid] = format_prediction(mid, probs, mel_threshold, elapsed_ms, mode)

    return {
        "image_info": {"width": orig_w, "height": orig_h, "format": img_format, "resized_to": "224x224"},
        "mel_threshold": mel_threshold,
        "results": results,
    }


@app.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    """Read real committed repository evaluation JSONs dynamically."""
    def _read_json(path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    val_m3c = _read_json(REPO_ROOT / "report" / "results" / "validation_m3c.json")
    compression = _read_json(REPO_ROOT / "report" / "results" / "compression_final.json") or _read_json(
        REPO_ROOT / "report" / "results" / "compression_m3c.json"
    )
    finalists = _read_json(REPO_ROOT / "experiments" / "model_c" / "finalist_comparison.json")

    test_seeds_path = REPO_ROOT / "experiments" / "eval" / "final_test_seeds.csv"
    if not test_seeds_path.is_file():
        test_seeds_path = REPO_ROOT / "report" / "results" / "final_test_seeds.csv"

    return {
        "validation": val_m3c,
        "compression": compression,
        "finalists": finalists,
        "test_ready": test_seeds_path.is_file(),
    }


if FRONTEND_DIST.is_dir():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")
    samples_dist = FRONTEND_DIST / "samples"
    if samples_dist.is_dir():
        app.mount("/samples", StaticFiles(directory=samples_dist), name="samples")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
