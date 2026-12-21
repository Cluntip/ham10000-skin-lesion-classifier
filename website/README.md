# DermaScope Website (`website/`)

Isolated multi-model web application for the HAM10000 Skin-Lesion Classifier (React + TypeScript + Tailwind CSS + GSAP + FastAPI).

## Structure

- `frontend/` — Vite + React + GSAP (`@gsap/react`, `ScrollTrigger`, `matchMedia`) multi-page UI
- `backend/server.py` — FastAPI multi-model inference & live metrics API
- `models/{model_a,model_b,model_c}/` — drop exported `final_model.keras` files here to switch automatically from Preview Mode to Live Keras Inference

## Quick Run (Production Bundle)

```powershell
cd website/frontend
npm install
npm run build
cd ..
.\start.ps1
```

On Linux / macOS (from `website/`, after `pip install -r backend/requirements.txt`):

```bash
cd frontend && npm install && npm run build && cd ..
python -m uvicorn server:app --app-dir backend --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`.

> **Simulated mode.** Without model files the Live Lab shows *simulated* numbers (badged "Simulated"): they are not model predictions. For the presentation, copy the trained `final_model.keras` files in first (next section), so every card says "Live".

## Activating Live Trained Weights (After Colab Finishes)

Place exported `.keras` files in:
- `website/models/model_a/final_model.keras` (Model A — Custom CNN)
- `website/models/model_b/final_model.keras` (Model B — Frozen ResNet-50)
- `website/models/model_c/final_model.keras` (Model C — Fine-Tuned ResNet-50, or `../models/final_model.keras`)

Then click **Rescan Weights** in the Live Lab (requires Python with TensorFlow/Keras installed).
