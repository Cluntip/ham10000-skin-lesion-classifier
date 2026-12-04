# CONTEXT.md — HAM10000 Skin-Lesion Classifier

> Read this first. It explains what we are building, who owns what, and the
> conventions every change must follow. Details live in `README.md`,
> `data/README.md`, `configs/README.md` and the spec PDF outside the repo
> (`AIE231_Course_Project_Specification-1.pdf`).

## 1. What we are doing

AIE231 Neural Networks course project (Alamein International University).
7-class classification of dermatoscopic skin-lesion images with
TensorFlow/Keras: a custom CNN trained from scratch, compared against
ResNet-50 / VGG16 transfer learning.

- **User:** dermatologist / GP wanting a second opinion on which pigmented
  lesion to prioritise for biopsy / referral.
- **Input:** RGB dermatoscopic image, resized to `224×224×3`, scaled to [0,1].
- **Output:** softmax over 7 classes (`akiec, bcc, bkl, df, mel, nv, vasc`).
- **Loss:** categorical cross-entropy with class weights.
- **Primary metric: macro-F1** — `nv` is ~67% of the data so accuracy lies
  (always-`nv` already scores ~67%). Macro-F1 weights every class equally.
- **Key secondary: melanoma recall** (missed melanoma = most expensive error),
  plus malignant-vs-benign recall.
- **Disclaimer (mandatory):** course project, NOT a diagnostic tool.

## 2. Dataset — HAM10000 (fits the spec)

- Source: Harvard Dataverse `doi:10.7910/DVN/DBW86T`, Kaggle mirror
  `kmader/skin-cancer-mnist-ham10000`. Licence **CC BY-NC 4.0**. Cite
  Tschandl et al. 2018. Raw data (~3 GB) is NOT in git; download with
  `python data/download.py` into `data/raw/`.
- **10,015 images / 7,470 lesions** (up to 6 images per lesion), all `600×450`
  RGB JPEGs. Class counts: `nv 6705, mel 1113, bkl 1099, bcc 514, akiec 327,
  vasc 142, df 115` (verify in EDA, do not hard-code).
- Why it qualifies: >=5,000 images ✓, 7 classes ✓, severe imbalance (58:1)
  + missing metadata (`57 age, 57 sex unknown, 234 localization unknown`) +
  multi-image lesions + 20-year 2-site device shift ✓, real clinical (not a
  toy) ✓, public academic licence ✓, one run <30 min on free Colab GPU ✓
  (7k train images, batch 32, ~30 epochs + early stopping).
- **Splitting is lesion-grouped:** every `lesion_id` stays in exactly one of
  train/val/test (70/15/15, seed 42, stratified by `dx` as close as whole
  lesions allow). Random splitting would leak near-duplicate images of the
  same lesion into test. Implemented in `src/data.py:split_by_lesion`, tested
  in `tests/test_data.py`. Image + lesion IDs are disjoint across splits.
- **No leakage rules:** fit scaler/encoder/imputer on train only; test split
  used once at the end; augmentation + class weights are train-only.
  `experiment.seed` varies runs, `data.split.seed` (42) fixes the split.

## 3. Who owns what (team of 5 — roles 1+3 merged)

| Member | Role | Owns (code) | Neural-net contribution |
|---|---|---|---|
| Ammar | Tech Lead + Baseline & Analysis Eng. | Problem formulation, `configs/`, `src/config.py`, `src/train.py`, merges, `notebooks/01_eda.ipynb`, baselines, final 3-seed results | Trains Model A (custom CNN), compares vs baselines |
| Ghada | Data Engineer | `src/data.py`, `data/`, splits, preprocessing, imbalance, augmentation | Imbalance + augmentation ablations — **MERGED (PR #1, `e5f16d5`)** |
| Marwan | Model Architect | `src/models.py` Models B/C, hand param counts, regularization, GradientTape step | Architecture + regularization ablations |
| Amr | Experimentation Engineer | Experiment runner, `experiments/` log, learning-curve plots | LR / batch-size / optimizer studies |
| Youssef | Evaluation & Deployment Eng. | `src/evaluate.py`, `src/predict.py`, `app/`, error analysis | Confusion matrix, ROC, failure analysis |

Spec work packages: `01_eda.ipynb` + baselines (Ammar) → Models B/C (Marwan)
→ tuning/ablations (Amr + Ghada) → test eval + `predict.py` + demo (Youssef).
Everyone commits from their own account on feature branches, PR reviewed by a
different member. Nobody is "only report/slides".

## 4. Repo map (conventions — do not break)

```
configs/   base.yaml = reference; every experiment extends it and changes ONE factor
           (`extends: base.yaml` + overrides; `--set` for one-offs; `--seed` varies run seed, keeps split)
data/      download.py + README (raw/ is git-ignored); audit via `python -m src.data`
src/       config.py (load_config, resolve_path, set_seed — no hard-coded paths)
           data.py (Ghada, DONE: load_metadata, split_by_lesion, preprocess_image/load_image shared by train+infer,
                    make_datasets TF pipeline with train-only flip+rot9°, compute_class_weights N/(K*n_k))
           baselines.py (Ammar, THIS MILESTONE: sklearn majority/logreg/MLP on 64px features, saves *_val.npy)
           models.py (Ammar: logreg/mlp/custom-CNN builders; Marwan: resnet50_frozen/finetune — still stubs)
           train.py (entry point, touches train+val only; optimizer sgd/sgd_momentum/adam; early-stop on val_loss)
           evaluate.py (Youssef owns full version on his branches; main still has stub — do NOT touch test split)
           predict.py (single-image inference, shares load_image)
notebooks/ 01_eda.ipynb (stub — Ammar to fill), 02_results.ipynb (stub),
           03_baseline_evaluation.ipynb + 04_model_evaluation.ipynb (exist ONLY on Youssef's branches, unmerged)
tests/     test_config.py, test_data.py (pass on main); test_baselines.py (added here, no TF needed)
experiments/ log + curves (checkpoints/tensorboard git-ignored); eval outputs go to experiments/eval/<name>_<split>/
docs/      milestone_*.md (per-milestone done/not-done + run commands) — added from milestone_3 on
```

Key interfaces to keep compatible:
- `src/data.py:load_image` is the single preprocessing used by train AND inference.
- Class order is `configs/base.yaml:data.classes` (`akiec, bcc, bkl, df, mel, nv, vasc`).
- Youssef's `src/evaluate.py` (on `youssef/eval-baselines-m2`) evaluates `--baseline majority`
  directly and any learned baseline via `--probs experiments/<name>_val.npy` with rows in
  `_prepared_splits` order. `src/baselines.py` in this milestone produces exactly those `.npy`
  files so the two branches compose without conflict.
- `src/models.py:build_model(config)` dispatches on `config["model"]["name"]`.

## 5. Git state (Dec 2026)

- `main @ e5f16d5` = PR #1 (Ghada data-engineering) merged. Clean, tests pass (13 passed, 1 skipped — TF not installed locally).
- Unmerged remote work (do NOT reimplement, compose with it):
  `youssef/eval-baselines-m2` (majority baseline + eval + 03 notebook — expects
  `experiments/logreg_baseline_val.npy` from Ammar's baseline script),
  `youssef/eval-models-m3`, `youssef/eval-deploy-m1`, `amr/experiment-tracking`.
- Branch convention: `<name>/<topic>` (e.g. `ghada/lesion-split`), except
  milestone branches which are literally `milestone_N`.
- Test discipline: `val` is default everywhere; `--split test` only for the final
  model + baselines, once. Any test tuning voids the experimentation marks.

## 6. Milestones (spec §5 — ungraded checkpoints, only Week 14 graded)

- M1 Topic settled (W9): DONE — problem, dataset, metric, roles, repo.
- M2 Baselines ready (W10): EDA + leak-free splits (splits DONE) + both baselines measured.
  → `docs/milestone_3.md` in this branch covers Ammar's share: sklearn baselines + Model A,
  wired so Youssef's 03 notebook can consume them.
- M3 Models training (W12): A/B/C end-to-end + hand counts + curves + log started.
- M4 Results frozen (W13): tuning + 4 ablations, 3-seed final, test eval once, error analysis.
- Final (W14): tag `v1.0`, report PDF + slides in `report/`, 10-min pitch + live demo + individual Q&A.

## 7. How to work here

```bash
git checkout -b <name>/<topic>            # or milestone_N
python -m pip install -r requirements.txt # Colab: GPU runtime, check !pip list vs pins (TF 2.21, Py 3.13)
python data/download.py
python -m src.data --config configs/base.yaml --save-split
python -m src.baselines --config configs/base.yaml --model logreg   # this milestone, CPU-only
python -m src.train --config configs/base.yaml                      # GPU, train+val only
pytest
```

Rules: functions have docstrings; no hard-coded paths (`resolve_path`); no
preprocessing duplicated between train and inference; log every run in
`experiments/`; one-factor-at-a-time tuning from `base.yaml`.
