# Milestone 3 — Baseline & Analysis Engineer (Ammar)

Branch: `milestone_3` → PR into `main`. Owner: Ammar (Tech Lead + Baseline &
Analysis Engineer, spec §4 roles 1+3 merged).

> Scope for now: the two baselines + Model A builders + the contract Youssef's
> evaluation branch expects. EDA content, real-data numbers, Models B/C,
> tuning/ablations and deployment come later.

## 1. Done before this branch (on `main @ e5f16d5`)

- Ghada's data engineering merged (PR #1): `src/data.py` lesion-grouped
  70/15/15 split, train-only class weights + augmentation, `data/download.py`,
  audit + `tests/test_data.py`.
- Skeletons only: `notebooks/01_eda.ipynb` (2 cells: title + `load_config`),
  `src/models.py` (all builders raised `NotImplementedError`),
  `src/evaluate.py` (stub), no baseline script, no `.npy` outputs.
- Unmerged (do not duplicate): `youssef/eval-baselines-m2` already implements
  `majority_baseline_probs`, full `evaluate.py --baseline majority` /
  `--probs`, and `notebooks/03_baseline_evaluation.ipynb`, which explicitly
  expects `experiments/logreg_baseline_val.npy` **from Ammar's baseline
  script**. This milestone provides exactly that file.

## 2. Done in this branch

| File | What |
|---|---|
| `CONTEXT.md` | Repo entry point: problem, dataset fit, roles, conventions, git state, milestone map |
| `src/baselines.py` | CPU-only sklearn baselines. `majority` (train priors, identical to Youssef's), `logreg` (`LogisticRegression(max_iter=1000)`), `mlp` (`MLPClassifier(128, relu, early-stopping)`). PIL 64×64 features, `StandardScaler` fit on train only, row order = `_prepared_splits` so `.npy` lines up with `evaluate.py`. CLI saves `experiments/<model>_baseline_<split>.npy` + prints accuracy/macro-F1. Default `--split val`; `--split test` only once at the end |
| `src/models.py` | Implemented `build_logreg_baseline` (Flatten→Dense-softmax, 1,053,703 params @224px), `build_mlp_baseline` (Flatten→Dense128→Dropout→Dense-softmax, 19,268,615 params), `build_custom_cnn` Model A (4×Conv 32/64/128/128 + GAP + Dense128 + Dropout + softmax, **258,247 params** with per-layer hand counts in the docstring). `MODEL_BUILDERS` now has `logreg/mlp/custom_cnn`; B/C stay stubs for Marwan |
| `tests/test_baselines.py` | 9 tests: majority priors, feature scaling, sklearn prob validity, unseen-class reinsertion, Keras output shapes + hand-count check (TF tests skip gracefully without TF — 6 passed / 3 skipped locally, 19 passed / 4 skipped full suite) |
| `docs/milestone_3.md` | This file |

## 3. Not done (rest later — do not count as missing)

- `01_eda.ipynb` content (class/missing/dupe/lesion/image-size/sample-images +
  findings→decisions list). Blocked on `data/raw/` download; audit command is ready.
- Real-data baseline numbers (needs Colab + `data/download.py`; CPU, no GPU).
- Model A training curves + vs-baseline comparison (`02_results.ipynb`).
- Models B/C, GradientTape step (Marwan); LR/batch/optimizer + 4 ablations
  (Amr/Ghada); full test eval + error analysis + `predict.py` + demo merge
  (Youssef); results table, `report/`, tag `v1.0`.

## 4. How to run (Colab CPU is enough for baselines)

```bash
git checkout milestone_3
python -m pip install -r requirements.txt
python data/download.py
python -m src.data --config configs/base.yaml --save-split
python -m src.baselines --config configs/base.yaml --model majority
python -m src.baselines --config configs/base.yaml --model logreg
python -m src.baselines --config configs/base.yaml --model mlp
pytest -q
```

Then (on Youssef's branch or after it merges):

```bash
python -m src.evaluate --config configs/base.yaml --baseline majority
python -m src.evaluate --config configs/base.yaml --probs experiments/logreg_baseline_val.npy
python -m src.evaluate --config configs/base.yaml --probs experiments/mlp_baseline_val.npy
```

Keras baselines / Model A (needs GPU runtime):

```bash
python -m src.train --config configs/base.yaml --set model.name=logreg
python -m src.train --config configs/base.yaml --set model.name=custom_cnn
```

## 5. Verification

- `pytest -q` → `19 passed, 4 skipped` (skips = TF/Keras-only checks; they run on Colab).
- Hand counts: `logreg 1,053,703`, `mlp 19,268,615`, `custom_cnn 258,247` — must equal
  `model.count_params()` / `summary()` (asserted in tests for logreg + custom CNN).
- Contract: `experiments/*_baseline_val.npy` shape `(n_val, 7)`, rows sum to 1,
  row order = val split order, consumable by `--probs` without modification.
- Checklist: docstrings ✓, no hard-coded paths (`resolve_path`) ✓, no
  preprocessing duplicated (baselines use PIL mirror of `load_image`; train/infer
  still share `load_image`) ✓, test split untouched (default `val`) ✓.

## 6. Next steps

1. Download data on Colab, run the three commands in §4, paste accuracy/macro-F1
   into the M2 results table.
2. Fill `01_eda.ipynb` from the audit output + sample images; end with
   findings→decisions.
3. Train `custom_cnn` (Model A) on GPU, compare vs baselines in `02_results.ipynb`.
4. Merge Youssef's `eval-baselines-m2` (resolving the two `majority_baseline_probs`
   copies — keep his `evaluate.py`, keep this `baselines.py`), then proceed to M4
   tuning/ablations.
