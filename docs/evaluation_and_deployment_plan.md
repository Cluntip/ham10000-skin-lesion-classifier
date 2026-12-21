# Evaluation and deployment plan

Owner: Youssef (Evaluation & Deployment Engineer). Draft for checkpoint 1; feeds report sections 6 (Results and error analysis) and 7 (Deployment).

## 1. Metrics

| Metric | Role | Why |
|---|---|---|
| **Macro-F1** | Primary; used for model selection on the validation set | `nv` is ~67 % of the images, so a model that always says `nv` gets ~67 % accuracy. Macro-F1 gives every class the same weight, including rare dangerous ones. |
| **Melanoma recall** | Key secondary | A missed melanoma is the most expensive error. |
| **Malignant recall** | Secondary | Share of `akiec` / `bcc` / `mel` lesions predicted as *any* malignant class. This answers the screening question "would this lesion be referred?". Calling a melanoma a BCC still gets a biopsy. |
| Accuracy, balanced accuracy | Reported | Required by the spec. Shown next to the majority baseline to show why accuracy misleads here. |
| Per-class precision / recall / F1, confusion matrix | Reported | Show *which* classes fail. |
| One-vs-rest ROC + AUC per class, macro AUC | Reported | Measures ranking quality without depending on the threshold. |

All of these come from `src.evaluate.compute_metrics`.

## 2. Which split is used for what

- **Validation split:** all model comparisons, tuning and ablations. It also gets the confusion matrix, ROC and failure cases for **every** model (A, B, C and the baselines), as the role requires. Command: `python -m src.evaluate --config <cfg> --model <file>` (`--split val` is the default).
- **Test split:** used **once**, at the end, for the final model (3 seeds) and the two baselines. It has to be asked for explicitly with `--split test`. No decision is changed after looking at the test results.
- Every image of one lesion stays in one split (`group_by: lesion_id`), so test images are never near-duplicates of training images.

## 3. Interfaces I depend on (to agree with the team)

| With | What I need |
|---|---|
| Ghada (data) | `make_datasets(config)["val"/"test"]` is **not shuffled** (✅ in her pipeline). `evaluate.py` takes its metadata from the same cleaned splits (`data._prepared_splits`) and stops if the label order differs. Training and inference share `data.load_image` / `data.preprocess_image`; `predict.py` calls them directly. |
| Ammar / Marwan (models, training) | Models output a **softmax over the 7 classes in `data.classes` order**. Save the final model with `src.predict.save_artifacts(model, config)`. |
| Ammar (baselines) | The learned baseline saves its validation probabilities as a `.npy` array of shape `(n_val, 7)` in the row order of the validation split. `python -m src.evaluate --config configs/base.yaml --probs <file>.npy --name logreg_baseline` then produces the same metrics and plots as for the neural models. The majority baseline is built into `evaluate.py` (`--baseline majority`): it uses the training-set class frequencies for every image. |
| Amr (experiments) | `metrics.json` from each evaluation can be added to the experiment log (to connect with `src/tracking.py` once PR #4 is merged). |
| Marwan / Ammar (trained models) | `src.train --save-weights` saves `.weights.h5` files. `evaluate.py --weights <file> --config <training config>` rebuilds the architecture with `models.build_model` and loads them. Name them `experiments/checkpoints/<model name>_seed<seed>.weights.h5` (e.g. `resnet50_frozen_seed42.weights.h5`) and share them (Drive), because they are not in git. `python -m src.run_evaluation val` evaluates the ones it finds and can re-train a missing one with its owner's command. |
| Ammar (final model) | The final model is chosen on **validation** (3 seeds). Then `predict.py --export-weights <w> --config <cfg>` writes `models/final_model.keras` + `inference_config.json`, and `python -m src.run_evaluation test ... --confirm-final` runs the test split once. The baselines' test probabilities come from `python -m src.baselines --model logreg/mlp --split test`. |

## 4. Error analysis protocol

1. Run `evaluate.py` on the final model. It writes `worst_errors.csv`, the 20 most confident mistakes with their probabilities and metadata, and `worst_errors.png`, a gallery of those images.
2. Look at each image and fill in the `failure_category` and `explanation` columns by hand. The planned categories are:
   - **Look-alike classes**, e.g. `mel` vs `nv`, or `bkl` vs `mel`. These are visually similar even for dermatologists.
   - **Image quality / artefacts**: hair, ruler marks, ink, vignetting, blur or bad lighting.
   - **Rare class**: `df` and `vasc` have only about 100 to 140 images each.
   - **Possible label noise**: diagnoses confirmed by `consensus` or `follow_up` instead of `histo`. Check this with `error_rate_by(metadata, ..., "dx_type")`.
   - **Unusual pattern**: an atypical body site or age, checked with `error_rate_by(..., "localization")`.
3. Take the most common confusion from `top_confusions.csv` and propose one fix. Candidates are a higher class weight for the missed class, targeted augmentation, or a lower decision threshold for `mel` chosen on the validation set. Test the fix on the validation set if there is time.

## 5. Deployment

- **Artefacts:** `models/final_model.keras` plus `models/inference_config.json`. See `models/README.md`.
- **Entry point:** `python -m src.predict image.jpg` returns the class, the confidence, all 7 probabilities and the total malignant probability.
- **Demo:** a Gradio app (`python app/app.py`) with top-3 classes, a low-confidence warning and a referral note. It includes example images, one of them a known failure case.
- **Measurements** (from `python -m src.predict img.jpg --benchmark 50`):
  - Inference time per image: mean ± std after 5 warm-up runs, measured on both the Colab CPU and the Colab GPU.
  - Model size on disk in MB.
- **First measurements:** Colab T4, 26 Nov 2026. The model was untrained but has the final ResNet-50 size, and the image was 600×450 like the HAM10000 images. These numbers must be re-measured with the final model.

  | Version | Inference time per image (mean ± std, 50 runs) | Model size |
  |---|---:|---:|
  | Eager Keras call `model(x)` | 414.8 ± 186.5 ms | 95.1 MB |
  | Graph compiled once with `tf.function` and a fixed input signature (current) | **32.8 ± 9.7 ms** (≈12× faster) | 95.1 MB |

  - The times include reading the JPEG and preprocessing it, not only the model.
  - The first prediction takes about 7.5 s, because loading the model and tracing the graph happen then. The demo calls `warm_up()` at start-up, so the first user doesn't wait.
  - The model file is close to GitHub's 100 MB limit, so ship it as a `v1.0` release asset.
  - **Note for the Tech Lead:** the Colab runtime on 26 Nov had keras 3.13.2 and numpy 2.4.6, but `requirements.txt` pins keras 3.12.0 and numpy 2.1.3.
- **Bonus candidates:**
  - A public demo on Hugging Face Spaces.
  - A TFLite version with float16 / int8 quantisation, reporting size, speed and the change in macro-F1.
  - The unit tests (`tests/`) run in GitHub Actions CI.

## 6. Timeline

| Checkpoint | My deliverable |
|---|---|
| 1 (Week 9) ✅ | This plan; `evaluate.py` (all metrics, plots, error tables) with unit tests; `predict.py` (save/load, prediction, benchmark, warm-up); the Gradio demo; the artefact contract. Everything tested on a Colab T4: all tests pass, and the demo launched with a dummy model. |
| 2 (Week 10) ✅ (learned baseline pending) | `evaluate.py` connected to Ghada's pipeline. Majority baseline measured on the validation set; logistic-regression baseline measured as soon as Ammar's probabilities exist. Comparison table in `experiments/eval/summary_val.csv`. |
| 3 (Week 12) ✅ | Every evaluation saves its predictions; `compare_models` puts all models side by side; `FAILURE_CATEGORIES`; `--weights` for the team's checkpoints; demo `--model-dir`; `python -m src.run_evaluation val` evaluates the baselines and Models A/B/C on validation in one command. Run done: baselines, A and B on a Colab T4 (17 Dec), Model C on the laptop GPU (18 Dec); results in section 8. |
| 4 (Week 13) ✅ tooling | Melanoma threshold fix (`threshold_sweep`, `choose_threshold`, `--mel-threshold`), `summarize_seeds` (mean ± std), `predict.py --export-weights`, `python -m src.run_evaluation test` (test split once, final model + baselines, error analysis, benchmark), CI for the tests, report drafts `docs/draft_section6_error_analysis.md` and `docs/draft_section7_deployment.md`. Added 19 Dec: `run_evaluation threshold` (the final model's own melanoma threshold, on validation), `run_evaluation test --rehearse` (the whole test command run on validation first; rehearsed with Model C), `src/compress.py` (smaller TFLite versions, measured on validation). To do: the one test run once the final model is frozen, then fill in the error analysis (checklist in section 9). |
| Week 14 | Live demo, including a failure case. |

## 7. Baseline results (validation split)

Measured on 27 Nov 2026 on Colab with `python -m src.evaluate --config configs/base.yaml --baseline majority`. HAM10000 has 10,015 images and 7,470 lesions. The validation split has 1,502 images and 1,121 lesions, and no image or lesion appears in two splits (checked by Ghada's audit). The test split was not used.

| Model | Macro-F1 | Melanoma recall | Malignant recall | Accuracy | Balanced acc. | Macro AUC |
|---|---:|---:|---:|---:|---:|---:|
| Majority class (always `nv`) | 0.115 | 0.000 | 0.000 | 0.670 | 0.143 | 0.500 |
| Logistic regression (learned baseline) | waiting for Ammar's `experiments/logreg_baseline_val.npy` | | | | | |

**What this shows:**
- Predicting `nv` for every image already gives **67 % accuracy**, but it misses **every** melanoma and every malignant lesion, and its macro-F1 is only 0.115. This is the evidence for choosing macro-F1 and melanoma recall over accuracy. Every neural model must beat **0.115 macro-F1** and **0 % melanoma recall**.
- A balanced accuracy of 0.143 is exactly 1/7, and an AUC of 0.5 is chance level. Both are what a model that never looks at the image should get, which is a sanity check that `evaluate.py` is correct.
- The validation and test splits have the same class counts (1,006 `nv`, 167 `mel`, 165 `bkl`, 77 `bcc`, 49 `akiec`, 21 `vasc`, 17 `df`). Rare classes have few validation images (`df` = 17, `vasc` = 21), so their per-class recall will be noisy. Report it with that caveat.

Reproduce with `python -m src.evaluate --config configs/base.yaml --baseline majority`.

## 8. Model comparison (Milestone 3)

**How every model is evaluated.** `python -m src.evaluate --config configs/base.yaml --model models/<name>.keras --name <name>` writes, for one model on the validation split:

- `metrics.json`: all metrics.
- `confusion_matrix.png`: counts and the row-normalised matrix.
- `roc_curves.png`: one-vs-rest ROC curve and AUC per class.
- `top_confusions.csv`.
- `worst_errors.csv` / `.png`: the 20 most confident mistakes.
- `labels.npy` / `probabilities.npy`: the raw predictions.

After each run, `compare_models` refreshes `experiments/eval/comparison_val/` from the saved predictions, with no need to run the models again:

| File | Shows |
|---|---|
| `summary.csv`, `metrics.png` | Macro-F1, melanoma recall, malignant recall and balanced accuracy of every model, best macro-F1 first. |
| `per_class_recall.csv`, `per_class_f1.csv` | Which classes each model gets wrong, e.g. whether a better macro-F1 comes from finding more melanomas or only from the easy `nv` class. |
| `confusion_matrices.png` | One row-normalised confusion matrix per model, side by side. |
| `roc_mel.png` | The melanoma-vs-rest ROC curve of every model in one plot. It shows which model can reach a given melanoma recall with the fewest false alarms. |

**Failure categories.** The hand-filled `failure_category` column uses exactly these values: `look_alike`, `image_quality`, `rare_class`, `label_noise`, `unusual_pattern` and `other` (`src.evaluate.FAILURE_CATEGORIES`; see section 4). `failure_category_counts` counts them and rejects typos. They are filled in for the final model in Milestone 4.

**The proposed fix (my experiment).** The most expensive error is a missed melanoma. Instead of always predicting the most probable class, predict `mel` as soon as its probability reaches a threshold *t*. `threshold_sweep` scores *t* = 0.05 … 0.95 on the **validation** probabilities of the best model. `choose_threshold` applies a rule fixed in advance: the highest melanoma recall among the thresholds whose macro-F1 is at most 0.02 below the argmax rule. The chosen *t* is applied to the test split once (`--mel-threshold`), and is never re-chosen on test.

**Results of the baselines and Models A, B, C.** Notebook 04 ran on 17 Dec 2026 (commit `f9d0726`, Colab T4). Models A and B were re-trained there with their owners' configs and seed 42. All numbers are on the **validation** split; the full output is `docs/results/validation_m3.json`, and the figures are in `docs/figures/val_*.png`. The analysis is in `docs/draft_section6_error_analysis.md`.

| Model (validation) | Macro-F1 | Mel recall | Malignant recall | Accuracy | Macro AUC | Earlier number from the owner |
|---|---:|---:|---:|---:|---:|---|
| Majority class | 0.115 | 0.000 | 0.000 | 0.670 | 0.500 | 0.115 (section 7) |
| Logistic regression (sklearn, 64 px) | 0.319 | 0.246 | 0.406 | 0.637 | 0.804 | 0.319 (Ammar) |
| MLP (sklearn, 64 px) | 0.391 | 0.180 | 0.365 | 0.706 | 0.851 | 0.391 (Ammar) |
| Model A, custom CNN | 0.262 | 0.820 | 0.727 | 0.463 | 0.823 | 0.262 (Amr) |
| **Model B, frozen ResNet-50** | **0.564** | 0.689 | 0.751 | 0.687 | **0.938** | 0.564 (Marwan) |
| Model B + melanoma threshold *t* = 0.2 | 0.548 | **0.862** | **0.840** | 0.617 | 0.938 | |
| **Model C, fine-tuned ResNet-50** | **0.574** | 0.617 | 0.706 | 0.696 | **0.940** | PR #7 (Marwan) |
| Model C + melanoma threshold *t* = 0.2 | 0.560 | 0.850 | **0.853** | 0.632 | 0.940 | |

**Model C** (added 18 Dec 2026). Model C is still only on `feature/resnet50-transfer-learning` (PR #7 merged there, not into `main`). It was evaluated with `python -m src.run_evaluation val` on branch `youssef/eval-models-m3` at `5bf1434` with that branch merged locally, on an RTX 3050 Ti laptop GPU (WSL2). It was trained there with Marwan's config from the same Model B checkpoint (md5 `5dea94e4…`). Full output: `docs/results/validation_m3c.json`.

- **Best model on validation:** macro-F1 0.574 vs 0.564 for B, so `run_evaluation` picked C for the threshold and the export.
- **Threshold:** the same rule gives *t* = 0.2 again. Melanoma recall 0.617 → 0.850 for 4.7 false alarms per extra melanoma (B: 6).
- **Export check:** the exported `.keras` gives macro-F1 0.5743, the same as the checkpoint.
- **Speed (laptop):** 32.9 ± 12.1 ms per image on the RTX 3050 Ti and 77.7 ± 1.3 ms on the Ryzen 7 CPU. 96.1 MB, the same size as B.
- **Early stopping:** C's val loss was lowest at epoch 1, so epoch 1 was restored (macro-F1 0.574), though epoch 6 reached 0.605. This is the same pattern as Model A, and more evidence for early stopping on macro-F1.
- **Hardware check:** the same Model B checkpoint gives 0.565 on the laptop GPU instead of 0.564 (2 of 1,502 predictions differ); Model A is identical.

- **Reproducibility.** On 17 Dec (Colab T4), both re-trained models (A and B) reproduced their owners' numbers exactly. On 19 Dec, Model B re-trained on the laptop with the newer code gave 0.555 instead of 0.564 (cause not isolated: code and GPU both changed), so single-seed differences of about 0.01 are noise. The baselines are scored from Ammar's saved validation probabilities.
- **Export check.** Model B exported to `.keras` gives the same macro-F1 (0.5640) as its weights.
- **Speed.** It takes 18.3 ± 1.7 ms per image on a T4 GPU and 141.5 ± 9.6 ms on CPU. The file is 96.1 MB.
- **Most common confusion:** `nv` → `mel` (180 moles called melanoma).
- **Threshold fix.** It finds 29 more melanomas for 170 more false alarms (section 6.5 of the draft).
- **Model A.** Early stopping on validation loss restored epoch 7 (val macro-F1 0.262), while epoch 12 reached 0.320. That points to early stopping on macro-F1 for the final runs; reported to the Tech Lead.

Note: an earlier draft of this section used an EfficientNet-B0 "temporary model". It was removed because the spec (section 8) allows only VGG16 or ResNet-50 as pretrained models.

## 9. Final run checklist (Milestone 4 and Week 14)

Each step needs the one before it. Steps 1 and 2 belong to other roles; the rest are mine.

1. **Model C on `main`** (Marwan / Ammar): merge `feature/resnet50-transfer-learning`.
2. **Final model frozen** (Ammar, Tech Lead): the final config chosen on validation and trained with 3 seeds (42, 7, 123), saved with `--save-weights experiments/checkpoints/final_seed<seed>.weights.h5`.
3. **Its melanoma threshold, on validation:** `python -m src.run_evaluation threshold --config <cfg> [--set ...] --weights experiments/checkpoints/final_seed42.weights.h5`. The rule is fixed (highest melanoma recall within 0.02 macro-F1 of argmax).
4. **Rehearsal:** the test command with `--rehearse` instead of `--confirm-final`. It runs every step on validation, so the real run cannot fail halfway.
5. **The one test run:** the same command with `--confirm-final` and `--mel-threshold <t from step 3>`. Nothing is changed after this point.
6. **Error analysis:** fill `failure_category` in `experiments/eval/final_s42_test/worst_errors.csv` for the 20 most confident errors, with the categories of section 4; count them with `failure_category_counts`; write section 6 of the report with the test numbers (mean ± std over the seeds) next to the baselines.
7. **Deployment:** `models/final_model.keras` is written by step 5. Take new demo screenshots, including one failure case, and fill the final numbers in section 7. Optionally `python -m src.compress --model-dir models` for the smaller versions.
8. **Release:** the Tech Lead tags `v1.0` with the report PDF and slides in `report/` (their HTML sources are in `docs/`).
