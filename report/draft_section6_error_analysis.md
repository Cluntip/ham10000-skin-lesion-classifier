# 6. Results and error analysis *(evaluation part, draft, Youssef)*

> Draft for report section 6. The results table (6.1) is owned with the Tech Lead. The rest is the evaluation work package. Values marked **⟨TBD⟩** come from `notebooks/04_model_evaluation.ipynb` (validation) and `notebooks/06_test_evaluation.ipynb` (test, run **once**).

## 6.1 Evaluation protocol

- **Splits.** All model comparisons, tuning and the choice of the melanoma threshold use the **validation** split: 1,502 images, 1,121 lesions. The **test** split (1,502 images) is used once, at the end, for the final model (3 seeds) and the two baselines. Every image of a lesion stays in one split.
- **Metrics.** All come from `src/evaluate.py:compute_metrics`:
  - accuracy and balanced accuracy;
  - per-class precision, recall and F1;
  - **macro-F1** (primary);
  - **melanoma recall** (key secondary);
  - malignant recall: share of `akiec`/`bcc`/`mel` predicted as *any* malignant class, i.e. "would it be referred?";
  - one-vs-rest ROC curves with AUC.
- **Per model**, `evaluate.py` writes:
  - the metrics;
  - the confusion matrix, raw and normalised by the true class;
  - the ROC curves;
  - the most common confusions;
  - the 20 most confident mistakes with their probabilities and metadata;
  - the raw predictions, so all models can be compared side by side without running them again.

## 6.2 All models on the validation split

**Table 6.1. Validation results of the baselines and Models A, B and C.** Notebook 04; macro-F1 is the selection metric.

| Model | Macro-F1 | Mel recall | Malignant recall | Accuracy | Balanced acc. | Macro AUC |
|---|---:|---:|---:|---:|---:|---:|
| Majority (always `nv`) | 0.115 | 0.000 | 0.000 | 0.670 | 0.143 | 0.500 |
| Logistic regression | 0.319 | 0.246 | ⟨TBD⟩ | 0.637 | ⟨TBD⟩ | ⟨TBD⟩ |
| MLP (128 units) | 0.391 | 0.180 | ⟨TBD⟩ | 0.706 | ⟨TBD⟩ | ⟨TBD⟩ |
| A: custom CNN | ⟨TBD⟩ (≈ 0.26 in the tuning runs) | ⟨TBD⟩ | ⟨TBD⟩ | ⟨TBD⟩ | ⟨TBD⟩ | ⟨TBD⟩ |
| B: ResNet-50, frozen | ⟨TBD⟩ (0.564 in Marwan's run) | ⟨TBD⟩ | ⟨TBD⟩ | ⟨TBD⟩ | ⟨TBD⟩ | ⟨TBD⟩ |
| C: ResNet-50, fine-tuned | ⟨TBD⟩ | ⟨TBD⟩ | ⟨TBD⟩ | ⟨TBD⟩ | ⟨TBD⟩ | ⟨TBD⟩ |

*Figure 6.1: headline metrics of every model (`comparison_val/metrics.png`). Figure 6.2: confusion matrices normalised by the true class (`comparison_val/confusion_matrices.png`). Figure 6.3: melanoma-vs-rest ROC of every model (`comparison_val/roc_mel.png`).*

**Points to discuss** (fill in with the numbers):
- **Accuracy misleads.** The majority baseline has the highest or near-highest accuracy and the worst macro-F1. Logistic regression *loses* accuracy against it but triples macro-F1.
- **Model A is below both learned baselines** (≈ 0.26 against 0.32 / 0.39). The spec treats this as a finding to explain, not a failure to hide. The learning curves show underfitting: early stopping ends at epoch ≈ 12 while validation macro-F1 is still rising (`report/tuning_results.md`, 5.5). The confusion matrix shows which classes it gives up on ⟨TBD⟩.
- **Transfer learning:** Model B vs A, and C vs B, by class (Figure 6.2). Check whether the gain is in `mel` / `bcc` / `akiec` or only in `nv` ⟨TBD⟩.
- **Rare classes:** `df` (17 validation images) and `vasc` (21). Their per-class recall changes by about 6 points with a single image, so it is reported with that caveat.

## 6.3 Final model on the test split (run once)

**Table 6.2. Test results, final model (mean ± std over 3 seeds) against the baselines.** Notebook 06.

| Model | Macro-F1 | Mel recall | Malignant recall | Accuracy | Macro AUC |
|---|---:|---:|---:|---:|---:|
| Majority | ⟨TBD⟩ | ⟨TBD⟩ | ⟨TBD⟩ | ⟨TBD⟩ | ⟨TBD⟩ |
| Logistic regression | ⟨TBD⟩ | ⟨TBD⟩ | ⟨TBD⟩ | ⟨TBD⟩ | ⟨TBD⟩ |
| Final model (argmax) | ⟨TBD⟩ ± ⟨TBD⟩ | ⟨TBD⟩ ± ⟨TBD⟩ | ⟨TBD⟩ ± ⟨TBD⟩ | ⟨TBD⟩ ± ⟨TBD⟩ | ⟨TBD⟩ ± ⟨TBD⟩ |
| Final model + melanoma threshold *t* = ⟨TBD⟩ | ⟨TBD⟩ ± ⟨TBD⟩ | ⟨TBD⟩ ± ⟨TBD⟩ | ⟨TBD⟩ ± ⟨TBD⟩ | ⟨TBD⟩ ± ⟨TBD⟩ | (same) |

*Figure 6.4: test confusion matrix of the final model. Figure 6.5: test ROC curves per class.*

## 6.4 Error analysis

**Method.**
1. Take the 20 test images the final model got wrong with the **highest confidence** (`worst_errors.csv` / `worst_errors.png`). These are the most dangerous errors, because the model shows no doubt on them.
2. Look at every image next to its metadata (`dx_type`, age, site) and its top-3 probabilities.
3. Assign each one exactly one failure category (`src.evaluate.FAILURE_CATEGORIES`), with a one-line explanation. `failure_category_counts` checks the labels and counts them.

**Table 6.3. Failure categories of the 20 most confident test errors.**

| Category | What it means | Count | Typical example |
|---|---|---:|---|
| `look_alike` | Visually similar classes, e.g. `mel` ↔ `nv`, `bkl` ↔ `mel` | ⟨TBD⟩ | ⟨TBD⟩ |
| `image_quality` | Hair, ruler, ink marks, vignetting, blur, bad lighting | ⟨TBD⟩ | ⟨TBD⟩ |
| `rare_class` | `df` / `vasc`: too few training images | ⟨TBD⟩ | ⟨TBD⟩ |
| `label_noise` | Diagnosis not confirmed by histology (`follow_up`, `consensus`) and the label looks doubtful | ⟨TBD⟩ | ⟨TBD⟩ |
| `unusual_pattern` | Atypical body site, age or appearance | ⟨TBD⟩ | ⟨TBD⟩ |
| `other` | None of the above | ⟨TBD⟩ | ⟨TBD⟩ |

*Figure 6.6: four to six of these images with their true class, predicted class and top-3 probabilities.*

**Supporting evidence.** `error_rate_by(..., "dx_type")` checks whether errors are more frequent for lesions *not* confirmed by histology, which points to label noise. `error_rate_by(..., "localization")` checks unusual body sites ⟨TBD⟩.

## 6.5 Most common confusion and the proposed fix

- **Most common confusion** (`top_confusions.csv`): ⟨TBD⟩ → ⟨TBD⟩ (⟨TBD⟩ images). In the validation results, ⟨TBD, expected `mel` → `nv`⟩.
- **Proposed fix: a lower decision threshold for melanoma.** Missing a melanoma costs far more than an extra biopsy. So instead of predicting the most probable class, the model predicts `mel` as soon as P(mel) ≥ *t*.
  - *t* is chosen on the **validation** split by a rule fixed in advance: the highest melanoma recall among the thresholds whose macro-F1 drops by at most 0.02 (`threshold_sweep`, `choose_threshold`).
  - It needs no retraining, so it was tested: on validation, melanoma recall went from ⟨TBD⟩ to ⟨TBD⟩, macro-F1 from ⟨TBD⟩ to ⟨TBD⟩ and `mel` precision from ⟨TBD⟩ to ⟨TBD⟩ (Figure 6.7).
  - On the test split it was applied once with the same *t* (Table 6.2).
- **Trade-off:** each extra melanoma found costs about ⟨TBD⟩ extra false alarms. For a screening tool that refers lesions to a dermatologist, that trade is acceptable.
- **Other fixes not tested:** a higher class weight for `mel`; targeted augmentation of the confused classes; a cost-sensitive loss.

*Figure 6.7: melanoma recall, precision and macro-F1 against the threshold, validation split (`mel_threshold_sweep.png`).*
