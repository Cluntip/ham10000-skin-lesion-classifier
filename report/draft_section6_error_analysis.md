# 6. Results and error analysis *(evaluation part, draft, Youssef)*

> Draft for report section 6. The results table (6.1) is owned with the Tech Lead. The rest is the evaluation work package. Values marked **⟨TBD⟩** come from `python -m src.run_evaluation val` (validation) and `python -m src.run_evaluation test` (test, run **once**).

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

**Table 6.1. Validation results of all models** (1,502 images). Macro-F1 is the selection metric.
- Baselines, A and B: notebook 04, run on 17 Dec 2026 at commit `f9d0726` on a Colab T4. Models A and B were re-trained there with their owners' configs and seed 42. Raw numbers: `report/results/validation_m3.json`.
- C: `python -m src.run_evaluation val`, run on 18 Dec 2026 on an RTX 3050 Ti laptop GPU (WSL2 Ubuntu, TF 2.21). Branch `youssef/eval-models-m3` at `5bf1434` with PR #7 (`feature/resnet50-transfer-learning`, `c8fbdcf`) merged locally. Model C was trained there with Marwan's config from the same Model B checkpoint as above. Raw numbers: `report/results/validation_m3c.json`.
- Re-evaluating the same Model B checkpoint on the laptop GPU gives macro-F1 0.565 instead of 0.564. Two of 1,502 predictions differ (borderline images that flip between `df` and another class from GPU rounding). All other metrics are equal, and Model A is equal to four decimals.

| Model | Macro-F1 | Mel recall | Malignant recall | Accuracy | Balanced acc. | Macro AUC |
|---|---:|---:|---:|---:|---:|---:|
| Majority (always `nv`) | 0.115 | 0.000 | 0.000 | 0.670 | 0.143 | 0.500 |
| Logistic regression | 0.319 | 0.246 | 0.406 | 0.637 | 0.308 | 0.804 |
| MLP (128 units) | 0.391 | 0.180 | 0.365 | 0.706 | 0.363 | 0.851 |
| A: custom CNN | 0.262 | 0.820 | 0.727 | 0.463 | 0.383 | 0.823 |
| B: ResNet-50, frozen | 0.564 | 0.689 | 0.751 | 0.687 | **0.676** | 0.938 |
| B + melanoma threshold *t* = 0.2 (§6.5) | 0.548 | **0.862** | 0.840 | 0.617 | 0.660 | 0.938 |
| C: ResNet-50, fine-tuned | **0.574** | 0.617 | 0.706 | 0.696 | 0.652 | **0.940** |
| C + melanoma threshold *t* = 0.2 (§6.5) | 0.560 | 0.850 | **0.853** | 0.632 | 0.635 | 0.940 |

**Recall per class, validation** (the share of each true class that is found):

| Model | akiec (49) | bcc (77) | bkl (165) | df (17) | mel (167) | nv (1006) | vasc (21) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.12 | 0.34 | 0.29 | 0.00 | 0.25 | 0.82 | 0.33 |
| MLP | 0.24 | 0.43 | 0.32 | 0.12 | 0.18 | 0.92 | 0.33 |
| A: custom CNN | 0.14 | 0.08 | 0.02 | 0.53 | 0.82 | 0.52 | 0.57 |
| B: ResNet-50, frozen | 0.31 | 0.62 | 0.61 | 0.88 | 0.69 | 0.71 | 0.90 |
| C: ResNet-50, fine-tuned | 0.41 | 0.56 | 0.70 | 0.65 | 0.62 | 0.73 | 0.90 |

Figures (in `report/figures/`):
- *Figure 6.1:* headline metrics of every model (`val_metrics_comparison.png`).
- *Figure 6.2:* confusion matrices normalised by the true class (`val_confusion_matrices.png`).
- *Figure 6.3:* melanoma-vs-rest ROC of every model (`val_roc_mel.png`).
- With Model C added (18 Dec run): `val_m3c_metrics_comparison.png`, `val_m3c_confusion_matrices.png`, `val_m3c_roc_mel.png`. These replace Figures 6.1–6.3 in the final report.

**What the numbers show:**
- **Accuracy misleads.**
  - The MLP has the highest accuracy of all models (0.706), *higher than Model B (0.687)*, because it predicts `nv` for most images. It finds only 18% of melanomas.
  - The majority baseline reaches 0.670 accuracy with zero useful predictions.
  - Logistic regression *loses* accuracy against the majority baseline (0.637) but nearly triples its macro-F1 (0.319 vs 0.115).
- **Model A is below both learned baselines** (0.262 against 0.319 / 0.391).
  - Its high melanoma recall (0.82) is not a strength. It predicts `mel` far too often: 35% of all moles are called melanoma, and it finds almost no `bkl` (2%) or `bcc` (8%). It also sends many `akiec`, `bcc` and `bkl` to `df` (Figure 6.2).
  - This is a model that has not yet learned to separate the classes and leans on the class weights. Two reasons:
    - **Underfitting.** Training macro-F1 is still only 0.29 when training stops.
    - **Early stopping restores the wrong epoch for our metric.** Early stopping watches validation *loss* and restores the epoch with the lowest loss (epoch 7: val macro-F1 0.262). At epoch 12, where training stopped, val macro-F1 was 0.320.
  - The evaluation matches the training log exactly (0.262 and accuracy 0.463 at epoch 7). This is also a check that `evaluate.py` and the training metric agree.
- **Transfer learning is the main jump.**
  - Model B doubles Model A's macro-F1 (0.564 vs 0.262) and is better on every class except `mel` recall (0.69 vs 0.82, which Model A only gets by over-predicting `mel`).
  - The gain is not only in `nv`. `bcc` recall goes from 0.08 to 0.62, `bkl` from 0.02 to 0.61, `df` from 0.53 to 0.88 and `vasc` from 0.57 to 0.90.
  - Re-training Model B with Marwan's config on 17 Dec (Colab T4, that day's code) gave exactly his reported 0.564. On 19 Dec, re-training it on the laptop with the newer code (after PR #9) gave 0.555 (§6.5). Code and GPU changed together, so the cause was not isolated; a single-seed run can move by about 0.01, which is why the final model is reported as mean ± std over 3 seeds.
- **Weak spots of Model B.**
  - `akiec` is the hardest class (recall 0.31). It is mostly confused with `bcc`, `df` and `bkl`, the other lesions of sun-damaged skin.
  - `mel` has the lowest one-vs-rest AUC of Model B (0.853 against 0.905–0.998 for the other classes): melanoma is the hardest class to *rank*, not only to classify.
- **Fine-tuning (Model C) gives a small gain, and it is the best model on validation.**
  - Macro-F1 0.574 against 0.564 for B (+0.010). Macro AUC 0.940 against 0.938, accuracy 0.696 against 0.687.
  - The gain comes from the confusable benign/pre-malignant classes: `akiec` recall 0.31 → 0.41, `bkl` 0.61 → 0.70, and fewer false melanoma alarms on moles (`nv` → `mel` 180 → 154).
  - It pays for this on the minority classes it no longer over-predicts: `mel` recall 0.69 → 0.62, `bcc` 0.62 → 0.56, `df` 0.88 → 0.65 (11 of 17 instead of 15).
  - So with plain argmax, C finds *fewer* melanomas than B. With the melanoma threshold of §6.5, C reaches almost the same melanoma recall as B (0.850 vs 0.862) at a higher macro-F1 (0.560 vs 0.548) and higher malignant recall (0.853 vs 0.840).
  - The difference to B (+0.010 macro-F1) is about the size of one or two rare-class images, so it needs the 3-seed runs of the final model before it is called significant.
  - **Early stopping again restores the wrong epoch for our metric.** C's validation loss is lowest at epoch 1 (0.733), so training stops at epoch 6 and restores epoch 1 (val macro-F1 0.574). At epoch 6 val macro-F1 was 0.605. The same happened to Model A. Early stopping on validation macro-F1 is a cheap change worth testing for the final model (§6.5).
- **Rare classes:** `df` (17 validation images) and `vasc` (21). One image changes their recall by about 5–6 points, so their high recall (0.88 / 0.90) is reported with that caveat.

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

**Preview on validation** (not the graded analysis, which uses the test split). Model B's 20 most confident validation mistakes (confidence 0.91–0.99) are dominated by look-alike lesions:
- 9 of 20 are mix-ups among `akiec`, `bcc` and `bkl`, 7 of them on the face, all in patients aged 65–85, where all three appear on sun-damaged skin.
- 5 are missed melanomas: predicted as `bkl` twice, and once each as `nv`, `akiec` and `vasc`.
- The other 6 involve moles (`nv` → `bkl` / `mel` / `vasc`, `bkl` → `nv`) and one `akiec` → `df`.
- 19 of the 20 are confirmed by histology, so label noise is unlikely to explain these particular errors.

Model C's 20 most confident validation mistakes (confidence 0.92–0.99) shift the picture slightly:
- 6 are moles called `bkl`, the most frequent single pair, on the back, scalp, foot and abdomen.
- 6 are mix-ups among `akiec`, `bcc` and `bkl` (4 on the face, ages 65–85), as for Model B.
- 3 are missed melanomas (2 → `nv`, 1 → `bkl`), and 2 are moles called melanoma.
- 3 of the 20 are `consensus` diagnoses (not histology), and all three involve a mole, where label noise is possible.

## 6.5 Most common confusion and the proposed fix

- **Most common confusion** (Model B, validation, `top_confusions.csv`): **`nv` → `mel`, 180 images**. That is 18% of all moles, called melanoma.
  - Next come `nv` → `bkl` (62), `bkl` → `mel` (31), `nv` → `df` (27), `mel` → `bkl` (20) and `mel` → `nv` (16).
  - So the model's main error is a **false melanoma alarm on a benign mole**, not a missed melanoma.
  - The likely cause is the class weights used in training: `nv` 0.21 against `mel` 1.29. A `mel` mistake costs the model about 6× more than an `nv` mistake, so it leans towards `mel`. Model A shows the same effect even more strongly (348 moles called melanoma).
- **Fix for this confusion, tested: train without class weights** (19 Dec, `configs/resnet50_frozen_no_class_weights.yaml`).
  - Model B trained twice with the same code, seed (42) and GPU (laptop RTX 3050 Ti), only `data.class_weights` changed. Both runs are in `experiments/experiment_log.csv` (author Youssef); metrics in `report/results/class_weights/`.

    | Model B, validation | With class weights | Without class weights |
    |---|---:|---:|
    | `nv` → `mel` (moles called melanoma) | 172 | **20** |
    | `mel` → `nv` (melanomas called moles) | 22 | 78 |
    | Melanoma recall | **0.623** | 0.347 |
    | Malignant recall | **0.720** | 0.532 |
    | Macro-F1 | **0.555** | 0.517 |
    | Balanced accuracy | **0.671** | 0.494 |
    | Accuracy | 0.692 | **0.777** |
    | Macro AUC | 0.934 | 0.939 |
    | Recall `df` / `vasc` | 0.76 / 0.95 | 0.00 / 0.67 |

  - **The cause is confirmed:** without class weights the most common confusion almost disappears (172 → 20).
  - **But the fix is worse overall.** The model now leans towards `nv` instead: 78 melanomas are called moles, melanoma recall halves, the rare `df` class is never found, and macro-F1 drops by 0.038. Only accuracy rises, because `nv` is 67 % of the data (the same trap as the MLP baseline).
  - **Decision: keep the class weights.** The false alarms on moles are the price of finding melanomas, and the melanoma threshold below is the controlled way to move along that trade-off. A middle ground (for example the square root of the balanced weights) was not tested.
  - The two runs are single-seed. The run with weights scores 0.555 here, against 0.564 for the earlier Model B runs. The code (PR #9 changed the input pipeline) and the GPU both changed, so the cause was not isolated; that is why both arms were re-run with the same code and GPU instead of comparing with the old checkpoint. Without weights, early stopping restored epoch 4 of 9.

*Figure 6.8: confusion matrices of Model B with and without class weights, validation (`report/figures/val_class_weights_on_confusion_matrix.png`, `val_class_weights_off_confusion_matrix.png`).*

- **Tested fix, for the opposite and more costly error (missed melanomas): a lower decision threshold for melanoma.**
  - **Rule.** Missing a melanoma costs far more than an extra biopsy. So instead of predicting the most probable class, the model predicts `mel` as soon as P(mel) ≥ *t*. Otherwise it keeps its most probable class.
  - **How *t* is chosen.** On the **validation** split, by a rule fixed in advance: the highest melanoma recall among the thresholds whose macro-F1 drops by at most 0.02 (`threshold_sweep`, `choose_threshold`).
    - Here: 0.564 − 0.02 = 0.544.
    - *t* = 0.20 passes (macro-F1 0.548). *t* = 0.15 fails (0.527).
    - So **t = 0.20**.
  - **Why the curve is flat above 0.5** (Figure 6.7). The rule can only *add* `mel` predictions on top of the most probable class. If P(mel) ≥ 0.5, `mel` is already the most probable class, so a threshold above 0.5 changes nothing.
  - **Result on validation:**

    | | Argmax | Threshold *t* = 0.2 |
    |---|---:|---:|
    | Melanoma recall | 0.689 (115 of 167) | **0.862 (144 of 167)** |
    | Malignant recall | 0.751 | **0.840** |
    | `mel` precision | 0.339 | 0.268 |
    | Macro-F1 | 0.564 | 0.548 |
    | Accuracy | 0.687 | 0.617 |

  - **What it costs.**
    - 29 more melanomas found for 170 more false melanoma alarms: 224 → 394, about **6 false alarms per extra melanoma**. The 170 are 134 moles, 32 `bkl` and 4 `akiec`/`bcc`; those 4 are malignant anyway, so they are still referred.
    - `bkl` recall falls from 0.61 to 0.43, and `nv` recall from 0.71 to 0.61.
    - It therefore makes the most common confusion (`nv` → `mel`) *worse*. This is a deliberate trade, not an accident.
  - **Verdict.** For a screening tool that refers lesions to a dermatologist, 6 extra referrals per melanoma caught is defensible. A tool that must also limit dermatologist workload would choose a higher *t*. The test split applies the same *t* once (Table 6.2).
  - **Same rule on Model C, the best validation model** (`report/results/validation_m3c.json`).
    - Limit: 0.574 − 0.02 = 0.554. *t* = 0.20 passes (macro-F1 0.560), *t* = 0.15 fails (0.542). So again **t = 0.20**.

    | Model C | Argmax | Threshold *t* = 0.2 |
    |---|---:|---:|
    | Melanoma recall | 0.617 (103 of 167) | **0.850 (142 of 167)** |
    | Malignant recall | 0.706 | **0.853** |
    | `mel` precision | 0.350 | 0.275 |
    | Macro-F1 | 0.574 | 0.560 |
    | Accuracy | 0.696 | 0.632 |

    - Cost: 39 more melanomas found for 183 more false melanoma alarms (191 → 374), about **4.7 false alarms per extra melanoma**, fewer than the 6 of Model B. The 183 are 144 moles, 29 `bkl`, 9 `akiec`/`bcc` (malignant, still referred) and 1 `df`.
    - The threshold matters more for C than for B: C's argmax misses more melanomas (64 vs 52), and the threshold brings it back to 25 missed.
    - This *t* = 0.2 was chosen on the seed-42 Model C. The final model (3 seeds) gets its own sweep on validation before the single test run.
- **Other fixes not tested:**
  - targeted augmentation of `akiec` / `bkl` / `bcc`;
  - a cost-sensitive loss that encodes the clinical costs directly;
  - early stopping on validation macro-F1 instead of loss (see Model A, §6.2).

*Figure 6.7: melanoma recall, precision and macro-F1 against the threshold, validation split (`report/figures/val_mel_threshold_sweep.png` for Model B, `report/figures/val_resnet50_finetune_mel_threshold_sweep.png` for Model C).*
