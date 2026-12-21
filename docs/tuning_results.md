# Tuning results: learning rate, batch size, optimizer, architecture factor

Work package 5, Experimentation Engineer (Amr). Draft of the hyperparameter-tuning part of report section 5. The protocol (reference configuration, one-factor-at-a-time rule, selection rule, fit labels) is in [`experimentation_plan.md`](experimentation_plan.md).

> **Updated 22 Dec.** The final model is Model C (fine-tuned ResNet-50). Its tuning, run by the Model Architect, is summarised in 5.9. The run-time problem of 5.6 is solved by the cached input pipeline. The architecture factor is done (5.10), and the three baselines are now in the experiment table (5.11). Sections 5.1–5.5 are unchanged: they describe the Model A studies of 16 Dec.

## Setup

- **Reference configuration** `configs/base.yaml`: Model A (custom CNN, 258,247 parameters), Adam, learning rate 0.001, batch size 32, at most 30 epochs, early stopping on validation loss with patience 5 (best weights restored), class weights and augmentation on, seed 42.
- **Studies:** each one changes a single key of the reference: learning rate, batch size or optimizer, with three values each. The reference run is shared by the three studies, so **7 runs** were trained.
- **Where:** `notebooks/05_tuning_studies.ipynb` on a free Google Colab Tesla T4, on 16 Dec 2026, code at commit `2748949`. Python 3.13.18, TensorFlow 2.21.0, Keras 3.15.1, NumPy 2.4.6; every run records its versions in `experiments/runs/<run_id>.json`. Total GPU time was 3.47 hours.
- **Metric:** validation macro-F1 (the project's primary metric), measured at the **best epoch**, i.e. the lowest validation loss, whose weights early stopping restores. The test set was not used.
- **Comparison:** the validation baselines are majority class 0.115, logistic regression 0.319, MLP 0.391 and Model B (frozen ResNet-50) 0.564 (0.584 when retrained with the cached pipeline on 18 Dec).

## 5.1 All runs

| Study | Value | Epochs (best) | Val macro-F1 | Val accuracy | Val loss | Time (min) | Fit label |
|---|---|---|---|---|---|---|---|
| reference | lr 0.001, batch 32, Adam | 12 (7) | **0.262** | 0.463 | 1.235 | 22.6 | underfitting / not converged |
| learning rate | 0.01 | 14 (9) | 0.028 | 0.110 | 1.878 | 25.9 | underfitting / did not learn |
| learning rate | 0.0001 | 12 (7) | **0.263** | 0.485 | 1.315 | 22.5 | underfitting / not converged |
| batch size | 16 | 14 (9) | 0.139 | 0.494 | 1.451 | 27.5 | underfitting / did not learn |
| batch size | 64 | 12 (7) | **0.269** | 0.568 | 1.284 | 23.1 | good fit |
| optimizer | SGD | 30 (28) | 0.138 | 0.429 | 1.934 | **56.4** | underfitting / did not learn |
| optimizer | SGD + momentum 0.9 | 16 (11) | 0.143 | 0.431 | 1.617 | **30.1** | underfitting / did not learn |

The fit label is the automatic first label from `src/curves.py`; 5.5 discusses the curves and where a label is misleading. Per-study tables: `experiments/summary_<study>.csv`. Figures: `experiments/curves/study_<study>_val_loss.png`, `study_<study>_val_macro_f1.png`, and one `<run_id>.png` per run.

## 5.2 Learning rate (0.01, 0.001, 0.0001)

![learning rate, validation macro-F1](../experiments/curves/study_learning_rate_val_macro_f1.png)

- **0.01 is too large: the network never learned.** The training loss stayed at 1.95 for all 14 epochs. That is ln 7 = 1.946, the loss of a model that gives every one of the 7 classes the same probability. Its validation macro-F1, 0.028, is below even the majority-class baseline (0.115).
- **0.001 and 0.0001 end level** (0.262 and 0.263). With 0.0001 the training loss falls more slowly: it dropped 17 % in 12 epochs, against 24 % at 0.001. Both runs were stopped at epoch 12 (see 5.5), so the slower rate never got the extra epochs it needed.
- **Choice: 0.0001** by the selection rule (highest validation macro-F1). The margin is 0.001, much smaller than the usual difference between seeds, so this is effectively a tie.

## 5.3 Batch size (16, 32, 64)

![batch size, validation macro-F1](../experiments/curves/study_batch_size_val_macro_f1.png)

- **Batch 16 did not learn.** The training loss stayed near ln 7 (1.957 → 1.916, a 2 % drop). Its validation accuracy of 0.49 next to a macro-F1 of 0.14 means it predicts only a few classes. A likely cause: with 16 images per batch and class weights of up to 12.4, a single rare-class image dominates a batch's gradient, so the updates at learning rate 0.001 are very noisy. The small-batch training never settled.
- **Batch 64 is the best of the three** (0.269), with the highest validation accuracy (0.568). It was not faster per epoch (116 s against 113 s at batch 32), because epoch time is set by the input pipeline (5.6).
- **Choice: 64.** The margin over 32 is 0.007, again within seed noise.

## 5.4 Optimizer (SGD, SGD + momentum, Adam)

![optimizer, validation loss](../experiments/curves/study_optimizer_val_loss.png)

- **Adam is clearly best** (0.262, against 0.14 for both SGD variants).
- **Plain SGD at learning rate 0.001 barely moves.** The training loss fell 0.2 % in 30 epochs. Because the validation loss crept down very slowly, early stopping never triggered: the run used all 30 epochs and took **56 minutes, breaking the 30-minute limit**.
- **SGD with momentum 0.9** moves about ten times faster (momentum scales the effective step by about 1/(1−0.9)). Still, it lowered the training loss by only 4.9 % in 16 epochs. Its validation macro-F1 peaked at 0.208 (epoch 14), but the best validation-loss epoch, 11, gives 0.143. It took 30.1 minutes.
- **This is the interaction the plan expected.** The one-factor rule keeps the learning rate at Adam's 0.001, and SGD needs a much larger one. The result says "SGD at lr 0.001 is too slow for this model", not that SGD cannot work.
- **Choice: Adam.**

## 5.5 Learning curves: Model A underfits, and early stopping ends training too soon

![reference run](../experiments/curves/20261216-201601_base_s42.png)

- **The same pattern in all three runs that learned.** The reference, learning rate 0.0001 and batch 64 all stopped at epoch 12 with best epoch 7. That is exactly the 5 epochs of patience after the lowest validation loss.
- **Validation loss is very noisy.** In the reference run it jumps between 1.24 and 2.11 from one epoch to the next, while the training loss falls steadily.
- **Training stopped while the model was still improving.** In the reference run, validation macro-F1 kept rising: 0.262 at the restored epoch 7, **0.320 at epoch 12**, which is 22 % higher. Early stopping therefore ended runs that were still learning. The fit labels mark them "underfitting / not converged".
- **No clear overfitting.** Training macro-F1 never exceeds 0.30. In the three runs that learned, training macro-F1 at the best epoch is below validation macro-F1 (0.18–0.24 against 0.26–0.27). That is expected: augmentation and class weights apply to training only, so the training task is harder, and the training and validation *losses* are not comparable. Model A, at its current size and stopping rule, underfits.
- **Three runs did not learn at all:** learning rate 0.01, batch 16 and plain SGD. Their training loss stayed within 2.1 % of ln 7.
- **SGD with momentum learned, very slowly.** It is also labelled "did not learn" (training loss down 4.9 %, just under the label's 5 % threshold), but its curve shows training macro-F1 rising from 0.04 to 0.19. The label is too harsh here; the right reading is "underfitting: the learning rate is too small for SGD". Model A is fragile: of six changes to the reference, three stopped it from training and a fourth slowed it to a crawl.
- **One run reads "good fit":** batch 64, but it is a borderline case. After the restored epoch its validation loss rose by 10.0 %, right at the overfitting threshold, and its validation macro-F1 fell from 0.269 to 0.224 while the training loss kept falling. This may be noise or the first sign of overfitting; one seed cannot tell.

## 5.6 Run time and the 30-minute limit

| Run | Seconds per epoch |
|---|---|
| batch 16 | 118 |
| batch 32 (reference, learning-rate and optimizer runs) | 111–113 |
| batch 64 | 116 |

- **Epoch time does not depend on batch size, so the GPU is not the bottleneck.** The CPU input pipeline is: decoding the JPEGs and the random rotation are done on the CPU every epoch.
- **This matches the local profile.** Measured on 2 CPU cores, one batch takes 138 ms with the current pipeline, 72 ms without augmentation, and 70 ms when the decoded images are cached and augmented in parallel.
- **A full 30-epoch run takes about 56 minutes, about twice the limit.** Runs that early-stop by epoch 12 fit (about 23 minutes). The SGD runs and any run trained longer (for example with more patience, 5.7) do not.
- **Fix (Data Engineer):** cache the decoded images and move flip and rotation onto the GPU as model layers. The local numbers suggest this roughly halves the epoch time.
- **Outcome (cached pipeline, merged 18 Dec).** Model B's reference run took **13.1 minutes instead of 40.8**, with the same 19 epochs and best epoch 14 (validation macro-F1 0.584). Every Model C run took 4.9–10.6 minutes. Every model in the final comparison now meets the 30-minute limit. The Model A studies above ran before the fix.

## 5.7 Selected values and recommendations

| Factor | Chosen (validation macro-F1) | Runner-up | Margin |
|---|---|---|---|
| Learning rate | **0.0001** (0.263) | 0.001 (0.262) | 0.001 |
| Batch size | **64** (0.269) | 32 (0.262) | 0.007 |
| Optimizer | **Adam** (0.262) | SGD + momentum (0.143) | 0.119 |

1. **Stop on the metric we select by.** Early stopping should monitor validation macro-F1 (mode `max`), or validation loss with more patience (8–10). It reacts to a noisy validation loss and stops runs that are still improving; the reference run lost 0.058 macro-F1 this way. *Status 21 Dec:* `src/train.py` still monitors validation loss. The final model shows the same pattern: the seed-44 runs of both Model C finalists restored epoch 1 and stopped at epoch 6. Whichever rule the team keeps, the report must state it, and that every run is compared at its lowest-validation-loss epoch. *Decision 22 Dec:* validation loss stays, because spec 3.4 asks for "early stopping based on validation loss"; the report states the rule and its cost (sections IV-F and VII).
2. **The learning-rate and batch-size margins are within noise.** Only the optimizer result is clear-cut. Because the final model is Model C, Model A's close values are reported as ties and not tested further.
3. **The combination (Adam, 0.0001, batch 64) has not been trained together.** That is the limit of one-factor-at-a-time tuning. It is not needed for the final model.
4. **Model A (0.26) is below the MLP baseline (0.391) and far below Model B (0.584) and Model C (0.610).** As planned, the learning-rate study was repeated on the final model, together with batch size, class weighting and dropout (5.9).
5. **The architecture factor** required by spec 3.5: done on 21 Dec as the head width of Model B (64 / 128 / 256 units). See 5.10.

## 5.8 Limitations

- **One seed per value.** Differences under about 0.01 macro-F1 should not be read as real.
- **Versions.** The seven Model A tuning runs used Colab's preinstalled Keras 3.15.1 and NumPy 2.4.6. All later runs, including every Model B and C run, used the pinned versions (Keras 3.12.0, NumPy 2.1.3, TensorFlow 2.21.0). So `requirements.txt` matches the final model and stays as it is. Every run record lists its versions.
- **Corrected commit tags.** Six of the seven records first said `2748949+dirty`. The only uncommitted change on the Colab runtime was the runner's own `experiment_log.csv`, so the tag was corrected to `2748949`, with a note in each record. Since then the dirty check ignores `experiments/`.

## 5.9 Tuning on the final model (Model C)

The Model Architect tuned Model C on validation macro-F1, seed 42, on a Colab T4. Details, curves and checkpoints are in [`model_architect_handoff.md`](model_architect_handoff.md); every run is in the experiment table. The sweep has four phases. Within a phase only one factor changes; the next phase starts from the previous phase's winner.

| Phase | Values → validation macro-F1 | Kept |
|---|---|---|
| Learning rate (Adam) | 0.000003 → 0.576 · **0.00001 → 0.590** · 0.00003 → 0.566 | 0.00001 |
| Class-weight power | 0 (uniform) → 0.605 · 0.5 → 0.611 · **1 (full) → 0.590** | 0.5 |
| Dropout | 0.15 → 0.610 · **0.30 → 0.611** · 0.45 → 0.598 | 0.30 |
| Batch size | 16 → 0.617 · **32 → 0.611** · 64 → 0.614 | 16 and 64 to the seed check |

Bold = the phase's starting configuration.

| Finalist | Seeds | Validation macro-F1 (mean ± SD) | Melanoma recall (mean) |
|---|---|---|---|
| **Batch 64 (selected)** | 42, 43, 44 | **0.610 ± 0.004** | 0.617 |
| Batch 16 | 42, 43, 44 | 0.606 ± 0.016 | 0.579 |

What this adds to the Model A studies:

- **Learning rate.** Both models lose on either side of the middle value, but the best rate differs by a factor of 100: 0.001 to train Model A from scratch, 0.00001 to fine-tune Model C. That is why the study had to be repeated on the final model.
- **Batch size and seeds.** On seed 42, batch 16 beat batch 64. Over three seeds the order flips, and batch 16's seed spread (0.588–0.617) is larger than any batch-size effect. This is the single-seed caveat of 5.8, measured.
- **Class weights.** Tempering the weights (power 0.5) beat both no weights and full inverse-frequency weights. On Model A, the full class weights were the likely cause of the unstable batch-16 run (5.3).
- **Optimizer.** Model C uses Adam. This was not re-tested; it follows from the Model A study (5.4).

## 5.10 Architecture factor: Model B head width

The width of Model B's hidden Dense layer, everything else at Model B's cached reference (seed 42, Colab T4, validation macro-F1). Width 128 is the Model Architect's cached reference run; 64 and 256 were run by the Experimentation Engineer with `configs/resnet50_frozen_head_64.yaml` and `configs/resnet50_frozen_head_256.yaml`.

| Head width | Trainable parameters | Validation macro-F1 | Accuracy | Best / last epoch | Time | Run |
|---|---:|---:|---:|---|---:|---|
| 64 | 131,591 | 0.524 | 0.670 | 8 / 13 | 9.7 min | `20261221-205728_resnet50_frozen_head_64_s42` |
| **128** | 263,175 | **0.584** | 0.707 | 14 / 19 | 13.1 min | `20261218-124315_resnet50_frozen_cached_reference_s42` |
| 256 | 526,343 | 0.546 | 0.660 | 8 / 13 | 9.6 min | `20261221-210737_resnet50_frozen_head_256_s42` |

- **128 stays** for Models B and C: it has the best validation macro-F1.
- **The gap between 128 and 256 is within run-to-run variation.** The same 128-unit setup scored 0.557 on a laptop RTX 3050 Ti (Youssef, 19 Dec). Width 64 is the lowest in both comparisons.
- **Width 64 was still improving** when early stopping restored epoch 8: its macro-F1 was 0.567 at the last epoch. With validation loss as the stopping rule (5.7, item 1) the comparison is made at each run's lowest-validation-loss epoch.
- **Versions.** The 64 and 256 runs used Colab's TensorFlow 2.22.0, Keras 3.15.1 and NumPy 2.4.6; the 128 run used the pinned versions. Each record lists its versions.
- `python -m src.experiments summary --study head_units` prints this table; the curves are in `experiments/curves/study_head_units_val_macro_f1.png`.

## 5.11 Baselines in the experiment table

The three baselines of spec 3.3 are now logged like the neural runs (study `baselines`, `python -m src.baselines --config configs/base.yaml --model majority|logreg|mlp`). Their records carry their own settings (sklearn solver, 64 × 64 inputs, no class weights or augmentation), exact parameter counts and per-class metrics.

| Baseline | Parameters | Validation macro-F1 | Accuracy | Melanoma recall |
|---|---:|---:|---:|---:|
| Majority class | 0 | 0.115 | 0.670 | 0.000 |
| Logistic regression (64 px) | 86,023 | 0.319 | 0.637 | 0.246 |
| MLP, 128 units (64 px) | 1,573,895 | 0.391 | 0.706 | 0.180 |

**The thread count changed the MLP result.** On a many-core machine the same code first gave the MLP 0.365 macro-F1 instead of 0.391: the floating-point sums are split across a different number of CPU threads, and the small differences grow during training. `src/baselines.py` now always trains and predicts with 2 threads (the free Colab CPU of the original run), which reproduces the saved probabilities exactly. The neural runs are compared over 3 seeds for the same reason (5.9).

## Reproduce

```bash
python -m src.experiments run --study learning_rate    # also batch_size, optimizer
python -m src.experiments plot --study learning_rate --metric val_macro_f1
python -m src.experiments summary --study learning_rate
python -m src.experiments summary --study head_units      # architecture factor (Model B, already logged)
```

On Colab, open `notebooks/05_tuning_studies.ipynb` and choose *Run all*. Runs that are already logged are reused, not trained again.
