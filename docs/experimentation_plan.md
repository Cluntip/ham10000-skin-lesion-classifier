# Experimentation plan: tuning, tracking and learning curves

Work package 5, Experimentation Engineer (Amr). Spec sections 3.4 (optimizer from evidence) and 3.5 (experiment tracking, hyperparameter tuning, ablations, reporting).

**Results of the three studies:** [`tuning_results.md`](tuning_results.md).

## 1. Scope

| Deliverable | Where |
|---|---|
| Experiment log: every run of every member in one table | `src/tracking.py`, `experiments/experiment_log.csv` |
| Experiment runner: one-factor-at-a-time studies, multiple seeds | `src/experiments.py`, `configs/studies.yaml` |
| Learning-curve plots and over/underfitting diagnosis | `src/curves.py`, `experiments/curves/` |
| Learning-rate, batch-size and optimizer studies | `configs/lr_*.yaml`, `configs/bs_*.yaml`, `configs/opt_*.yaml` |
| Report section 5 (experimental setup, hyperparameter studies) | this document, then the report |

## 2. Experiment log

Each run is saved as its own JSON record in `experiments/runs/<run_id>.json`. The record holds the full config, the per-epoch history, the metrics at the best epoch, parameter counts, training time, author, seed and git commit. `experiments/experiment_log.csv` is generated from the records.

Why one file per run: team members train in separate Colab sessions. If everyone appended rows to one CSV, every push would conflict. Separate files never conflict, and the CSV can always be regenerated (`python -m src.experiments log`).

The columns cover everything spec 3.5 asks for: run ID, date, author, model, hyperparameters, random seed, training time, parameters, and training / validation metrics. They are documented in [`experiments/README.md`](../experiments/README.md).

**Which numbers are logged.** Early stopping monitors the validation loss and restores the best weights, so the logged metrics are those of the **best epoch** (lowest validation loss), i.e. of the weights the model actually keeps. Only training and validation metrics are logged; the test set is used once, at the end, by `src/evaluate.py`.

## 3. Reference configuration and one-factor-at-a-time rule

All studies start from `configs/base.yaml`:

| Setting | Reference value |
|---|---|
| Model | `custom_cnn` (Model A) |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 32 |
| Max epochs / early-stopping patience | 30 / 5 (on validation loss) |
| Class weights, augmentation | on, on |
| Seed | 42 |

Each study varies **one** config key (its *factor*) and keeps everything else equal to the reference, so any change in the results can be attributed to that factor. The runner enforces this rule: before training, `check_one_factor` compares every config of the study with the first one and stops if any key other than the factor differs.

Every study includes `base.yaml` itself as its middle value. The reference run is trained **once** and shared by the three studies: before training, the runner looks for a logged run with the same setup and seed and reuses it (`--retrain` forces a new run).

## 4. Tuning studies

| Study | Factor | Values | Why these values |
|---|---|---|---|
| Learning rate | `train.learning_rate` | 0.01, **0.001**, 0.0001 | One decade either side of Adam's default: too high (unstable or diverging loss), default, too low (slow convergence). |
| Batch size | `train.batch_size` | 16, **32**, 64 | Powers of two around the reference. Smaller batches give noisier gradients (a mild regulariser) and more updates per epoch but slower epochs; larger batches are faster per epoch but may generalise worse. |
| Optimizer | `train.optimizer` | SGD, SGD + momentum 0.9, **Adam** | The three optimizers the spec requires (section 3.4). Momentum smooths SGD's updates; Adam adapts the step size per parameter. |
| Architecture factor | Model B head width (`model.head_units`) | 64 / **128** / 256 | Required by spec 3.5. Run on Model B (frozen ResNet-50), study `head_units`; results in `tuning_results.md` 5.10. |

Bold = reference value. 3 configs per study × 1 seed, with the reference shared: **7 runs** in total.

**Expected interaction.** All optimizers use the reference learning rate (0.001), because only one factor changes at a time. Plain SGD usually needs a larger learning rate than Adam, so it may look slow here. That is a finding to explain in the report, not a reason to change the protocol.

**Which model is tuned.** The studies run on the reference model in `base.yaml` (Model A). If the final model is Model B or C, the learning-rate study is repeated on it (`--set model.name=resnet50_finetune`), because fine-tuning a pretrained network needs a much smaller learning rate than training from scratch. The final model is Model C, and its learning rate, batch size, class weighting and dropout were tuned by the Model Architect ([`tuning_results.md`](tuning_results.md) 5.9).

**Compute budget.** The spec limits one run to 30 minutes on a free Colab GPU, so the three studies (7 runs) take at most about 3.5 GPU-hours. They can be split across sessions: finished runs are reused, so running a study again after a disconnect only trains what is missing (keep `experiments/` on Google Drive, `USE_DRIVE = True` in `notebooks/05_tuning_studies.ipynb`).

## 5. Selection rule

1. For each study, choose the value with the highest **validation macro-F1** (the project's primary metric).
2. If two values are within one standard deviation of each other (once several seeds exist), prefer the cheaper or simpler one (larger batch, fewer parameters).
3. Combine the chosen values into the final configuration. The Tech Lead trains it with seeds 42, 43 and 44.
4. The test set is never used for any of these decisions.

## 6. Learning curves and fit diagnosis

Every run saves `experiments/curves/<run_id>.png` (training vs validation loss and macro-F1, best epoch marked). `python -m src.experiments plot --study <name>` overlays all runs of a study.

Each run also gets a first label in the log (`src/curves.py`, `diagnose_fit`):

| Label | Rule | Typical remedy |
|---|---|---|
| underfitting / did not learn | training loss never fell more than 5 % below its first-epoch value (stays near chance) | change the learning rate, batch size or optimizer; check for an unstable setup |
| underfitting / not converged | validation loss still at its minimum on the last epoch | train longer, larger learning rate, more capacity |
| underfitting / not converged | after the best epoch the training loss fell by more than 5 % and the validation macro-F1 did not drop: the model was still learning and early stopping reacted to a noisy validation loss | more patience, early stopping on validation macro-F1, larger learning rate |
| overfitting | after the best epoch, validation loss rose by more than 10 % while training loss kept falling | more dropout / augmentation, earlier stopping, smaller model |
| good fit | otherwise | — |

The label is a starting point. The important curves are still inspected and discussed in the report. The rules are applied in the order of the table. Training and validation *losses* are not compared directly: with class weights the training loss is weighted and the validation loss is not.

## 7. Final result over three seeds

```bash
python -m src.experiments run --config configs/final.yaml --seeds 42 43 44 --name final
python -m src.experiments summary --study final
```

The summary reports the mean ± sample standard deviation (`ddof=1`) of every validation metric over the three seeds (`experiments/summary_final.csv`).

## 8. Interfaces with the team

| Member | Interface |
|---|---|
| Ammar (Tech Lead) | `python -m src.train` now logs every run automatically (`--no-log` turns it off). The final 3-seed run and its mean ± std use the commands in section 7. Baselines are logged with `tracking.log_run(config, metrics=..., params=...)`. |
| Ghada (Data) | The batch-size study relies on `make_datasets` reading `train.batch_size` from the config (it does). The imbalance and augmentation ablations can be written as studies in `configs/studies.yaml` (factor `data.class_weights` or `data.augmentation`), so they get the same one-factor check, logging and plots. |
| Marwan (Models) | Same for the architecture and regularization ablations (e.g. factor `model.dropout`). Who runs the architecture-factor tuning study is still to be agreed. |
| Youssef (Evaluation) | Evaluating a logged model with `--name <run_id>` links `experiments/eval/<run_id>_val/` to its row in the log. `experiments/eval/` stays owned by Evaluation & Deployment. |
| Everyone | On Colab, run `%env EXPERIMENT_AUTHOR=<name>` once, then commit the new files in `experiments/runs/` and `experiments/curves/`. |

## 9. Timeline

| Milestone | Work | Status |
|---|---|---|
| 1 (Week 9) | Log schema, run IDs, timer, parameter counting, tuning plan | ✅ done |
| 2 (Week 10) | `src/tracking.py`, `src/curves.py`, `src/experiments.py` with the one-factor check, study configs, logging in `src/train.py`, unit tests | ✅ done |
| 3 (Weeks 11–12) | Reuse one reference run across studies, record versions/GPU per run, import Model B's run into the log, Colab notebook `05_tuning_studies.ipynb` | ✅ done; Model A builder merged (PR #5) |
| 4 (Week 13) | Run the 7 study runs on a Colab GPU, interpret the curves, choose the values on validation, write report section 5 | ✅ done 16 Dec: results in [`tuning_results.md`](tuning_results.md) |
| 4 (Week 13) | 3-seed final run | ✅ done by the Model Architect on Model C (batch 64: 0.610 ± 0.004, [`tuning_results.md`](tuning_results.md) 5.9) |
| 4 (Week 13) | Architecture factor | ✅ done 21 Dec by the Experimentation Engineer: Model B head width 64 / 128 / 256 → 0.524 / 0.584 / 0.546; 128 kept |
| Week 14 | Present the experiments section | |
