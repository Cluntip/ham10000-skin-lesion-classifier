# Results files

| File | What it is | How it was made |
|---|---|---|
| `validation_m3.json` | Validation results of the baselines and Models A and B: summary metrics, recall and F1 per class, confusion matrices, AUC per class, top confusions, the melanoma-threshold sweep and the fixed rule, and Model B's 20 most confident mistakes | The `RESULTS_JSON` line printed by the Colab evaluation notebook of that commit (its steps are now `python -m src.run_evaluation val`, which writes the same content to `experiments/eval/comparison_val/results.json`). Colab T4, 17 Dec 2026, branch `youssef/eval-models-m3` at commit `f9d0726`. Models A and B were re-trained in that run with `configs/base.yaml` / `configs/resnet50_frozen.yaml` (seed 42). Copied unchanged. |

The plots in `report/figures/val_*.png` come from the same run. `val_confusion_matrices.png`, `val_metrics_comparison.png` and `val_roc_mel.png` were redrawn locally from the saved predictions, with `compare_models(..., names=[the six models in the report])`. That gives a 3-column grid without the round-trip check copy.

The test split has not been used yet. Its results come from `python -m src.run_evaluation test`, run once on the final model.
