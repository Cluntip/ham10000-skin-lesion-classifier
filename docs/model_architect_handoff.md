# Model Architect handoff

**AIE231 · HAM10000 · Marwan · Validation and reproducibility**

## Summary

Model B adapts a frozen ImageNet ResNet-50 with a new seven-class classifier.
Model C starts from B's complete checkpoint and fine-tunes the final residual
block. In the seed-42 sweep, Batch 16 reached 0.6170 validation macro-F1 and
77.10% accuracy. Batch 64 reached 0.6137 macro-F1 and detected 108 of 167
melanomas, six more than Batch 16. The original seed-44 ZIP was recovered and verified. Batch 64 ranked first on three seeds with 0.6096 mean validation macro-F1 and has all three checkpoints ready for the evaluation handoff.

## Architecture and tensor shapes

![Model B and C architecture](figures/model_architect/architecture.png)

| Layer group | Output | Trainable in B | Trainable in C |
| --- | --- | --- | --- |
| ResNet preprocessing | 224 × 224 × 3 | 0 | 0 |
| ResNet-50 trunk | 7 × 7 × 2,048 | 0 | 4,459,520 |
| Global average pooling | 2,048 | 0 | 0 |
| Dense + ReLU | 128 | 262,272 | 262,272 |
| Dropout | 128 | 0 | 0 |
| Dense + Softmax | 7 | 903 | 903 |
| Total trainable | | 263,175 | 4,722,695 |

Both models contain 23,850,887 parameters. The classifier counts are
(2,048 + 1) × 128 and (128 + 1) × 7. The final three convolution counts and
expanded backbone shapes are in the [B architecture](resnet50_architecture.md)
and [C design](resnet50_fine_tuning.md). Global pooling limits head capacity.
Softmax with categorical cross-entropy fits the one-label task. The earlier
blocks and all BatchNormalization layers stay frozen in C.

## Data and controls

The split is fixed by lesion ID and contains 7,011 training, 1,502 validation,
and 1,502 held-out images. The archived manifests match SHA-256
a746730b2daa9cb696e62e583f45736248283c5d4572bef3a526d91b612511d2. Training uses 224 × 224 RGB images. The cached pipeline applies
augmentation on the training graph. Validation uses unaugmented images.
Seed replicates change C's training seed while keeping the starting B
checkpoint and the lesion split fixed.

## Model B results

| Setting | Validation accuracy | Macro-F1 | Melanoma recall | Training |
| --- | ---: | ---: | ---: | ---: |
| Legacy reference | 68.71% | 0.5640 | — | 40:48 |
| Cached reference, class weights on | 70.71% | 0.5844 | 67.66% | 13:05 |
| Cached class weights off | 77.50% | 0.5268 | 38.32% | 6:31 |

Without class weights, correct nevus predictions increased from 749 to 946,
while correct predictions in the remaining classes fell by 95. The weighted
reference restored epoch 14 and supplied C's starting weights. Its macro-F1
and melanoma recall were stronger. A manual GradientTape demonstration on
14 real training images reduced loss from 0.661004 to 0.642820 in one SGD
step. The classifier changed while the backbone stayed bit-identical.

## Model C controlled sweep

Adam used learning rate 0.00001 in the reference. The four phases compared
learning rate, class weight power, dropout and batch size. The next phase
started from the previous validation winner. Each run saved the weights
from the minimum validation loss before candidates were ranked by macro-F1.

| Trial | Macro-F1 | Accuracy | Melanoma recall | Val loss | Best epoch | Minutes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| batch_16 | 0.6170 | 77.10% | 61.08% | 0.6269 | 4 | 9.22 |
| batch_64 | 0.6137 | 76.70% | 64.67% | 0.6290 | 4 | 6.77 |
| half_weights | 0.6110 | 76.50% | 53.89% | 0.6221 | 4 | 6.81 |
| dropout_15 | 0.6104 | 77.50% | 48.50% | 0.6457 | 7 | 9.07 |
| uniform_weights | 0.6049 | 78.76% | 44.91% | 0.5975 | 4 | 6.95 |
| dropout_45 | 0.5978 | 76.03% | 51.50% | 0.6197 | 4 | 6.89 |
| reference | 0.5897 | 72.30% | 62.87% | 0.7276 | 8 | 9.36 |
| lower_lr | 0.5763 | 67.91% | 63.47% | 0.7755 | 1 | 4.89 |
| higher_lr | 0.5658 | 73.10% | 52.69% | 0.7217 | 7 | 8.94 |

![Validation results across the nine seed-42 trials](figures/model_architect/validation-sweep.png)

Full inverse-frequency weighting improved minority recall versus uniform
weights at batch 32. Tempering the weights to power 0.5 improved macro-F1.
Dropout 0.30 retained the highest macro-F1 in its phase. The batch comparison
then raised macro-F1 further, with distinct speed and melanoma-recall trade-offs.

## Generalization and seed stability

![Training and validation curves](figures/model_architect/learning-curves.png)

The C reference restored epoch 8. By epoch 13, training loss dropped from
0.3734 to 0.2956 while validation loss increased from 0.7276 to 0.8295.
This divergence is evidence of late-run overfitting. Early stopping
preserved the earlier checkpoint. Per-run learning curves and class
metrics are included in the shared experiment records.

| Candidate | Verified seeds | Macro-F1 mean ± SD | Accuracy mean ± SD | Melanoma recall mean ± SD |
| --- | --- | ---: | ---: | ---: |
| batch_16 | 42, 43, 44 | 0.6060 ± 0.0160 | 0.7632 ± 0.0140 | 0.5788 ± 0.0366 |
| batch_64 | 42, 43, 44 | 0.6096 ± 0.0038 | 0.7652 ± 0.0049 | 0.6168 ± 0.0374 |

![Validation macro-F1 across fine-tuning seeds](figures/model_architect/finalist-seeds.png)

The table uses sample standard deviation. Batch 64 gained 0.0035 mean
macro-F1 over Batch 16 on the same three seeds and averaged 61.68% melanoma
recall. The [selection record](../experiments/model_c/finalist_comparison.json)
lists the three run IDs and checkpoint SHA-256 values. The seed-44 ZIP
was recovered from the original run. No retraining was needed.

## Issues resolved and lessons

- **Colab runtime compatibility.** The T4 was visible to NVIDIA before
  TensorFlow could load CUDA. The notebook retained TensorFlow 2.21 and
  installed its matching CUDA dependencies before rerunning the GPU check.
- **Session resets.** Saved ZIPs contain each checkpoint, run JSON, curve,
  history, and split manifest. The notebook restores seed-42 results and
  repeats only the finalists.
- **Checkpoint handoff.** C loads B for training. A complete C checkpoint
  loads independently for evaluation and export. Tests check prediction
  equivalence at initialization, frozen BatchNormalization, and independent
  checkpoint loading.
- **Metric trade-offs.** Accuracy follows the large nevus class strongly.
  Macro-F1 and melanoma recall exposed regressions that accuracy alone obscured.

## Reproduction and evaluation handoff

- Install the repository requirements and use the archived B initialization.
- Use the named batch configuration in configs/ and set model.frozen_weights
  to the cached B checkpoint when training. Use the recorded seed and keep
  the lesion split fixed.
- Give the Tech Lead the resolved configuration and three matching C weights.
  The Evaluation Engineer can run the validation threshold sweep and
  rehearsal with src.run_evaluation. The single held-out test follows final
  approval. No held-out metrics are included in this handoff.

### Run the validation rehearsal

Place the three Batch 64 weights from the artifact handoff under
experiments/checkpoints/. Verify each checksum against the
[selection record](../experiments/model_c/finalist_comparison.json).
Use the project's pinned dependencies and original HAM10000 data.

```bash
python -m src.run_evaluation threshold \
  --config configs/resnet50_finetune_batch_64.yaml \
  --weights experiments/checkpoints/model_c_seed42.weights.h5

python -m src.run_evaluation test \
  --config configs/resnet50_finetune_batch_64.yaml \
  --weights 42=experiments/checkpoints/model_c_seed42.weights.h5 \
            43=experiments/checkpoints/model_c_seed43.weights.h5 \
            44=experiments/checkpoints/model_c_seed44.weights.h5 \
  --rehearse
```

After approval, replace the rehearsal flag with the team's final-test
confirmation and pass the threshold chosen on validation. The C weights
are complete and can be used directly for evaluation and export.

See the [experiment index](../experiments/README.md) and
[team evaluation checklist](evaluation_and_deployment_plan.md) for ownership
and commands. The handoff folder includes a combined validation CSV, ZIP
inventory with hashes, reusable notebooks, and finalist checkpoints.
