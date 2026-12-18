# Model C Fine-Tuning Design

Model C starts from the complete trained [Model B checkpoint](resnet50_architecture.md#training-and-checkpoint), including its seven-class classifier. It adapts the last ResNet-50 residual block to HAM10000 while keeping the earlier features and BatchNormalization statistics fixed.

## Architecture and trainability

Model C inherits Model B's input size, pixel preprocessing, output class order, and classifier architecture. The [Model B architecture tables](resnet50_architecture.md#architecture-and-design-choices) show the full forward graph and output shapes.

| Trainable component | Output shape per image | Parameter calculation |
| --- | --- | ---: |
| `conv5_block3_1_conv` | 7 × 7 × 512 | (1 × 1 × 2,048 + 1) × 512 = 1,049,088 |
| `conv5_block3_2_conv` | 7 × 7 × 512 | (3 × 3 × 512 + 1) × 512 = 2,359,808 |
| `conv5_block3_3_conv` | 7 × 7 × 2,048 | (1 × 1 × 512 + 1) × 2,048 = 1,050,624 |
| Classifier head | 7 | 263,175 |

Model C has **23,850,887 total parameters** and **4,722,695 trainable parameters**. The shared trainer compiles the model after selecting the trainable layers. The backbone runs in inference mode, which preserves the BatchNormalization statistics while gradients update the selected convolutions. [Keras fine-tuning guide](https://keras.io/guides/transfer_learning/#fine-tuning)

## Training

Extract model_b.weights.h5 from the selected Model B bundle into
experiments/checkpoints/. The selected bundle is
resnet50_frozen_cached_reference_seed42_20261218T122945Z.zip.
This class-weighted run restored epoch 14 with 0.5844 validation macro-F1,
70.71% accuracy, and 67.66% melanoma recall. The configuration inherits the reference checkpoint's image size, head width, class order, and lesion split. It starts a new Adam optimizer at `0.00001` so fine-tuning makes small updates to the pretrained features.

```bash
python -m src.train --config configs/resnet50_finetune.yaml \
  --set model.frozen_weights=experiments/checkpoints/model_b.weights.h5 \
  --save-weights experiments/checkpoints/resnet50_finetune_seed42.weights.h5 \
  --save-history experiments/checkpoints/resnet50_finetune_seed42.csv
```

The trainer uses categorical cross-entropy and restores the checkpoint with the lowest validation loss. Compare Models B and C on the same validation split using macro-F1, melanoma recall, accuracy, and runtime. Record the Model B run ID with the Model C training results and reserve the test split for the team's final evaluation.

## Controlled validation experiments

Fix the Model B checkpoint, the lesion-level split and the input resolution
at 224 by 224. Run a one-epoch check before the full reference. Use Adam,
learning rate 0.00001, batch size 32, 0.30 Dropout, and Early Stopping on
validation loss for the reference. Measure wall time on Colab T4 and log
metrics for the restored checkpoint.

| Phase | Factor | Values |
| --- | --- | --- |
| Fine-tuning step size | train.learning_rate | 0.000003, 0.00001, 0.00003 |
| Class balancing | data.class_weight_power | 1.0, 0.5, 0.0 |
| Classifier regularization | model.dropout | 0.15, 0.30, 0.45 |
| Batch size and throughput | train.batch_size | 16, 32, 64 |

Use the best measured configuration from each phase as the reference for
the next. Class-weight power raises the inverse-frequency weights to the
specified exponent and normalizes the average example weight to one.
Power 1.0 preserves the original weighting, and power 0.0 gives uniform
weights.

Compare each restored checkpoint by validation macro-F1, melanoma recall,
and accuracy, in that order. Inspect the validation loss and macro-F1
curves and the per-class recalls. Record parameter counts, best epoch,
runtime, initialization run ID, and the resolved config. Repeat the selected
configuration with fine-tuning seeds 42, 43, and 44 on the same split and
the same starting Model B weights. Reserve the test split for the team's
final evaluation.

A complete Model C weights file can be evaluated or exported by the shared
CLI using its training configuration. The full Model C checkpoint supplies
the trained weights at evaluation and export time.

## Verification

The checkpoint tests compare Model C's initial predictions with Model B's predictions, verify the parameter counts, and check that one training batch updates the last block and classifier while keeping an earlier convolution and BatchNormalization statistics fixed.
