# Model B Design

Model B measures how well ImageNet features transfer to seven-class HAM10000
classification. A frozen ResNet-50 extracts image features and a small trainable
classifier maps those features to the seven diagnoses. Compare its validation
results with the team's baselines and custom CNN using the same lesion-level split.

## Input and output

Ghada's data pipeline supplies batches shaped `(batch, 224, 224, 3)` with
`float32` RGB pixels in `[0, 1]`. The model restores the pixel scale to
`[0, 255]`, reverses RGB to BGR, and subtracts the ImageNet channel means.
Embedding this adapter in the model gives training and exported inference the
same transformation. The seven one-hot label positions and the seven softmax
outputs follow `data.classes` in the YAML config
(`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`).
[Data pipeline](../data/README.md) · [Keras ResNet preprocessing](https://keras.io/api/applications/resnet/resnet_preprocessing/)

## Architecture and design choices

```text
224 × 224 × 3 RGB image
  → ImageNet pixel adapter
  → Frozen ResNet-50 → 7 × 7 × 2,048 feature map
  → GlobalAveragePooling2D → 2,048 features
  → Dense(128, ReLU) → Dropout(0.3) → Dense(7, softmax)
```

| Layer | Output shape per image | Parameters | Reason |
| --- | --- | ---: | --- |
| RGB input | 224 × 224 × 3 | 0 | Receive the shared data pipeline's RGB tensor. |
| Channel reversal and rescaling | 224 × 224 × 3 | 0 | Match the pixel order, scale, and channel means used by the ImageNet weights. |
| ResNet-50 without the ImageNet classifier | 7 × 7 × 2,048 | 23,587,712 frozen | Reuse the learned feature extractor. Inference mode keeps its BatchNormalization statistics fixed. |
| Global average pooling | 2,048 | 0 | Summarize each feature map with one value and keep the classifier small. |
| Dense with ReLU | 128 | (2,048 + 1) × 128 = 262,272 | Learn combinations of features relevant to HAM10000. Classifier width is an experiment setting. |
| Dropout | 128 | 0 | Randomly mask 30% of head activations in training mode to reduce reliance on individual features. |
| Dense with softmax | 7 | (128 + 1) × 7 = 903 | Return a probability for each of the seven mutually exclusive classes. |

A Dense layer has one weight for each input-to-output connection and one bias per
output. At width 128, the model has **23,850,887 total parameters** and
**263,175 trainable parameters**. Verify the layer shapes and counts with
the project's Keras builder. The architecture can be inspected offline.

```python
from src.config import load_config
from src.models import build_resnet50_frozen

config = load_config("configs/resnet50_frozen.yaml")
model = build_resnet50_frozen(config, weights=None)
model.summary(expand_nested=True, show_trainable=True)
```

### ResNet-50 backbone counts

Each convolution with bias has `(height × width × input channels + 1) × filters`
parameters. Each BatchNormalization layer has four values per channel
(gamma, beta, moving mean, and moving variance). They all count in the total.
[Keras 3.12 ResNet-50 source](https://github.com/keras-team/keras/blob/v3.12.0/keras/src/applications/resnet.py)

| Stem layer | Output shape | Parameters |
| --- | --- | ---: |
| Backbone input | 224 × 224 × 3 | 0 |
| `conv1_pad` | 230 × 230 × 3 | 0 |
| `conv1_conv`, 7 × 7, stride 2 | 112 × 112 × 64 | (7 × 7 × 3 + 1) × 64 = 9,472 |
| `conv1_bn` | 112 × 112 × 64 | 4 × 64 = 256 |
| `conv1_relu` | 112 × 112 × 64 | 0 |
| `pool1_pad` | 114 × 114 × 64 | 0 |
| `pool1_pool`, 3 × 3, stride 2 | 56 × 56 × 64 | 0 |

Within a block, `S` is the output spatial size, `F` the bottleneck width, and
`C` the number of input channels. The first block in a stage uses a convolution
on the shortcut to match its output shape. The other blocks use an identity
shortcut and have `C = 4F`. The first block of stages 3 through 5 downsamples
in the shortcut and first main convolution. The middle 3 × 3 convolution uses
same padding to keep the dimensions aligned for addition.

| Block layer suffix | Output shape | Parameters |
| --- | --- | ---: |
| `_0_conv` (first block only) | S × S × 4F | (C + 1) × 4F |
| `_0_bn` (first block only) | S × S × 4F | 16F |
| `_1_conv` | S × S × F | (C + 1) × F |
| `_1_bn` | S × S × F | 4F |
| `_1_relu` | S × S × F | 0 |
| `_2_conv` | S × S × F | (9F + 1) × F |
| `_2_bn` | S × S × F | 4F |
| `_2_relu` | S × S × F | 0 |
| `_3_conv` | S × S × 4F | (F + 1) × 4F |
| `_3_bn` | S × S × 4F | 16F |
| `_add` | S × S × 4F | 0 |
| `_out` | S × S × 4F | 0 |

| Stage | S | F | C in first block | Blocks | Stage parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| `conv2` | 56 | 64 | 64 | 3 | 220,032 |
| `conv3` | 28 | 128 | 256 | 4 | 1,230,336 |
| `conv4` | 14 | 256 | 512 | 6 | 7,129,088 |
| `conv5` | 7 | 512 | 1,024 | 3 | 14,998,528 |

The stem contributes 9,728 parameters. Add it to the four stages to recover
the backbone total of 23,587,712.

## Training and checkpoint

Use the [frozen-model config](../configs/resnet50_frozen.yaml) after the team
records both baselines and the full dataset is available. The reference uses
Adam at `0.001`, batch size `32`, and training seed `42`. Keep the data split
seed fixed across runs. The optimizer comparison determines which optimizer the
team keeps.

Categorical cross-entropy trains the model against the one-hot labels. The
reference config enables training-only class weights and augmentation. Early
stopping monitors validation loss and restores the best epoch's weights.
Compare configurations using validation macro-F1 to give each diagnosis equal
importance, and check per-class recall to see where the averages hide a drop.

```bash
python -m src.train --config configs/resnet50_frozen.yaml \
  --save-weights experiments/checkpoints/resnet50_frozen_seed42.weights.h5 \
  --save-history experiments/checkpoints/resnet50_frozen_seed42.csv
```

The first training run loads the ImageNet weights from Keras. The checkpoint
saves the weights restored by early stopping. When reporting its metrics, use
the history row with the lowest `val_loss`. Keep the resolved config and run ID
with the checkpoint to recover the architecture, label order, and split. Time
the run on a free Colab GPU.

## Architecture and regularization experiments

Hold the split, seed, optimizer, learning rate, augmentation, class weighting,
and training budget fixed within each comparison. Each variant uses the
width-128, Dropout-0.3 run as its reference.

| Question | Single change | Evidence to record |
| --- | --- | --- |
| Does a smaller classifier work as well? | [Width 64](../configs/resnet50_frozen_head_64.yaml) | Validation macro-F1, trainable parameter count, and training and validation curves. |
| Does Dropout improve validation performance? | [Dropout off](../configs/resnet50_frozen_no_dropout.yaml) | Validation macro-F1 and the gap between training and validation curves. |

The width-64 head has `(2,048 + 1) × 64 + (64 + 1) × 7 = 131,591`
trainable parameters. Removing Dropout leaves the parameter count at 263,175.
Use the same command with the chosen config and separate checkpoint and CSV
paths for each run. Log each run ID, date, author, resolved config, seed,
runtime, parameter counts, and metrics in the shared experiment log. Keep the
held-out test split for the final evaluation.

## Model B validation with the cached input pipeline

Both Colab T4 runs used commit 4fc2ae2, seed 42, the same lesion split,
and the same 128-unit classifier. The ablation set
data.class_weights=false. The metrics below describe the checkpoint
restored at the lowest validation loss.

| Class weights | Run record | Best epoch | Training time | Validation accuracy | Validation macro-F1 | Melanoma recall | Validation loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| On | [Cached reference](../experiments/runs/20261218-124315_resnet50_frozen_cached_reference_s42.json) | 14 | 13 min 5 s | 70.71% | 0.5844 | 67.66% (113/167) | 0.7226 |
| Off | [Class-weight ablation](../experiments/runs/20261218-130453_resnet50_frozen_class_weights_off_s42.json) | 4 | 6 min 31 s | 77.50% | 0.5268 | 38.32% (64/167) | 0.6121 |

Removing class weights increased recall for the majority class (nv) from
74.45% to 94.04% and reduced recall for each of the other six classes.
The project's primary metric, validation macro-F1, selects the class-weighted
reference checkpoint for Model C initialization. Use model_b.weights.h5
from the resnet50_frozen_cached_reference_seed42_20261218T122945Z.zip
run bundle. Selection used the validation split.

## Manual GradientTape demonstration

Take one training batch and record its categorical cross-entropy. Run a forward
pass inside `tf.GradientTape`, compute gradients for the trainable weights, and
apply them with the optimizer. Measure the loss again on the same batch. Use
inference mode for both measurements so Dropout does not change the comparison.
Use a separate model instance with the Dropout-off config so the forward
passes are deterministic with respect to Dropout.

```python
from src.config import load_config, set_seed
from src.data import make_datasets
from src.gradient_step import gradient_tape_step
from src.models import build_model
from src.train import build_optimizer

config = load_config("configs/resnet50_frozen_no_dropout.yaml")
set_seed(config["experiment"]["seed"])
images, labels = next(iter(make_datasets(config)["train"]))
model = build_model(config)
before, after = gradient_tape_step(
    model, build_optimizer(config["train"]), images, labels
)
print(f"Categorical cross-entropy before: {float(before):.6f}, after: {float(after):.6f}")
```

Include the measured loss values and explain the gradients and optimizer
update in the report.

## Checks before reporting results

- Confirm a preprocessed batch gives one vector of seven probabilities per
  image and keeps the label order.
- Confirm the head is trainable, the backbone stays frozen, and the exported
  classifier can run prediction in a fresh process.
- Check the shape and parameter tables against the expanded model summary.
- Record the real-data training results, runtime, ablation comparisons, and
  GradientTape measurements before drawing conclusions.
