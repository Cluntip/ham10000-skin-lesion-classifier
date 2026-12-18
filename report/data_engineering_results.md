# HAM10000 input pipeline and Model A ablations

## Implementation summary

- **Input pipeline (T6).** The training pipeline caches bilinearly resized RGB
  images as uint8 before reshuffling and restores float32 batches in [0, 1].
  At 224 × 224, the cache uses about 1 GiB for training pixels. Rounding
  changes a training pixel by at most 0.5/255, up to floating-point roundoff.
  The fit graph applies seeded horizontal flips and rotations up to 9°
  with reflection padding during training. Validation and test follow the
  original float32 preprocessing. The classifier's input dimensions,
  label order, and checkpoint layout are preserved.
- **Class weighting and augmentation.** Each ablation pair varies one
  training switch. The four Model A runs record validation accuracy,
  macro-F1, per-class precision, recall, F1 and support, and learning curves.
- **Data cleaning documentation.** The data guide explains why the loader
  drops exact repeated metadata rows, rejects missing required fields and
  ambiguous image IDs, and keeps every view of a lesion in the same split.
  Optional fields such as age and sex are retained for auditing. The models
  take RGB images, which allows records with missing optional fields to
  remain in the dataset. [Cleaning decisions](../data/README.md#cleaning-decisions)

## Split and leakage checks

The seed-42 manifest contains 7,011 training images, 1,502 validation
images, and 1,502 test images. The local split matched the existing
manifest row for row. Image IDs and lesion IDs were disjoint across
splits. Training, timing, and ablation scoring used the training
and validation splits.

A separate SHA-256 check read all 10,015 JPEGs and found two groups of
byte-identical images. Each group was contained within a single split.
The checksum was a separate audit. The loader detects duplicates using
metadata rows and image IDs, and the test split was used for integrity
checks only.

## Local experiment setup

Model A used Adam at 0.001, batch size 32, training seed 42, and split
seed 42. The classifier selects the epoch with the lowest validation
loss. The ablations ran for six epochs at 64 × 64 to fit the local CPU
budget. Every run used the complete training and validation splits.

The machine used an Intel Core i7-12700H under Windows with TensorFlow
2.21.0 and Keras 3.12.0. The TensorFlow runtime reported a CPU device.
The previously reported 113 seconds per epoch came from a Tesla T4.

## Input pipeline timing

Each timed epoch includes training and validation. The first epoch
includes graph startup and, for the cached pipeline, cache population.
The 64 × 64 comparisons use the median of epochs two through six.
Each pair held model, class weights, augmentation, and thread settings
fixed and changed `data.input_pipeline`.

| Comparison | First epoch, legacy | First epoch, cached | Warm epoch, legacy | Warm epoch, cached | Warm time reduction |
|---|---:|---:|---:|---:|---:|
| 64 × 64, legacy first | 75.55 s | 54.01 s | 90.56 s | 9.56 s | 89.4% |
| 64 × 64, cached first | 68.60 s | 15.26 s | 72.83 s | 9.34 s | 87.2% |
| 224 × 224, cached first | 167.08 s | 123.17 s | 139.20 s | 161.59 s | −16.1% |

The initial cached run's warm epochs ranged from 8.98 to 32.01 seconds.
The cached repeat ranged from 9.21 to 9.47 seconds. The repeated pair
reversed the run order.

At 224 × 224, the first epoch was 26.3% faster with caching, while
the second epoch was 16.1% slower. The two-epoch mean fell from 153.14
to 142.38 seconds, a 7.0% reduction. The full-size pair has one warm
epoch per pipeline, so it did not establish a warm-epoch improvement.
GPU performance remains unmeasured.

An exploratory 224 × 224 run on the original code completed its first
epoch in 277 seconds before it was interrupted during the second epoch.
Its console transcript is in `data/processed/ghada_t6_baseline_console.txt`.
The completed pairs use epoch timings from the tracker.

| Timing run | Resolved settings and metrics | Learning curves |
|---|---|---|
| Initial 64 × 64 legacy | [Run JSON](../experiments/runs/20261218-105948_ghada_t6_legacy_cpu64_s42.json) | [Loss and macro-F1](../experiments/curves/20261218-105948_ghada_t6_legacy_cpu64_s42.png) |
| Initial 64 × 64 cached | [Class weights on run JSON](../experiments/runs/20261218-110244_ghada_class_weights_on_cpu64_s42.json) | [Loss and macro-F1](../experiments/curves/20261218-110244_ghada_class_weights_on_cpu64_s42.png) |
| Repeat 64 × 64 cached | [Run JSON](../experiments/runs/20261218-110827_ghada_t6_repeat_cached_cpu64_s42.json) | [Loss and macro-F1](../experiments/curves/20261218-110827_ghada_t6_repeat_cached_cpu64_s42.png) |
| Repeat 64 × 64 legacy | [Run JSON](../experiments/runs/20261218-111551_ghada_t6_repeat_legacy_cpu64_s42.json) | [Loss and macro-F1](../experiments/curves/20261218-111551_ghada_t6_repeat_legacy_cpu64_s42.png) |
| 224 × 224 cached | [Run JSON](../experiments/runs/20261218-112052_ghada_t6_cached_cpu224_s42.json) | [Loss and macro-F1](../experiments/curves/20261218-112052_ghada_t6_cached_cpu224_s42.png) |
| 224 × 224 legacy | [Run JSON](../experiments/runs/20261218-112621_ghada_t6_legacy_cpu224_s42.json) | [Loss and macro-F1](../experiments/curves/20261218-112621_ghada_t6_legacy_cpu224_s42.png) |

## Model A validation ablations

In the class-weight pair, augmentation was on. In the augmentation
pair, class weights were on. Each pair varied its named factor.
Accuracy and recall are percentages, and macro-F1 is on a 0–1 scale.

| Experiment | Best epoch | Accuracy | Macro-F1 | akiec recall | bcc | bkl | df | mel | nv | vasc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Class weights on | 2 | 57.52 | 0.1472 | 6.12 | 0.00 | 0.00 | 70.59 | 5.99 | 83.40 | 0.00 |
| Class weights off | 6 | 67.24 | 0.2074 | 0.00 | 23.38 | 9.70 | 0.00 | 16.17 | 94.33 | 0.00 |
| Augmentation on | 2 | 57.52 | 0.1472 | 6.12 | 0.00 | 0.00 | 70.59 | 5.99 | 83.40 | 0.00 |
| Augmentation off | 3 | 50.13 | 0.1795 | 4.08 | 1.30 | 0.00 | 70.59 | 31.14 | 67.59 | 28.57 |

**Class weights.** Mean recall across the six non-`nv` classes rose
from 8.21% to 13.78%, driven largely by `df`, which had 17 validation
examples. Recall fell for `bcc`, `bkl`, and `mel`. Overall accuracy
fell by 9.72 points and macro-F1 fell by 0.0601. The unweighted
run's validation macro-F1 rose from 0.1146 to 0.2074 by epoch six.

**Augmentation.** With augmentation, validation accuracy rose by 7.39
points while macro-F1 fell by 0.0323. Melanoma recall fell from
31.14% to 5.99%. Training macro-F1 rose to 0.1871 with augmentation
and 0.1915 without it. Both validation macro-F1 curves peaked at
epoch five (0.2075 with augmentation and 0.2048 without). Validation
loss selected epoch two with augmentation and epoch three without.
The curves describe one seed and a six-epoch budget.
[Validation macro-F1 overlay](../experiments/curves/study_augmentation_val_macro_f1.png)
and [validation loss overlay](../experiments/curves/study_augmentation_val_loss.png).

| Run | Resolved settings and metrics | Learning curves |
|---|---|---|
| Class weights on | [Run JSON](../experiments/runs/20261218-110244_ghada_class_weights_on_cpu64_s42.json) | [Loss and macro-F1](../experiments/curves/20261218-110244_ghada_class_weights_on_cpu64_s42.png) |
| Class weights off | [Run JSON](../experiments/runs/20261218-110414_ghada_class_weights_off_cpu64_s42.json) | [Loss and macro-F1](../experiments/curves/20261218-110414_ghada_class_weights_off_cpu64_s42.png) |
| Augmentation on | [Run JSON](../experiments/runs/20261218-110533_ghada_augmentation_on_cpu64_s42.json) | [Loss and macro-F1](../experiments/curves/20261218-110533_ghada_augmentation_on_cpu64_s42.png) |
| Augmentation off | [Run JSON](../experiments/runs/20261218-110650_ghada_augmentation_off_cpu64_s42.json) | [Loss and macro-F1](../experiments/curves/20261218-110650_ghada_augmentation_off_cpu64_s42.png) |

## Verification

The repository test suite passed all 63 tests. Pipeline checks covered
cache reuse across epochs, reshuffling, one-hot labels, holdout pixel
parity, and training-only model augmentation. The tracker integration
test checked the author, factor value, validation report, and curve.
The successful suite run imported TensorFlow before pytest and used
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` after a native DLL-load error during
the initial pytest launch.

```bash
TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -c "import tensorflow; import pytest; raise SystemExit(pytest.main(['-q']))"
```

A one-epoch synthetic smoke check exercised the optimized trainer with
the frozen ResNet-50 and saved a compatible Model B weights file.
Model C is a stub in this checkout. The smoke check loaded the builder
from `775edc4` on the fetched fine-tuning branch in isolation, loaded
the Model B checkpoint, and verified that fine-tuning updated the
last residual block while preserving the earlier layers and batch
normalization statistics.

Each completed run's author, resolved configuration, study factor and
validation metrics were checked against the experiment log, and all
nine run curves and both augmentation overlays were verified.

## Reproduction

Set `EXPERIMENT_AUTHOR=Ghada`, `TF_NUM_INTRAOP_THREADS=6`,
`TF_NUM_INTEROP_THREADS=2`, and `OMP_NUM_THREADS=6` in the shell.
Use each row's values in the command below.

| Experiment name | Study | Factor | Pipeline | Class weights | Augmentation |
|---|---|---|---|---|---|
| `ghada_t6_legacy_cpu64` | `input_pipeline` | `data.input_pipeline` | legacy | true | true |
| `ghada_class_weights_on_cpu64` | `class_weights` | `data.class_weights` | cached | true | true |
| `ghada_class_weights_off_cpu64` | `class_weights` | `data.class_weights` | cached | false | true |
| `ghada_augmentation_on_cpu64` | `augmentation` | `data.augmentation` | cached | true | true |
| `ghada_augmentation_off_cpu64` | `augmentation` | `data.augmentation` | cached | true | false |
| `ghada_t6_repeat_cached_cpu64` | `input_pipeline_repeat` | `data.input_pipeline` | cached | true | true |
| `ghada_t6_repeat_legacy_cpu64` | `input_pipeline_repeat` | `data.input_pipeline` | legacy | true | true |
| `ghada_t6_cached_cpu224` | `input_pipeline_cpu224` | `data.input_pipeline` | cached | true | true |
| `ghada_t6_legacy_cpu224` | `input_pipeline_cpu224` | `data.input_pipeline` | legacy | true | true |

```bash
python -m src.train --config configs/base.yaml --seed 42 --validation-report \
  --factor FACTOR --set experiment.name=NAME experiment.study=STUDY \
  data.input_pipeline=PIPELINE data.class_weights=WEIGHTS data.augmentation=AUGMENTATION \
  'data.image_size=[64,64]' train.epochs=6
```

For the two 224 × 224 timing runs, use `'data.image_size=[224,224]'`
and `train.epochs=2` and omit `--validation-report`.

PR #4's tracker records the resolved config, seed, author, per-epoch
history, and restored-model validation metrics. The
[experiment log](../experiments/experiment_log.csv) contains nine
completed Ghada runs alongside the eight earlier records. For both
224 × 224 runs, the automatic hardware probe detected the laptop's
RTX 3050 even though TensorFlow ran on CPU. The two run records retain
the hardware detection and the CSV reports the actual CPU execution.

## Files changed

- `src/data.py` adds the uint8 cache and shares the existing random
  transforms between the legacy and model training paths.
- `src/train.py` moves augmentation into the fit graph and records
  per-epoch time and optional per-class validation metrics.
- `configs/base.yaml` enables the optimized pipeline by default.
- `tests/test_data.py` checks cache reuse, preprocessing parity,
  training-only augmentation, and experiment logging.
- `data/README.md` documents the cleaning decisions, pipeline, and
  ablation commands. `report/data_engineering_results.md` records the
  results and reproduction settings.
- `experiments/experiment_log.csv` was regenerated by PR #4's tracker.
  The nine run JSON files, their nine curves, and the two augmentation
  overlays are linked above.
- Each completed run also has a local transcript at
  `data/processed/<experiment name>_console.txt`. The interrupted probe
  has `data/processed/ghada_t6_baseline_console.txt`. Intermediate
  test transcripts are `data/processed/ghada_pytest.txt` and
  `data/processed/ghada_pytest_final.txt`.

Implementation, test, and report drafting used AI coding assistance.

## Branch status and remaining verification

`feature/data-engineering` was fast-forwarded to `origin/main` at
`5c8043e`, which already included PR #4. The data engineering changes
and experiment artifacts were prepared on `feature/data-engineering`.

The benchmark measured CPU execution. GPU performance against the
historical Tesla T4 result is still unmeasured. The ablation findings
apply to the six-epoch, 64 × 64, seed-42 setup. Model C's compatibility
check exercised its builder from the fine-tuning branch in isolation.
