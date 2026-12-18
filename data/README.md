# data/

The dataset is **not** stored in git (it is about 3 GB). Download it into `data/raw/`.

## Source and licence

- **HAM10000**, Harvard Dataverse: [doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T)
- Kaggle mirror: [kmader/skin-cancer-mnist-ham10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
- Licence: CC BY-NC 4.0 (non-commercial, attribution required)
- Cite: P. Tschandl, C. Rosendahl and H. Kittler, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions," *Scientific Data*, vol. 5, 180161, 2018.

## Download

```bash
python data/download.py
```

The downloader reads the public Kaggle archive and extracts the metadata and
original JPEGs into `data/raw/`. If the transfer is interrupted, rerun the same
command to resume from the images already saved. Run the audit after the
downloader reports that the dataset is ready.

## Expected layout after download

```
data/raw/
├── HAM10000_metadata.csv      lesion_id, image_id, dx, dx_type, age, sex, localization
├── HAM10000_images_part_1/    5,000 JPEG images (600 x 450)
└── HAM10000_images_part_2/    5,015 JPEG images
```

Note: some mirrors (for example on Hugging Face) contain more than 10,015 rows or come pre-split. Use one of the two sources above.

## Data engineer checks

Run the audit before training. It reads the extracted dataset in place, reports
metadata and image integrity, and prints split distributions and train-only
weights. Use a different extracted location with the existing path override.

```bash
python -m src.data --config configs/base.yaml
python -m src.data --set "data.raw_dir=/path/to/extracted/HAM10000"
```

From a fresh checkout, run these commands from the repository root to
download the dataset and generate `data/processed/ham10000_split_seed42.csv`.
The export contains `image_id`, `lesion_id`, `dx`, and `split`.

```bash
python -m pip install -r requirements.txt
python data/download.py
python -m src.data --config configs/base.yaml --save-split
```

Give sample audits a separate output directory to keep the full-dataset
manifest available.

```bash
python -m src.data --config configs/base.yaml --save-split --set data.raw_dir=data/processed/smoke data.processed_dir=data/processed/smoke
```

### Cleaning decisions

- **Missing values.** Metadata preparation trims `image_id`, `lesion_id`, and `dx`.
  The pipeline stops on null or blank values in those fields. They are needed
  to find the file, group views of a lesion, and assign its target class.
  It also stops when metadata has no matching image. The audit reports
  unmatched files and decodes each matched image to check readability.
- **Duplicate records and images.** Exact repeated metadata rows are dropped
  from the in-memory table so they contribute one example. Remaining
  repeated image IDs and multiple files with the same filename stem raise
  errors because the intended record or file is ambiguous. Duplicate
  detection uses rows and image IDs. The loader has no byte-hash or visual
  similarity check for copies with different IDs. The raw files and CSV
  stay intact.
- **Repeated lesion IDs.** A lesion can have several distinct images.
  The splitter keeps all its views and assigns the whole lesion to one
  split to keep related images out of the holdouts. A lesion with
  conflicting diagnoses raises an error because the group cannot be
  stratified reliably.
- **Optional metadata.** Age, sex, localization, and diagnosis provenance
  are retained in the metadata for auditing. All model inputs use RGB
  images, so inference does not depend on optional fields that may be
  missing. Imputing those fields would add unused data, and dropping
  their rows would discard usable images.

Splitting balances per-diagnosis image counts against the configured ratios
while assigning each lesion as a group. It reserves a training lesion per
diagnosis and aims to represent each diagnosis in all splits when at least three
lesions are available for that diagnosis. Achieved ratios depend on lesion
sizes. The split is reproducible from the CSV and config. Experiment
configurations inherit `data.split.seed: 42` from `configs/base.yaml`, so
varying `experiment.seed` preserves the split assignments.

### Input pipeline

`src.data.make_datasets` returns lazy batched TensorFlow datasets keyed by
`train`, `val`, and `test`. It uses the same RGB decoder and bilinear
resize as inference. Images are emitted as float32 in [0, 1] at the
configured size (224 × 224 by default), with one-hot labels in YAML order.
Train-only class weights use N / (K × n_class) from the training split.

With `data.input_pipeline: cached`, each training image is decoded and
resized once per fit. The in-memory cache stores the rounded uint8 image
before shuffling and restores float32 batches after shuffling. Rounding
changes a resized training pixel by at most 0.5/255, up to floating-point
roundoff. The full 224 × 224 training split uses about 1 GiB for cached
RGB pixels. Validation and test use the original float32 preprocessing.

The training entry point applies horizontal flips and rotations up to
9 degrees in either direction with reflection padding in the model's
training graph, where TensorFlow can place them on a GPU. Validation
and inference bypass the random transforms. Use `data.input_pipeline: legacy`
to run the uncached, dataset-side augmentation path for comparison or
on machines with limited RAM.

## Local findings

The Kaggle metadata has 10,015 image records across 7,470 lesions, with up to
six images per lesion. There were 57 missing ages, 57 unknown sex values, and
234 unknown localizations. There were zero missing required identifiers or
labels and zero duplicate rows or image IDs. The pipeline retains the
corresponding rows because the model takes images as input.

The seed-42 split assigned 7,011 train images across 5,228 lesions, plus 1,502
images across 1,121 lesions in each holdout. Image IDs and lesion IDs were
disjoint across the three splits. The class counts and resulting training
weights below were calculated from the full metadata.

| Diagnosis | Total images | Train | Validation | Test | Training weight |
|---|---:|---:|---:|---:|---:|
| akiec | 327 | 229 | 49 | 49 | 4.3737 |
| bcc | 514 | 360 | 77 | 77 | 2.7821 |
| bkl | 1,099 | 769 | 165 | 165 | 1.3024 |
| df | 115 | 81 | 17 | 17 | 12.3651 |
| mel | 1,113 | 779 | 167 | 167 | 1.2857 |
| nv | 6,705 | 4,693 | 1,006 | 1,006 | 0.2134 |
| vasc | 142 | 100 | 21 | 21 | 10.0157 |

The full dataset audit matched all 10,015 JPEGs to their metadata. There were
zero unmatched files or metadata rows. All 10,015 images decoded as
600 × 450 RGB JPEGs.

## Ablations

Use the same Model A configuration, split, seed, and training settings for
both runs of each study. Hold augmentation on when varying
`data.class_weights`. Hold class weights on when varying `data.augmentation`.
Keep the test split for final evaluation.

```bash
export EXPERIMENT_AUTHOR=Ghada
python -m src.train --config configs/base.yaml --validation-report --factor data.class_weights \
  --set experiment.study=class_weights experiment.name=class_weights_off data.class_weights=false
```

The tracker saves full settings, seed, epoch timings, and training curves.
`--validation-report` adds per-class precision, recall, F1, and support for
the restored best validation-loss epoch. See the
[data engineering results](../report/data_engineering_results.md) for the
local runs and exact settings.
