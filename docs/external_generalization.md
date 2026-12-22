# External generalization on BCN20000

This bonus experiment evaluates the saved HAM10000 classifiers on an
independent dermoscopy collection from Hospital Clínic de Barcelona. The
protocol holds the checkpoints, image preprocessing and seven-class argmax
rule fixed before looking at the external results.

## Dataset and cohort

[BCN20000, ISIC Archive collection 249](https://api.isic-archive.com/collections/249/)
provides the images and metadata. The cohort contains 210 histopathology-confirmed
lesions, 30 per class. Only public dermoscopic images with a lesion identifier
and CC-BY-NC attribution were eligible. One image was kept per lesion by
choosing the smallest image ID. The per-class sample was then drawn with
Python's random.Random(42) from the lesion-ID-sorted candidates. Lesions with
conflicting mapped labels were excluded. The cohort has zero overlapping image
IDs with the 10,015-image HAM10000 manifest.

| HAM10000 label | BCN20000 metadata label |
| --- | --- |
| akiec | Solar or actinic keratosis |
| bcc | Basal cell carcinoma |
| bkl | Seborrheic keratosis or solar lentigo |
| df | Dermatofibroma |
| mel | Melanoma, NOS |
| nv | Nevus |
| vasc | Benign soft tissue proliferations - Vascular |

The vascular mapping uses the archive's diagnosis family. The other mappings
use its diagnosis detail. Categories outside the seven-class task, including
melanoma metastasis, were excluded before sampling. The
[cohort CSV](results/bcn20000_external_cohort.csv) fixes the image IDs, lesion
IDs and mapped labels.

## Reproduce

Open the [executed notebook](../notebooks/external_generalization_bcn20000.ipynb)
to inspect the audit, evaluation command and saved outputs. Its default
mode reads the verified original results. Run the notebook with
RUN_INFERENCE enabled and the four saved weights available to reproduce the
evaluation.

Install the pinned requirements. Place the selected Model B reference weights
and the three Batch 64 Model C weights in experiments/checkpoints/. Verify the
Model C files against the [selection record](../experiments/model_c/finalist_comparison.json).
The SHA-256 of the frozen B initialization is
b38dd1d5393c7c1dd3c035425f24599249d8221041ed75ef310be06fe0ad14a0.

```bash
python -m data.download_bcn20000
python -m src.evaluate_external \
  --model model_b configs/resnet50_frozen.yaml experiments/checkpoints/model_b.weights.h5 \
  --model model_c_seed42 configs/resnet50_finetune_batch_64.yaml experiments/checkpoints/model_c_seed42.weights.h5 \
  --model model_c_seed43 configs/resnet50_finetune_batch_64.yaml experiments/checkpoints/model_c_seed43.weights.h5 \
  --model model_c_seed44 configs/resnet50_finetune_batch_64.yaml experiments/checkpoints/model_c_seed44.weights.h5
```

The evaluator writes metrics, per-image predictions, and confusion matrices to
experiments/eval/bcn20000_external/. The weight files and source images stay
outside Git. The images are attributed to Hospital Clínic de Barcelona under
CC BY-NC. Dataset descriptor: Hernández-Pérez et al., *Scientific Data*
11, 641 (2024), [doi:10.1038/s41597-024-03387-w](https://doi.org/10.1038/s41597-024-03387-w).

## Measured results

| Classifier | Accuracy | Macro-F1 | Melanoma recall |
| --- | ---: | ---: | ---: |
| Frozen Model B | 36.19% | 0.3683 | 53.33% |
| Model C, seed 42 | 38.57% | 0.3725 | 50.00% |
| Model C, seed 43 | 37.62% | 0.3581 | 56.67% |
| Model C, seed 44 | 36.67% | 0.3584 | 43.33% |
| Model C, mean ± sample SD | 37.62% ± 0.95 pp | 0.3630 ± 0.0082 | 50.00% ± 6.67 pp |

![Screenshot of the executed notebook showing the verified external cohort and measured results](figures/bcn20000_external_notebook_output.png)

*The screenshot shows the executed notebook output loaded from the original
evaluator's saved metrics. The results were recorded with TensorFlow 2.21 on
CPU.*

![Model B and Model C external scores](figures/bcn20000_external_comparison.png)

On the same 210 images, Model C's mean macro-F1 was 0.0052 lower
than Model B's. Model C's lowest mean recall was 8.89% for df.
The seed variation measures fine-tuning runs initialized from one Model B
checkpoint. See the [full results](results/bcn20000_external_metrics.json)
for confusion matrices, per-class scores and checkpoint fingerprints and the
[cohort audit](results/bcn20000_cohort_audit.json) for sampling counts and
the overlap check.

## Interpretation

### How much performance transfers?

A constant classifier achieves 14.29% accuracy on this balanced seven-class
cohort. Both models exceed that reference, with 36.19% accuracy for B and
37.62% for C. C correctly classified 15 of the 30 melanoma images on average
across its three seeds. The scores show some predictive ability on external
images, with a substantial drop in performance.

| Classifier | HAM10000 validation balanced accuracy | BCN20000 balanced accuracy |
| --- | ---: | ---: |
| Model B | 67.74% | 36.19% |
| Model C, mean over the same three seeds | 61.49% | 37.62% |

Balanced accuracy averages recall over classes. It equals ordinary accuracy
on the external cohort, where every class has 30 images. Using this measure
on both datasets makes the observed drop visible even after giving the
classes equal weight. The gap still combines changes in source, case mix
and the criteria used to select this cohort.

### Where did Model C struggle?

Model C's lowest external recall was 8.89% for dermatofibroma (df).
Across the three sets of predictions on the same 30 df images, C classified
8 of 90 correctly and most often predicted nv (27) or bkl (26).
Melanoma recall was 50.00% on average, while nevus recall was 62.22%.
These class-level results explain why the mean macro-F1 stayed low even
with C's small accuracy gain over B.

The images come from a different institution and the cohort contains only
histopathology-confirmed cases. The score differences are compatible with
transfer difficulty and changes in case mix. This comparison does not
isolate the effects of acquisition, population or label definitions.
The benchmark is evidence about the sampled images and is not a clinical
validation study.
