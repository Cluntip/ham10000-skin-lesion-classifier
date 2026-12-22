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

![Model B and Model C external scores](figures/bcn20000_external_comparison.png)

On the same 210 images, Model C's mean macro-F1 was 0.0052 lower
than Model B's. Model C's lowest mean recall was 8.89% for df.
The seed variation measures fine-tuning runs initialized from one Model B
checkpoint. See the [full results](results/bcn20000_external_metrics.json)
for confusion matrices, per-class scores and checkpoint fingerprints and the
[cohort audit](results/bcn20000_cohort_audit.json) for sampling counts and
the overlap check.

## Interpretation

This is an equal-class, histopathology-confirmed cohort. Its accuracy measures
performance in that cohort. The original HAM10000 split has a different class
distribution. The results support an academic comparison of the classifiers
under source shift rather than a clinical performance claim.
