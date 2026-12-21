# configs/

One YAML file per experiment configuration.

- `base.yaml` is the **reference configuration**. Every tuning study and ablation starts from it.
- An experiment file starts with `extends: base.yaml` and overrides **only** the keys it studies (see `example_lr_1e-4.yaml`). Nested keys are merged, so you never copy the whole base file.
- Experiment configurations inherit `data.split` from `base.yaml`. Keep those settings fixed across comparable runs. Use `--seed` to vary `experiment.seed` while preserving the train, validation, and test assignments.
- For quick one-off changes, use the command line instead of a new file:
  `python -m src.train --config configs/base.yaml --set train.batch_size=64`
- Loading and merging are done by `src/config.py` (`load_config`).

Naming convention: `<study>_<value>.yaml`, e.g. `lr_1e-3.yaml`, `bs_64.yaml`, `opt_sgd.yaml`, `abl_no_dropout.yaml`.

## ResNet-50 configurations

- [Frozen Model B](resnet50_frozen.yaml) uses a trainable seven-class head.
- [Model C reference](resnet50_finetune.yaml) fine-tunes the last residual block.
- [Batch 16](resnet50_finetune_batch_16.yaml) and [Batch 64](resnet50_finetune_batch_64.yaml)
  reproduce the finalists with class-weight power 0.5, Adam at 0.00001 and
  Dropout 0.30.

Training C requires the cached-reference B weights passed as
model.frozen_weights. Evaluation and export use the complete C checkpoint.
The [Model Architect handoff](../report/model_architect_handoff.md) identifies
the initialization run and summarizes the seed checks.
