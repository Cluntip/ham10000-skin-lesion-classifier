# models/

The **final** saved model and everything `src/predict.py` needs (owner: Evaluation & Deployment Engineer).

## Contents

| File | What it is | Written by |
|---|---|---|
| `final_model.keras` | Trained Keras model; input = output of `src.data.preprocess_image`, output = softmax over the 7 classes | `src.predict.save_artifacts` |
| `inference_config.json` | The full config the model was trained with (`data.image_size`, `data.classes`, ...). Inference passes it to `src.data.preprocess_image`, so preprocessing is identical to training | `src.predict.save_artifacts` |

Save the final model with:

```python
from src.predict import save_artifacts
save_artifacts(model, config)          # writes models/final_model.keras + models/inference_config.json
```

There are no separate scaler or encoder files: image preprocessing has no fitted parameters (resize + pixel scaling), and the class order is in the config. If the Data Engineer adds a fitted object later (for example per-channel mean / std computed on the training split), it is saved here too and loaded by `load_artifacts`.

## Large files

The final model (Model C, about 96 MB) is not committed; git ignores `*.keras` files here. Both files are attached to the `v1.0` GitHub release. Download them into this folder from the repository root:

```bash
URL=https://github.com/Cluntip/ham10000-skin-lesion-classifier/releases/download/v1.0
curl -L -o models/final_model.keras "$URL/final_model.keras"
curl -L -o models/inference_config.json "$URL/inference_config.json"
python -m src.predict path/to/image.jpg      # check that the model loads
```

To rebuild them from the checkpoints instead, see the export command in the main README (section 6).

## Model C checkpoints

A Model C .weights.h5 is a complete checkpoint. Use its resolved architecture
configuration with src.evaluate or src.predict --export-weights. The B
checkpoint is used for the initial fine-tuning step. The named C finalist
configurations and seed-specific artifacts are described in the
[Model Architect handoff](../report/model_architect_handoff.md).
