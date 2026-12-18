# 7. Deployment: inference pipeline and demo *(draft, Youssef)*

> Draft for report section 7. Values marked **⟨TBD⟩** are filled in from `python -m src.run_evaluation test` once the final model is frozen. Every number must match the repository.

## 7.1 Saved artefacts

`src.train --save-weights` stores only the weights of a run. A deployable model must be one self-contained file, so the chosen checkpoint is converted once:

```bash
python -m src.predict --export-weights experiments/checkpoints/<final>.weights.h5 --config configs/<final>.yaml
```

This rebuilds the architecture with `models.build_model(config)`, loads the weights and writes two files into `models/` (Table 7.1):

**Table 7.1. Deployment artefacts.**

| File | Content | Why it is needed |
|---|---|---|
| `final_model.keras` | Architecture + weights, including the ResNet-50 pixel preprocessing (a `Rescaling` layer inside the model) | Loads with `keras.models.load_model` in a fresh process, with no Python code from training |
| `inference_config.json` | The training configuration: image size, class order, model name | Gives inference the same resize and the same label order as training |

The images need no fitted preprocessing object (scaler or encoder). The pixel scaling is fixed and lives in `src/data.py:load_image`. Training and inference both call that function, so the preprocessing exists in one place only. A round-trip check (`python -m src.run_evaluation val`, step 5) evaluates the exported file on the validation split and asserts the same macro-F1 as the original weights.

For a ResNet-50 model the file is about 96 MB (96.1 MB measured for Model B), close to GitHub's 100 MB file limit. It is therefore attached to the `v1.0` release and not committed to git (`.gitignore` excludes `models/**/*.keras`).

## 7.2 Single entry point

`src/predict.py` takes a raw image file and returns the prediction:

```bash
python -m src.predict lesion.jpg            # class, confidence, top-3, malignant probability
python -m src.predict lesion.jpg --json     # all 7 probabilities as JSON
```

Steps:
1. Read the JPEG/PNG and resize it to 224×224 in [0, 1] with `data.load_image`, the same function used in training.
2. Run one forward pass.
3. Return the class with the highest probability, its confidence, all 7 probabilities, and the **total malignant probability** P(akiec) + P(bcc) + P(mel). The last value answers the user's real question, "should this lesion be referred?".

**Speed-up.** A plain Keras call `model(x)` re-enters eager mode on every request. `predict.py` compiles the forward pass once with `tf.function` and a fixed input signature `(1, 224, 224, 3)`, so the graph is traced only once (a unit test checks this). On a Colab T4 this reduced the time per image from 414.8 ± 186.5 ms to 32.8 ± 9.7 ms, about 12× faster (measured with an untrained ResNet-50 of the final size, 26 Nov 2026). Loading the model and tracing the graph take a few seconds, so the demo calls `warm_up()` at start-up and the first user does not wait.

## 7.3 Measurements

Measured with `python -m src.predict <image> --benchmark 50`: 5 warm-up runs, then 50 timed runs. The time covers reading and preprocessing the JPEG, not only the network.

**Table 7.2. Inference time per image and model size of the final model.**

| Device | Time per image (mean ± std) | Model size on disk |
|---|---:|---:|
| Colab T4 GPU | ⟨TBD⟩ ms | ⟨TBD⟩ MB |
| Colab CPU (`CUDA_VISIBLE_DEVICES=-1`) | ⟨TBD⟩ ms | (same file) |

**Provisional measurement, Model B** (the best model on validation so far, exported as `.keras`). Notebook 04, Colab T4, 17 Dec 2026:

| Device | Time per image (mean ± std) | Median | Runs | Model size on disk |
|---|---:|---:|---:|---:|
| Colab T4 GPU | 18.3 ± 1.7 ms | 17.7 ms | 50 | 96.1 MB |
| Colab CPU (`CUDA_VISIBLE_DEVICES=-1`) | 141.5 ± 9.6 ms | 138.3 ms | 20 | (same file) |

The demo's start-up warm-up (loading the model and tracing the graph) took 11.8 s. Both latencies are well under a second, so the model is fast enough for an interactive demo even without a GPU. Table 7.2 is filled from `python -m src.run_evaluation test` with the final model.

**Provisional measurement, Model C** (the best model on validation since 18 Dec, exported to `models/candidate` by `python -m src.run_evaluation val`). Laptop, 18 Dec 2026: RTX 3050 Ti Laptop GPU (4 GB) and Ryzen 7 4800H, under WSL2 Ubuntu 24.04:

| Device | Time per image (mean ± std) | Median | Runs | Model size on disk |
|---|---:|---:|---:|---:|
| RTX 3050 Ti laptop GPU | 32.9 ± 12.1 ms | 31.2 ms | 50 | 96.1 MB |
| Ryzen 7 4800H CPU, 16 threads (`CUDA_VISIBLE_DEVICES=-1`) | 77.7 ± 1.3 ms | 77.6 ms | 20 | (same file) |

- The round trip passed: the exported file gives macro-F1 0.5743 on validation, the same as the checkpoint.
- Model C has the same architecture and size as Model B (only more layers are trainable in training), so its inference cost is the same. The B and C rows differ because the hardware differs, not the model: the laptop GPU is slower than a T4, and the 8-core laptop CPU is faster than Colab's 2-core CPU.
- Table 7.2 is measured on one machine with the final model, so the final numbers are comparable.

## 7.4 Demo

`app/app.py` is a Gradio app built on the same `predict_array` function:

```bash
pip install -r app/requirements.txt
python app/app.py                 # http://127.0.0.1:7860
python app/app.py --share         # temporary public link (e.g. from Colab)
```

It shows:
- the top-3 classes;
- a **low-confidence warning** when the top probability is below 0.50;
- the total malignant probability, with a **referral note** when it is at least 0.30;
- the inference time;
- the disclaimer that this is a course project, not a medical device.

The example images include a correctly classified melanoma and a **known failure case**: the final model's most confident mistake from the error analysis (section 6). The demo can therefore show where the model fails as well as where it works.

*Figure 7.1: the demo on two validation images, which the model did not see in training (`report/figures/demo_melanoma_correct.jpg`, `report/figures/demo_known_failure_case.jpg`).*
- **Left:** a melanoma, correctly predicted as `mel` (93.8%) and referred to a specialist.
- **Right:** the known failure case, an `akiec` predicted as `bcc` with 99.3% confidence. The class is wrong, but the total malignant probability is 99.8%, so the referral decision is still right. That is why the demo shows the malignant probability next to the class.
- Provisional: these screenshots show Model B. Model C is now the best validation model; the screenshots are replaced with the final model's once it is frozen.

## 7.5 Limitations of the deployment

- The model was trained on dermatoscopic images from two sites. A phone photo or an image from another dermatoscope is outside that distribution, and the confidence shown does not warn about it.
- The probabilities are not calibrated, so "70 %" is a score, not a clinical probability.
- The 0.30 referral threshold is a design choice for the demo. It was not validated clinically.
