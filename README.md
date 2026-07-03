# DogVision

DogVision is a polished Python package for dog-breed classification, deployment, and incremental model updates. It provides a clean machine learning workflow from data preparation and training to export, evaluation, and production inference.

---

## 🚀 What DogVision Offers

- **Modular training pipeline** with TF Hub backbone support
- **Incremental fine-tuning** for new breeds and corrected labels
- **Export tools** for TFLite and ONNX runtimes
- **Robust evaluation utilities** for original breed retention and OOD testing
- **FastAPI inference service** for serving predictions

---

## 📁 Package Structure

- `dogvision/data.py` — label CSV parsing, tf.data dataset creation, and preprocessing
- `dogvision/model.py` — model construction with TF Hub and Keras backbone support
- `dogvision/train.py` — training CLI and model training workflow
- `dogvision/incremental.py` — incremental learning workflow with regression gating
- `dogvision/export.py` — TFLite/ONNX export and benchmarking helpers
- `dogvision/evaluate.py` — accuracy and probability-based evaluation utilities
- `dogvision/augment.py` — augmentation and synthetic OOD generation
- `dogvision/api.py` — FastAPI inference server with model fallback
- `dogvision/notebook.py` — notebook-derived helpers for visualization and submission

---

## 🔧 Setup

Install dependencies from `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

> Recommended: use a virtual environment (`venv`, `conda`, or similar).

---

## ⚡ Quick Start

1. Prepare your data:
   - `labels.csv` with columns `id` and `breed`
   - one image file per row in a directory such as `data/train`

2. Use the project directory structure:

```text
data/
  labels.csv
  train/
    abc123.jpg
    def456.jpg
    ...
models/
``` 

3. Train the first model:

```bash
python -m dogvision.train \
  --labels_csv data/labels.csv \
  --images_dir data/train \
  --output_dir models \
  --epochs 10 \
  --batch_size 32
```

---

## 🧠 Training

Train a new model using labeled dog images:

```bash
python -m dogvision.train \
  --labels_csv path/to/labels.csv \
  --images_dir path/to/train/images \
  --output_dir models \
  --epochs 10 \
  --batch_size 32
```

The training pipeline saves Keras model artifacts in `models/` and supports optional MLflow logging when installed.

---

## ⚡ Inference

Run the FastAPI service locally:

```bash
python -m dogvision.api
```

Send a multipart POST request to `/predict` with an image file to get breed scores.

---

## 🔁 Incremental Learning

Update the model incrementally with new or corrected labels while guarding against catastrophic forgetting:

```bash
python -m dogvision.incremental \
  --base_model models/final-model.h5 \
  --original_labels_csv data/original_labels.csv \
  --original_images_dir data/original_images \
  --incremental_labels_csv data/new_labels.csv \
  --incremental_images_dir data/new_images \
  --output_dir models \
  --head_only \
  --epochs 5 \
  --regression_threshold 0.01
```

This workflow evaluates both original and incremental validation sets and only saves the updated model if original breed accuracy remains within the tolerated regression threshold.

---

## 🧪 Evaluation

Core evaluation capabilities include:

- clean validation accuracy
- original vs incremental performance comparison
- multi-label accuracy support
- out-of-distribution robustness tests

---

## 💡 Notes

- The dataset should include a `labels.csv` file with `id` and `breed` columns.
- Use `models/` to store saved Keras, TFLite, and ONNX artifacts.
- `dogvision/notebook.py` retains the helper logic for visualization and submission generation.

---

## 🤝 Contribution

Contributions are welcome. Improve the pipeline by adding tests, enhancing evaluation, or expanding deployment support.
