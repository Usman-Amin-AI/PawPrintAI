"""Notebook-derived helpers for the DogVision pipeline.

This module preserves the high-level notebook workflow while exposing
reusable functions for image visualization, prediction, and submission creation.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from .data import create_data_batches, load_class_names_from_csv


def get_pred_label(prediction_probabilities: np.ndarray, class_names: np.ndarray) -> str:
    """Turn a prediction probability vector into a label string."""
    prediction_probabilities = np.asarray(prediction_probabilities).ravel()
    return class_names[np.argmax(prediction_probabilities)]


def _label_to_name(label: object, class_names: np.ndarray) -> str:
    if isinstance(label, np.ndarray) and label.ndim == 1:
        return class_names[np.argmax(label)]
    return str(label)


def show_images(images: Sequence[np.ndarray], labels: Sequence[object], class_names: np.ndarray, rows: int = 5, cols: int = 5) -> None:
    """Display a grid of images with titles from labels."""
    plt.figure(figsize=(cols * 2, rows * 2))
    label_names = [_label_to_name(label, class_names) for label in labels]
    for i in range(min(rows * cols, len(images))):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(images[i])
        plt.title(label_names[i])
        plt.axis("off")
    plt.tight_layout()
    plt.show()


def plot_pred(prediction_probabilities: np.ndarray, labels: Sequence[object], images: Sequence[np.ndarray], class_names: np.ndarray, n: int = 1) -> None:
    """Plot a single prediction image with predicted and true labels."""
    pred_prob = np.asarray(prediction_probabilities[n])
    true_label = _label_to_name(labels[n], class_names)
    pred_label = get_pred_label(pred_prob, class_names)

    plt.imshow(images[n])
    plt.xticks([])
    plt.yticks([])

    color = "green" if pred_label == true_label else "red"
    plt.title(f"{pred_label} {np.max(pred_prob) * 100:2.0f}% {true_label}", color=color)
    plt.show()


def plot_pred_conf(prediction_probabilities: np.ndarray, labels: Sequence[object], class_names: np.ndarray, n: int = 1) -> None:
    """Plot top prediction probabilities for a single sample."""
    pred_prob = np.asarray(prediction_probabilities[n])
    true_label = _label_to_name(labels[n], class_names)

    top_indexes = pred_prob.argsort()[-10:][::-1]
    top_values = pred_prob[top_indexes]
    top_labels = class_names[top_indexes]

    bars = plt.bar(range(len(top_labels)), top_values, color="grey")
    plt.xticks(range(len(top_labels)), top_labels, rotation="vertical")
    plt.ylabel("Probability")
    plt.title(f"Top 10 predictions (true: {true_label})")

    for idx, label in enumerate(top_labels):
        if label == true_label:
            bars[idx].set_color("green")
    plt.tight_layout()
    plt.show()


def plot_top_10_predictions(prediction_probabilities: np.ndarray, images: Sequence[np.ndarray], labels: Sequence[object], class_names: np.ndarray, n: int = 1) -> None:
    """Plot the top 10 predicted labels along with the sample image."""
    pred_prob = np.asarray(prediction_probabilities[n])
    true_label = _label_to_name(labels[n], class_names)

    top_indexes = pred_prob.argsort()[-10:][::-1]
    top_values = pred_prob[top_indexes]
    top_labels = class_names[top_indexes]

    fig, axes = plt.subplots(2, 5, figsize=(15, 8))
    fig.subplots_adjust(hspace=0.5, wspace=0.5)
    axes = axes.ravel()

    for i, (label, value) in enumerate(zip(top_labels, top_values)):
        axes[i].barh([0], [value], color="green" if label == true_label else "grey")
        axes[i].set_xlim(0, 1)
        axes[i].set_yticks([])
        axes[i].set_xticks([0.0, 0.5, 1.0])
        axes[i].set_title(f"{label}\n{value * 100:2.0f}%")

    plt.suptitle(f"Top 10 predictions (true label: {true_label})")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


def load_image_paths(image_dir: str, extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png")) -> List[str]:
    """Return sorted image file paths from a directory."""
    image_dir = os.path.expanduser(image_dir)
    return sorted(
        str(path)
        for path in Path(image_dir).iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    )


def make_predictions(model: tf.keras.Model, image_paths: Sequence[str], batch_size: int = 32) -> np.ndarray:
    """Create a test dataset from file paths and return predictions."""
    dataset = create_data_batches(list(image_paths), batch_size=batch_size, test_data=True)
    return model.predict(dataset, verbose=1)


def build_submission_dataframe(predictions: np.ndarray, image_paths: Sequence[str], class_names: np.ndarray) -> pd.DataFrame:
    """Build a Kaggle-style submission DataFrame from predictions."""
    ids = [Path(path).stem for path in image_paths]
    df = pd.DataFrame(predictions, columns=class_names)
    df.insert(0, "id", ids)
    return df


def save_submission_csv(df: pd.DataFrame, csv_path: str) -> None:
    """Save a submission DataFrame as CSV."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)


def load_class_names(labels_csv: str) -> np.ndarray:
    """Load class names from a labels CSV file."""
    return load_class_names_from_csv(labels_csv)


def load_model(model_path: str) -> tf.keras.Model:
    """Load a saved Keras model and register TF Hub objects if available."""
    custom_objects = {}
    try:
        import tensorflow_hub as hub
        custom_objects["KerasLayer"] = hub.KerasLayer
    except Exception:
        pass
    return tf.keras.models.load_model(model_path, custom_objects=custom_objects)
