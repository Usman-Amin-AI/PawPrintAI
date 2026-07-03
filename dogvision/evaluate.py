"""Evaluation utilities for DogVision pipeline."""
from typing import Tuple, List
import pandas as pd
import numpy as np
import tensorflow as tf


def evaluate_model(model: tf.keras.Model, val_dataset: tf.data.Dataset) -> Tuple[float, float]:
    """Run model.evaluate on the validation dataset and return (loss, accuracy)."""
    results = model.evaluate(val_dataset, verbose=1)
    if isinstance(results, list) and len(results) >= 2:
        return results[0], results[1]
    elif isinstance(results, (float, int)):
        return results, None
    else:
        return None, None


def predict_probabilities(model: tf.keras.Model, dataset: tf.data.Dataset) -> np.ndarray:
    """Return prediction probabilities for all samples in `dataset` (batched)."""
    preds = model.predict(dataset, verbose=1)
    return np.asarray(preds)


def accuracy_from_probs(pred_probs: np.ndarray, true_onehot: np.ndarray) -> float:
    """Compute accuracy given predicted probability vectors and true one-hot labels."""
    # For single-label accuracy (purebred correctness), compare argmaxes
    pred_idxs = np.argmax(pred_probs, axis=1)
    true_idxs = np.argmax(true_onehot, axis=1)
    single_label_acc = float((pred_idxs == true_idxs).mean())
    # For multi-label (if provided), compute micro-accuracy with threshold 0.5
    try:
        pred_multi = (pred_probs >= 0.5).astype(int)
        true_multi = true_onehot.astype(int)
        # micro accuracy: proportion of exact-match rows
        exact_matches = (pred_multi == true_multi).all(axis=1).mean()
        return {"single_label_acc": single_label_acc, "multi_label_exact_acc": float(exact_matches)}
    except Exception:
        return {"single_label_acc": single_label_acc}


def evaluate_clean_and_ood(model: tf.keras.Model, val_dataset: tf.data.Dataset, val_labels_onehot: np.ndarray,
                           ood_dataset: tf.data.Dataset, ood_labels_onehot: np.ndarray) -> dict:
    """Evaluate model on clean validation and OOD datasets and return metrics dict.

    `val_labels_onehot` and `ood_labels_onehot` should align with the order of samples in their datasets.
    """
    val_probs = predict_probabilities(model, val_dataset)
    ood_probs = predict_probabilities(model, ood_dataset)

    val_acc = accuracy_from_probs(val_probs, val_labels_onehot)
    ood_acc = accuracy_from_probs(ood_probs, ood_labels_onehot)

    return {"val_acc": val_acc, "ood_acc": ood_acc}


def build_submission_df(image_ids: List[str], probabilities: np.ndarray, class_names: List[str]) -> pd.DataFrame:
    """Build a DataFrame where each breed is a column and rows contain probabilities (Kaggle-style)."""
    df = pd.DataFrame(probabilities, columns=class_names)
    df.insert(0, "id", image_ids)
    return df
