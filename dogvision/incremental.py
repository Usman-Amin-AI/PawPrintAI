"""Incremental learning workflow for DogVision.

This module provides a fine-tuning path for newly labeled images or corrected
labels while minimizing catastrophic forgetting on the original breed set.
"""

from __future__ import annotations

import argparse
import os
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import tensorflow as tf

from . import augment, data, evaluate


def _freeze_backbone(model: tf.keras.Model) -> None:
    for layer in model.layers:
        if not isinstance(layer, tf.keras.layers.Dense):
            layer.trainable = False


def _unfreeze_backbone_partial(model: tf.keras.Model, trainable_layers: int = 10) -> None:
    # Unfreeze only the last `trainable_layers` layers of the backbone
    layers = [l for l in model.layers if hasattr(l, "trainable")]
    for layer in layers[:-trainable_layers]:
        layer.trainable = False
    for layer in layers[-trainable_layers:]:
        layer.trainable = True


def _clone_head(model: tf.keras.Model, output_units: int, activation: str) -> tf.keras.Model:
    inputs = model.inputs if hasattr(model, "inputs") else model.input
    if len(model.layers) < 2:
        raise ValueError("Model must contain at least two layers to clone the head")
    penultimate_output = model.layers[-2].output
    new_outputs = tf.keras.layers.Dense(output_units, activation=activation, name="incremental_head")(penultimate_output)
    return tf.keras.Model(inputs=inputs, outputs=new_outputs)


def _extract_single_label_accuracy(acc):
    if isinstance(acc, dict):
        return float(acc.get("single_label_acc", 0.0))
    return float(acc)


def _compile_model(model: tf.keras.Model, multi_label: bool) -> None:
    if multi_label:
        loss = tf.keras.losses.BinaryCrossentropy(from_logits=False)
        metrics = [tf.keras.metrics.BinaryAccuracy(name="binary_accuracy"), tf.keras.metrics.AUC(name="auc")]
    else:
        loss = tf.keras.losses.CategoricalCrossentropy(from_logits=False)
        metrics = ["accuracy"]
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4), loss=loss, metrics=metrics)


def incremental_fine_tune(
    base_model_path: str,
    original_labels_csv: str,
    original_images_dir: str,
    incremental_labels_csv: str,
    incremental_images_dir: str,
    output_dir: str = "./models",
    head_only: bool = True,
    partial_backbone_steps: int = 0,
    partial_backbone_lr: float = 1e-5,
    batch_size: int = 16,
    epochs: int = 5,
    regression_threshold: float = 0.01,
    validation_split: float = 0.2,
    augment_fn: Optional[Callable[[tf.Tensor], tf.Tensor]] = None,
    new_class_names: Optional[Sequence[str]] = None,
) -> Tuple[tf.keras.Model, dict]:
    os.makedirs(output_dir, exist_ok=True)

    # Load original data and preserve the original class ordering
    orig_paths, orig_labels, orig_classes = data.load_labels_from_csv(original_labels_csv, original_images_dir)
    inc_paths, inc_labels, inc_classes = data.load_labels_from_csv(incremental_labels_csv, incremental_images_dir, class_order=orig_classes)

    combined_classes = list(orig_classes) + [c for c in inc_classes if c not in orig_classes]
    new_class_names = np.array(combined_classes)

    if len(new_class_names) != inc_labels.shape[1]:
        raise ValueError("Class ordering mismatch after loading incremental labels")

    if orig_labels.shape[1] != len(new_class_names):
        extra_cols = len(new_class_names) - orig_labels.shape[1]
        if extra_cols < 0:
            raise ValueError("Original labels contain more classes than the combined class set")
        orig_labels = np.pad(orig_labels, ((0, 0), (0, extra_cols)), mode="constant", constant_values=0.0)

    # build evaluation datasets for original and incremental data
    orig_split = int(len(orig_paths) * (1 - validation_split))
    orig_train_paths, orig_val_paths = orig_paths[:orig_split], orig_paths[orig_split:]
    orig_train_labels, orig_val_labels = orig_labels[:orig_split], orig_labels[orig_split:]

    inc_split = int(len(inc_paths) * (1 - validation_split))
    inc_train_paths, inc_val_paths = inc_paths[:inc_split], inc_paths[inc_split:]
    inc_train_labels, inc_val_labels = inc_labels[:inc_split], inc_labels[inc_split:]

    train_paths = orig_train_paths + inc_train_paths
    train_labels = np.vstack([orig_train_labels, inc_train_labels])

    val_paths = orig_val_paths + inc_val_paths
    val_labels = np.vstack([orig_val_labels, inc_val_labels])

    multi_label_mode = (train_labels.sum(axis=1) > 1).any()

    # Load the base model
    base_model = tf.keras.models.load_model(base_model_path, compile=False)
    output_units = len(new_class_names)
    activation = "sigmoid" if multi_label_mode else "softmax"

    if base_model.output_shape[-1] != output_units:
        if head_only or partial_backbone_steps > 0:
            model_to_train = _clone_head(base_model, output_units=output_units, activation=activation)
        else:
            raise ValueError("Cannot resize final layer without head-only or partial fine-tune mode")
    else:
        model_to_train = base_model

    if head_only:
        _freeze_backbone(model_to_train)
    elif partial_backbone_steps > 0:
        _freeze_backbone(model_to_train)
        _unfreeze_backbone_partial(model_to_train, trainable_layers=partial_backbone_steps)
    else:
        for layer in model_to_train.layers:
            layer.trainable = True

    _compile_model(model_to_train, multi_label=multi_label_mode)

    if augment_fn is None:
        augment_fn = augment.get_augmentation_layer()
    train_ds = data.create_data_batches(train_paths, train_labels, batch_size=batch_size, augment_fn=augment_fn, shuffle=True)
    val_ds = data.create_data_batches(val_paths, val_labels, batch_size=batch_size, valid_data=True, shuffle=False)

    orig_val_ds = data.create_data_batches(orig_val_paths, orig_val_labels, batch_size=batch_size, valid_data=True, shuffle=False)
    inc_val_ds = data.create_data_batches(inc_val_paths, inc_val_labels, batch_size=batch_size, valid_data=True, shuffle=False)

    # save baseline scores
    baseline_orig_probs = evaluate.predict_probabilities(model_to_train, orig_val_ds)
    baseline_inc_probs = evaluate.predict_probabilities(model_to_train, inc_val_ds)
    baseline_orig_acc = evaluate.accuracy_from_probs(baseline_orig_probs, orig_val_labels)
    baseline_inc_acc = evaluate.accuracy_from_probs(baseline_inc_probs, inc_val_labels)

    history = model_to_train.fit(
        train_ds,
        epochs=epochs,
        validation_data=val_ds,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=2, restore_best_weights=True)],
    )

    # evaluate after fine-tuning
    after_orig_probs = evaluate.predict_probabilities(model_to_train, orig_val_ds)
    after_inc_probs = evaluate.predict_probabilities(model_to_train, inc_val_ds)
    after_orig_acc = evaluate.accuracy_from_probs(after_orig_probs, orig_val_labels)
    after_inc_acc = evaluate.accuracy_from_probs(after_inc_probs, inc_val_labels)

    result = {
        "baseline_original_accuracy": baseline_orig_acc,
        "baseline_incremental_accuracy": baseline_inc_acc,
        "after_original_accuracy": after_orig_acc,
        "after_incremental_accuracy": after_inc_acc,
        "regression_threshold": regression_threshold,
        "accepted": False,
    }

    baseline_orig_val = _extract_single_label_accuracy(baseline_orig_acc)
    after_orig_val = _extract_single_label_accuracy(after_orig_acc)
    baseline_inc_val = _extract_single_label_accuracy(baseline_inc_acc)
    after_inc_val = _extract_single_label_accuracy(after_inc_acc)

    orig_drop = baseline_orig_val - after_orig_val
    combined_before = (baseline_orig_val * len(orig_val_labels) + baseline_inc_val * len(inc_val_labels)) / max(1, len(orig_val_labels) + len(inc_val_labels))
    combined_after = (after_orig_val * len(orig_val_labels) + after_inc_val * len(inc_val_labels)) / max(1, len(orig_val_labels) + len(inc_val_labels))
    combined_drop = combined_before - combined_after

    result["original_drop"] = float(orig_drop)
    result["combined_drop"] = float(combined_drop)

    if orig_drop <= regression_threshold and combined_drop <= regression_threshold:
        save_path = os.path.join(output_dir, f"incremental-{os.path.basename(base_model_path)}")
        model_to_train.save(save_path)
        result["accepted"] = True
        result["saved_path"] = save_path
    else:
        reasons = []
        if orig_drop > regression_threshold:
            reasons.append(f"original accuracy regressed by {orig_drop:.4f}")
        if combined_drop > regression_threshold:
            reasons.append(f"combined accuracy regressed by {combined_drop:.4f}")
        result["rejected_reason"] = "; ".join(reasons) + f" above threshold {regression_threshold:.4f}."

    return model_to_train, result


def cli():
    parser = argparse.ArgumentParser(description="Incrementally fine-tune DogVision models")
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--original_labels_csv", required=True)
    parser.add_argument("--original_images_dir", required=True)
    parser.add_argument("--incremental_labels_csv", required=True)
    parser.add_argument("--incremental_images_dir", required=True)
    parser.add_argument("--output_dir", default="./models")
    parser.add_argument("--head_only", action="store_true")
    parser.add_argument("--partial_backbone_steps", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--regression_threshold", type=float, default=0.01)
    parser.add_argument("--validation_split", type=float, default=0.2)
    args = parser.parse_args()

    _, result = incremental_fine_tune(
        base_model_path=args.base_model,
        original_labels_csv=args.original_labels_csv,
        original_images_dir=args.original_images_dir,
        incremental_labels_csv=args.incremental_labels_csv,
        incremental_images_dir=args.incremental_images_dir,
        output_dir=args.output_dir,
        head_only=args.head_only,
        partial_backbone_steps=args.partial_backbone_steps,
        epochs=args.epochs,
        batch_size=args.batch_size,
        regression_threshold=args.regression_threshold,
        validation_split=args.validation_split,
        augment_fn=None,
    )

    print("Incremental fine-tuning result:")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    cli()
