"""Training script for DogVision pipeline. Provides a programmatic train() entrypoint and CLI."""
import os
from typing import Optional
import argparse
import math
import datetime

import tensorflow as tf
import numpy as np
from . import data, model, augment

try:
    import mlflow
    _HAS_MLFLOW = True
except Exception:
    _HAS_MLFLOW = False


class MLFlowLoggerCallback(tf.keras.callbacks.Callback):
    def __init__(self, run_name: str = None):
        super().__init__()
        self.run_name = run_name
        self.run = None

    def on_train_begin(self, logs=None):
        if _HAS_MLFLOW:
            self.run = mlflow.start_run(run_name=self.run_name)
            # log params will be handled externally

    def on_epoch_end(self, epoch, logs=None):
        if _HAS_MLFLOW and logs:
            for k, v in logs.items():
                try:
                    mlflow.log_metric(k, float(v), step=epoch)
                except Exception:
                    pass

    def on_train_end(self, logs=None):
        if _HAS_MLFLOW and self.run is not None:
            mlflow.end_run()


def train(
    labels_csv: str,
    images_dir: str,
    output_dir: str = "./models",
    model_url: Optional[str] = "https://tfhub.dev/google/imagenet/mobilenet_v2_130_224/classification/4",
    num_images: Optional[int] = None,
    batch_size: int = 32,
    epochs: int = 10,
    val_split: float = 0.2,
    use_mlflow: bool = True,
):
    os.makedirs(output_dir, exist_ok=True)
    X, y, unique_breeds = data.load_labels_from_csv(labels_csv, images_dir)
    if num_images:
        X = X[:num_images]
        y = y[:num_images]

    # Train / val split
    split = int(len(X) * (1 - val_split))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # augmentation function for training
    aug_fn = augment.get_augmentation_layer(img_size=224)
    train_ds = data.create_data_batches(X_train, y_train, batch_size=batch_size, augment_fn=aug_fn)
    val_ds = data.create_data_batches(X_val, y_val, batch_size=batch_size, valid_data=True, shuffle=False)

    # create model supporting multi-label if any samples have multiple positive labels
    multi_label_mode = (y.sum(axis=1) > 1).any()
    model_obj = model.create_model(output_shape=len(unique_breeds), model_url=model_url, multi_label=multi_label_mode)

    # Callbacks
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    ckpt_path = os.path.join(output_dir, f"best-{timestamp}.h5")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_accuracy", save_best_only=True, save_weights_only=False),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
    ]

    if _HAS_MLFLOW and use_mlflow:
        callbacks.append(MLFlowLoggerCallback(run_name=f"dogvision-{timestamp}"))
        mlflow.log_param("model_url", model_url)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("multi_label_mode", bool(multi_label_mode))

    steps_per_epoch = max(1, math.ceil(len(X_train) / batch_size))
    validation_steps = max(1, math.ceil(len(X_val) / batch_size))

    history = model_obj.fit(
        train_ds,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_ds,
        validation_steps=validation_steps,
        callbacks=callbacks,
    )

    # Save final model
    final_path = os.path.join(output_dir, f"final-{timestamp}.h5")
    model_obj.save(final_path)
    # Optionally build a synthetic OOD set from validation images to measure robustness
    ood_results = None
    try:
        ood_dir = os.path.join(output_dir, "ood_samples")
        ood_paths, ood_labels = augment.build_synthetic_ood(X_val, list(y_val), out_dir=ood_dir, n_samples=min(200, len(X_val)))
        ood_ds = data.create_data_batches(ood_paths, np.array(ood_labels), batch_size=batch_size, valid_data=True, shuffle=False)
        # evaluate
        val_loss, val_acc = model_obj.evaluate(val_ds, verbose=1)
        ood_loss, ood_acc = model_obj.evaluate(ood_ds, verbose=1)
        ood_results = {"val_loss": float(val_loss), "val_acc": float(val_acc), "ood_loss": float(ood_loss), "ood_acc": float(ood_acc), "multi_label_mode": bool(multi_label_mode)}
        if _HAS_MLFLOW and use_mlflow:
            mlflow.log_metrics(ood_results)
    except Exception as e:
        print("Warning: failed to build/evaluate OOD set:", e)

    return model_obj, history, unique_breeds, ood_results


def cli():
    parser = argparse.ArgumentParser(description="Train DogVision model")
    parser.add_argument("--labels_csv", required=True)
    parser.add_argument("--images_dir", required=True)
    parser.add_argument("--output_dir", default="./models")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_images", type=int, default=None)
    args = parser.parse_args()
    train(args.labels_csv, args.images_dir, output_dir=args.output_dir, epochs=args.epochs, batch_size=args.batch_size, num_images=args.num_images)


if __name__ == "__main__":
    cli()
