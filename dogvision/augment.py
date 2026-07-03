"""Augmentation utilities for DogVision pipeline.

Provides a configurable augmentation function suitable for tf.data pipelines
and a helper to create a synthetic OOD set by applying strong corruptions to
a subset of validation images (keeps labels).
"""
from typing import Callable, List, Tuple
import os
import random
import numpy as np
import tensorflow as tf


def get_augmentation_layer(img_size: int = 224) -> Callable[[tf.Tensor], tf.Tensor]:
    """Return a callable that applies random augmentations to an image tensor.

    Augmentations include random flip, random rotation (small), random crop/resize,
    color jitter (brightness/contrast/saturation/hue), blur (avg pooling),
    occlusion (random rectangle), and JPEG compression simulation.
    """
    rand = tf.random.uniform

    def augment(image: tf.Tensor) -> tf.Tensor:
        # image: float32 in [0,1], shape (H,W,3)
        # Random flip
        image = tf.image.random_flip_left_right(image)

        # Random rotation by 0/90/180/270 degrees
        k = tf.random.uniform([], 0, 4, dtype=tf.int32)
        image = tf.image.rot90(image, k)

        # Random crop then resize back
        crop_frac = rand([], 0.8, 1.0)
        orig_shape = tf.shape(image)[:2]
        crop_size = tf.cast(tf.cast(orig_shape, tf.float32) * crop_frac, tf.int32)
        # ensure crop size >=1
        crop_size = tf.maximum(crop_size, 1)
        image = tf.image.random_crop(image, size=[crop_size[0], crop_size[1], 3])
        image = tf.image.resize(image, (img_size, img_size))

        # Color jitter
        image = tf.image.random_brightness(image, max_delta=0.2)
        image = tf.image.random_contrast(image, lower=0.7, upper=1.3)
        image = tf.image.random_saturation(image, lower=0.6, upper=1.4)
        image = tf.image.random_hue(image, max_delta=0.08)

        # Simulate blur by average pooling with some probability
        if tf.random.uniform([]) < 0.3:
            # expand dims to 4D for pooling
            img4 = tf.expand_dims(image, 0)
            img4 = tf.nn.avg_pool(img4, ksize=[1, 2, 2, 1], strides=[1, 1, 1, 1], padding="SAME")
            image = tf.squeeze(img4, 0)

        # Simulate occlusion with a random rectangle
        if tf.random.uniform([]) < 0.25:
            h = img_size
            w = img_size
            occ_h = tf.cast(tf.random.uniform([], 0.1, 0.4) * tf.cast(h, tf.float32), tf.int32)
            occ_w = tf.cast(tf.random.uniform([], 0.1, 0.4) * tf.cast(w, tf.float32), tf.int32)
            y0 = tf.random.uniform([], 0, h - occ_h + 1, dtype=tf.int32)
            x0 = tf.random.uniform([], 0, w - occ_w + 1, dtype=tf.int32)
            mask = tf.ones_like(image)
            occlusion = tf.zeros([occ_h, occ_w, 3], dtype=image.dtype)
            mask = tf.tensor_scatter_nd_update(mask, indices=[[y0, x0, 0]], updates=[0.0]) if False else mask
            # simpler: use slicing assignment via concatenation
            top = image[:y0, :, :]
            middle = image[y0:y0+occ_h, :, :]
            bottom = image[y0+occ_h:, :, :]
            middle = tf.concat([middle[:, :x0, :], tf.zeros([occ_h, occ_w, 3], dtype=image.dtype), middle[:, x0+occ_w:, :]], axis=1)
            image = tf.concat([top, middle, bottom], axis=0)

        # JPEG compression simulation with lower quality
        if tf.random.uniform([]) < 0.3:
            img_uint8 = tf.image.convert_image_dtype(image, tf.uint8)
            jpg = tf.io.encode_jpeg(img_uint8, format="rgb", quality=50)
            image = tf.image.decode_jpeg(jpg, channels=3)
            image = tf.image.convert_image_dtype(image, tf.float32)

        # Clip to valid range
        image = tf.clip_by_value(image, 0.0, 1.0)
        return image

    return augment


def build_synthetic_ood(X_val: List[str], y_val: List, out_dir: str, n_samples: int = 200, img_size: int = 224):
    """Construct an OOD set by sampling `n_samples` from X_val, applying strong corruptions,
    and saving into `out_dir`. Returns (ood_filepaths, ood_labels).
    Labels are preserved from the original samples so accuracy can be measured.
    """
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(42)
    indices = list(range(len(X_val)))
    rng.shuffle(indices)
    indices = indices[:n_samples]
    augment_fn = get_augmentation_layer(img_size=img_size)
    ood_paths = []
    ood_labels = []
    for i, idx in enumerate(indices):
        src = X_val[idx]
        label = y_val[idx]
        # read and process via TF to ensure same pipeline
        img = tf.io.read_file(src)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.convert_image_dtype(img, tf.float32)
        img = tf.image.resize(img, (img_size, img_size))
        img = augment_fn(img)
        # convert to uint8 and save
        out_path = os.path.join(out_dir, f"ood_{i}_{os.path.basename(src)}")
        buf = tf.image.encode_jpeg(tf.image.convert_image_dtype(img, tf.uint8), quality=70)
        tf.io.write_file(out_path, buf)
        ood_paths.append(out_path)
        ood_labels.append(label)
    return ood_paths, ood_labels
