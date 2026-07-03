"""Data loading and preprocessing utilities for the DogVision pipeline."""
from typing import List, Tuple, Optional, Callable, Sequence
import os
import tensorflow as tf
import pandas as pd
import numpy as np

from . import augment

IMG_SIZE = 224
DEFAULT_BATCH = 32


def _parse_label_tokens(value) -> List[str]:
    if pd.isna(value):
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    for sep in [";", "|", ","]:
        if sep in str(value):
            return [x.strip() for x in str(value).split(sep) if x.strip()]
    return [str(value).strip()]


def load_labels_from_csv(csv_path: str, images_dir: str, class_order: Optional[Sequence[str]] = None) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Load filenames and one-hot labels from a CSV like the notebook's `labels.csv`.

    Supports single-label (one breed per row) or multi-label (multiple breeds separated by ',' ';' or '|').
    If `class_order` is provided, new classes are appended while preserving the given order.

    Returns (filepaths, label_matrix, unique_breeds)
    """
    df = pd.read_csv(csv_path)
    all_labels = []
    parsed = []
    for s in df["breed"]:
        toks = _parse_label_tokens(s)
        parsed.append(toks)
        all_labels.extend(toks)

    if class_order is None:
        unique_breeds = np.array(sorted(set(all_labels)))
    else:
        unique_breeds = list(class_order)
        for label in sorted(set(all_labels)):
            if label not in unique_breeds:
                unique_breeds.append(label)
        unique_breeds = np.array(unique_breeds)

    id_to_index = {b: i for i, b in enumerate(unique_breeds)}

    filepaths = [os.path.join(images_dir, f + ".jpg") for f in df["id"].astype(str).tolist()]
    label_matrix = np.zeros((len(parsed), len(unique_breeds)), dtype=np.float32)
    for i, toks in enumerate(parsed):
        for t in toks:
            if t in id_to_index:
                label_matrix[i, id_to_index[t]] = 1.0

    return filepaths, label_matrix, unique_breeds


def load_class_names_from_csv(csv_path: str) -> np.ndarray:
    """Return sorted unique class names from a labels CSV file."""
    df = pd.read_csv(csv_path)
    all_labels = []
    for s in df["breed"]:
        all_labels.extend(_parse_label_tokens(s))
    return np.array(sorted(set(all_labels)))


def process_image(image_path: str, img_size: int = IMG_SIZE) -> tf.Tensor:
    """Read an image file and return a float32 tensor resized to (img_size, img_size, 3)."""
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.convert_image_dtype(image, tf.float32)
    image = tf.image.resize(image, (img_size, img_size))
    return image


def create_data_batches(X: List[str], y: Optional[np.ndarray] = None, batch_size: int = DEFAULT_BATCH,
                        valid_data: bool = False, test_data: bool = False, shuffle: bool = True,
                        augment_fn: Optional[Callable[[tf.Tensor], tf.Tensor]] = None):
    """Create a tf.data.Dataset for training/validation/test.
    If `test_data` is True, `y` must be None and filenames are processed only.
    """
    if test_data:
        data = tf.data.Dataset.from_tensor_slices(tf.constant(X))
        data = data.map(lambda p: process_image(p), num_parallel_calls=tf.data.AUTOTUNE)
        return data.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    if y is None:
        raise ValueError("y (labels) must be provided for training/validation datasets")

    data = tf.data.Dataset.from_tensor_slices((tf.constant(X), tf.constant(y)))
    if shuffle and not valid_data:
        data = data.shuffle(buffer_size=len(X))

    def _map(path, label):
        img = process_image(path)
        if augment_fn is not None and not valid_data:
            img = augment_fn(img)
        return img, label

    data = data.map(_map, num_parallel_calls=tf.data.AUTOTUNE)
    if not valid_data and shuffle:
        data = data.repeat()
    data = data.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return data


def unbatch_dataset_to_numpy(dataset: tf.data.Dataset, unique_breeds: Optional[np.ndarray] = None):
    """Convert a batched (image,label) dataset into lists of images and label names (if `unique_breeds` provided)."""
    images = []
    labels = []
    for item in dataset.unbatch().as_numpy_iterator():
        if isinstance(item, tuple) and len(item) == 2:
            image, label = item
            images.append(image)
            if unique_breeds is not None:
                labels.append(unique_breeds[np.argmax(label)])
            else:
                labels.append(label)
        else:
            images.append(item)
    return images, labels
