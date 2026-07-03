import os
import tempfile
import unittest

import numpy as np
import tensorflow as tf

from dogvision import incremental


class TestIncrementalFineTune(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base_dir = self.tmpdir.name
        self.original_images_dir = os.path.join(self.base_dir, "original_images")
        self.incremental_images_dir = os.path.join(self.base_dir, "incremental_images")
        os.makedirs(self.original_images_dir, exist_ok=True)
        os.makedirs(self.incremental_images_dir, exist_ok=True)

        self.original_labels_csv = os.path.join(self.base_dir, "original_labels.csv")
        self.incremental_labels_csv = os.path.join(self.base_dir, "incremental_labels.csv")
        self.base_model_path = os.path.join(self.base_dir, "base_model.h5")
        self.output_dir = os.path.join(self.base_dir, "models")
        os.makedirs(self.output_dir, exist_ok=True)

        # create dummy images and labels
        self._create_sample_image(os.path.join(self.original_images_dir, "img1.jpg"), color=(255, 0, 0))
        self._create_sample_image(os.path.join(self.original_images_dir, "img2.jpg"), color=(0, 255, 0))
        self._create_sample_image(os.path.join(self.incremental_images_dir, "img3.jpg"), color=(0, 0, 255))

        with open(self.original_labels_csv, "w", encoding="utf-8") as f:
            f.write("id,breed\n")
            f.write("img1,breed_a\n")
            f.write("img2,breed_b\n")

        with open(self.incremental_labels_csv, "w", encoding="utf-8") as f:
            f.write("id,breed\n")
            f.write("img3,breed_c\n")

        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(224, 224, 3)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(2, activation="softmax"),
        ])
        model.save(self.base_model_path)

    def tearDown(self):
        self.tmpdir.cleanup()

    @staticmethod
    def _create_sample_image(path: str, color=(0, 0, 0)):
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        image[:, :] = color
        tf.io.write_file(path, tf.io.encode_jpeg(tf.convert_to_tensor(image, dtype=tf.uint8)))

    def test_incremental_head_only_accepts_update(self):
        _, result = incremental.incremental_fine_tune(
            base_model_path=self.base_model_path,
            original_labels_csv=self.original_labels_csv,
            original_images_dir=self.original_images_dir,
            incremental_labels_csv=self.incremental_labels_csv,
            incremental_images_dir=self.incremental_images_dir,
            output_dir=self.output_dir,
            head_only=True,
            epochs=1,
            batch_size=1,
            regression_threshold=1.0,
            validation_split=0.5,
        )

        self.assertTrue(result.get("accepted"), msg=f"Incremental update was rejected: {result.get('rejected_reason')}")
        self.assertIn("saved_path", result)
        self.assertTrue(os.path.exists(result["saved_path"]))


if __name__ == "__main__":
    unittest.main()
