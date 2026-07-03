"""Model definition utilities for DogVision pipeline."""
from typing import Optional, Tuple
import tensorflow as tf
try:
    import tensorflow_hub as hub
    _HAS_HUB = True
except Exception:
    _HAS_HUB = False


def create_model(input_shape: Tuple[int, int, int] = (224, 224, 3), output_shape: int = 120,
                 model_url: Optional[str] = None, trainable_backbone: bool = False,
                 multi_label: bool = False) -> tf.keras.Model:
    """Create a classification model.

    By default uses MobileNetV2 from TF Hub if `model_url` provided and hub is available,
    otherwise falls back to `tf.keras.applications.MobileNetV2`.
    """
    inputs = tf.keras.layers.Input(shape=input_shape)

    if model_url and _HAS_HUB:
        print(f"Using TF Hub model: {model_url}")
        head = hub.KerasLayer(model_url, trainable=trainable_backbone)
        x = head(inputs)
    else:
        print("Using Keras MobileNetV2 backbone")
        backbone = tf.keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights="imagenet")
        backbone.trainable = trainable_backbone
        x = backbone(inputs)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.2)(x)

    if multi_label:
        loss = tf.keras.losses.BinaryCrossentropy()
        activation = "sigmoid"
        metrics = [tf.keras.metrics.BinaryAccuracy(name="binary_accuracy"), tf.keras.metrics.AUC(name="auc")]
    else:
        loss = tf.keras.losses.CategoricalCrossentropy()
        activation = "softmax"
        metrics = ["accuracy"]

    outputs = tf.keras.layers.Dense(output_shape, activation=activation)(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    model.compile(
        loss=loss,
        optimizer=tf.keras.optimizers.Adam(),
        metrics=metrics,
    )
    return model
