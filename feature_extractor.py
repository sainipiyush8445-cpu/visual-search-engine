"""MobileNetV2 feature extractor for visual search."""

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import Model


def build_feature_extractor() -> Model:
    """
    Load MobileNetV2 pretrained on ImageNet, drop the classification head,
    and return a model that outputs a 1280-dim global-average-pooled
    embedding for any 224x224x3 input.
    """
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3),
    )
    x = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
    model = Model(inputs=base_model.input, outputs=x)
    model.trainable = False
    return model
