"""A small convolutional neural network for MNIST."""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers


def build_cnn_model(input_shape: tuple[int, ...] = (28, 28, 1), num_classes: int = 10) -> keras.Model:
    """Build and compile the main CNN model."""

    model = keras.Sequential(
        [
            keras.Input(shape=input_shape, name="image"),
            layers.Conv2D(32, kernel_size=3, activation="relu", name="conv_32"),
            layers.MaxPooling2D(pool_size=2, name="pool_1"),
            layers.Conv2D(64, kernel_size=3, activation="relu", name="conv_64"),
            layers.MaxPooling2D(pool_size=2, name="pool_2"),
            layers.Flatten(name="flatten"),
            layers.Dense(64, activation="relu", name="dense_64"),
            layers.Dropout(0.25, name="dropout"),
            layers.Dense(num_classes, activation="softmax", name="class_probabilities"),
        ],
        name="mnist_cnn",
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
