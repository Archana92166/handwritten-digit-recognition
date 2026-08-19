"""A compact fully connected baseline for MNIST."""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers


def build_dense_model(input_shape: tuple[int, ...] = (784,), num_classes: int = 10) -> keras.Model:
    """Build and compile the Dense baseline model."""

    model = keras.Sequential(
        [
            keras.Input(shape=input_shape, name="flattened_pixels"),
            layers.Flatten(name="flatten"),
            layers.Dense(128, activation="relu", name="dense_128"),
            layers.Dense(64, activation="relu", name="dense_64"),
            layers.Dense(num_classes, activation="softmax", name="class_probabilities"),
        ],
        name="mnist_dense_baseline",
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
