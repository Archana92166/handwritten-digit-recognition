"""Dataset loading utilities for the built-in Keras MNIST dataset."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from tensorflow.keras.datasets import mnist


MNIST_IMAGE_SHAPE = (28, 28)
NUM_CLASSES = 10


def load_mnist() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load MNIST and validate its expected public dataset shape.

    Keras downloads the dataset to its normal local cache on the first call;
    no separate or user-provided dataset is required.
    """

    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    if x_train.shape != (60000, *MNIST_IMAGE_SHAPE):
        raise ValueError(f"Unexpected training image shape: {x_train.shape}")
    if x_test.shape != (10000, *MNIST_IMAGE_SHAPE):
        raise ValueError(f"Unexpected test image shape: {x_test.shape}")
    if y_train.shape != (60000,) or y_test.shape != (10000,):
        raise ValueError("MNIST labels have an unexpected shape")

    return x_train, y_train, x_test, y_test
