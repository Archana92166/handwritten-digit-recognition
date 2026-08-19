"""Preprocessing functions shared by the Dense model, CNN, and notebook."""

from __future__ import annotations

import numpy as np


def normalize_images(images: np.ndarray) -> np.ndarray:
    """Convert uint8 pixel values in [0, 255] to float32 values in [0, 1]."""

    images = np.asarray(images)
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError(f"Expected images with shape (n, 28, 28), got {images.shape}")
    return images.astype("float32") / 255.0


def prepare_dense_data(images: np.ndarray) -> np.ndarray:
    """Normalize images and flatten each 28x28 image into 784 features."""

    normalized = normalize_images(images)
    return normalized.reshape(normalized.shape[0], -1)


def prepare_cnn_data(images: np.ndarray) -> np.ndarray:
    """Normalize images and add the single grayscale channel dimension."""

    normalized = normalize_images(images)
    return normalized[..., np.newaxis]
