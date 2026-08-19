"""Training pipeline for the Dense baseline and CNN."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from models.cnn_model import build_cnn_model
from models.dense_model import build_dense_model
from src.preprocessing import prepare_cnn_data, prepare_dense_data


def set_random_seeds(seed: int = 42) -> None:
    """Set the main random seeds used by Python, NumPy, and TensorFlow."""

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _json_ready_history(history: dict[str, list[Any]]) -> dict[str, list[float]]:
    """Convert TensorFlow/Numpy scalar values into JSON-compatible floats."""

    return {key: [float(value) for value in values] for key, values in history.items()}


def train_model(
    model: tf.keras.Model,
    images: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    saved_models_dir: Path,
    results_dir: Path,
    epochs: int = 5,
    batch_size: int = 128,
    validation_split: float = 0.1,
    patience: int = 2,
) -> tf.keras.callbacks.History:
    """Train one compiled model and save its model, history, and history plot."""

    if epochs < 1 or batch_size < 1 or patience < 0:
        raise ValueError("epochs and batch_size must be positive; patience cannot be negative")
    if not 0 < validation_split < 1:
        raise ValueError("validation_split must be between 0 and 1")

    saved_models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
        verbose=1,
    )
    history = model.fit(
        images,
        labels,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        shuffle=True,
        callbacks=[early_stopping],
        verbose=2,
    )
    model.save(saved_models_dir / f"{model_name}_model.keras")
    history_path = results_dir / f"{model_name}_history.json"
    history_path.write_text(
        json.dumps(_json_ready_history(history.history), indent=2), encoding="utf-8"
    )
    save_training_history_plot(history, model_name, results_dir)
    return history


def save_training_history_plot(
    history: tf.keras.callbacks.History, model_name: str, results_dir: Path
) -> None:
    """Save readable accuracy and loss plots for one training run."""

    history_values = history.history
    epochs = range(1, len(history_values["loss"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(epochs, history_values["accuracy"], marker="o", label="Training accuracy")
    axes[0].plot(epochs, history_values["val_accuracy"], marker="o", label="Validation accuracy")
    axes[0].set_title(f"{model_name.upper()} accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1.02)
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, history_values["loss"], marker="o", label="Training loss")
    axes[1].plot(epochs, history_values["val_loss"], marker="o", label="Validation loss")
    axes[1].set_title(f"{model_name.upper()} loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Sparse categorical crossentropy")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    figure.suptitle(f"{model_name.title()} training history", fontsize=14)
    figure.tight_layout()
    figure.savefig(results_dir / f"{model_name}_training_history.png", dpi=180)
    plt.close(figure)


def train_requested_models(
    x_train: np.ndarray,
    y_train: np.ndarray,
    model_names: list[str],
    saved_models_dir: Path,
    results_dir: Path,
    epochs: int = 5,
    batch_size: int = 128,
    patience: int = 2,
) -> dict[str, tf.keras.callbacks.History]:
    """Preprocess once and train the requested model names."""

    set_random_seeds()
    histories: dict[str, tf.keras.callbacks.History] = {}
    for model_name in model_names:
        if model_name == "dense":
            model = build_dense_model()
            model_images = prepare_dense_data(x_train)
        elif model_name == "cnn":
            model = build_cnn_model()
            model_images = prepare_cnn_data(x_train)
        else:
            raise ValueError(f"Unknown model name: {model_name}")

        histories[model_name] = train_model(
            model,
            model_images,
            y_train,
            model_name,
            saved_models_dir,
            results_dir,
            epochs=epochs,
            batch_size=batch_size,
            patience=patience,
        )
    return histories
