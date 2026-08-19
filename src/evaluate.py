"""Evaluation and result-reporting utilities."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from src.preprocessing import prepare_cnn_data, prepare_dense_data


def evaluate_model(
    model: tf.keras.Model,
    images: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    results_dir: Path,
) -> dict[str, float]:
    """Evaluate a model and save metrics, reports, and a confusion matrix."""

    results_dir.mkdir(parents=True, exist_ok=True)
    metrics = model.evaluate(images, labels, verbose=0, return_dict=True)
    predictions = np.argmax(model.predict(images, verbose=0), axis=1)
    report_text = classification_report(labels, predictions, digits=4, zero_division=0)
    report = classification_report(labels, predictions, output_dict=True, zero_division=0)
    matrix = confusion_matrix(labels, predictions)
    weighted_average = report["weighted avg"]
    result = {
        "accuracy": float(metrics["accuracy"]),
        "test_loss": float(metrics["loss"]),
        "precision": float(weighted_average["precision"]),
        "recall": float(weighted_average["recall"]),
        "f1_score": float(weighted_average["f1-score"]),
    }

    metrics_path = results_dir / f"{model_name}_metrics.json"
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    (results_dir / f"{model_name}_classification_report.txt").write_text(
        report_text, encoding="utf-8"
    )
    (results_dir / f"{model_name}_classification_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    pd.DataFrame(matrix, index=range(10), columns=range(10)).to_csv(
        results_dir / f"{model_name}_confusion_matrix.csv"
    )

    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        title=f"{model_name.upper()} confusion matrix",
        xlabel="Predicted label",
        ylabel="True label",
        xticks=range(10),
        yticks=range(10),
    )
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(10):
        for column in range(10):
            axis.text(
                column,
                row,
                matrix[row, column],
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(results_dir / f"{model_name}_confusion_matrix.png", dpi=150)
    plt.close(figure)
    return result


def evaluate_saved_model(
    model_path: Path,
    model_name: str,
    x_test: np.ndarray,
    y_test: np.ndarray,
    results_dir: Path,
) -> dict[str, float]:
    """Load a saved model, apply its matching input preparation, and evaluate it."""

    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found: {model_path}")
    model = tf.keras.models.load_model(model_path)
    images = prepare_dense_data(x_test) if model_name == "dense" else prepare_cnn_data(x_test)
    return evaluate_model(model, images, y_test, model_name, results_dir)


def save_model_comparison(metrics_by_model: dict[str, dict[str, float]], results_dir: Path) -> None:
    """Save a CSV and presentation-ready comparison plot from measured metrics."""

    rows = []
    for model_name in ("dense", "cnn"):
        if model_name in metrics_by_model:
            metrics = metrics_by_model[model_name]
            rows.append(
                {
                    "model": model_name,
                    "accuracy": metrics["accuracy"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1_score": metrics["f1_score"],
                    "test_loss": metrics["test_loss"],
                }
            )
    if len(rows) < 2:
        raise ValueError("Comparison requires results for both dense and cnn models")

    comparison = pd.DataFrame(rows)
    results_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(results_dir / "model_comparison.csv", index=False)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    score_columns = ["accuracy", "precision", "recall", "f1_score"]
    x = np.arange(len(score_columns))
    width = 0.36
    dense_scores = comparison.loc[comparison["model"] == "dense", score_columns].iloc[0].to_numpy()
    cnn_scores = comparison.loc[comparison["model"] == "cnn", score_columns].iloc[0].to_numpy()
    axes[0].bar(x - width / 2, dense_scores, width, label="Dense baseline")
    axes[0].bar(x + width / 2, cnn_scores, width, label="CNN")
    axes[0].set_xticks(x, [label.replace("_", " ").title() for label in score_columns])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Classification scores")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()

    loss_values = comparison.set_index("model")["test_loss"]
    axes[1].bar(["Dense", "CNN"], [loss_values["dense"], loss_values["cnn"]], color=["#8884d8", "#82ca9d"])
    axes[1].set_ylabel("Test loss")
    axes[1].set_title("Test loss (lower is better)")
    axes[1].grid(axis="y", alpha=0.25)

    figure.suptitle("Dense baseline vs CNN on MNIST", fontsize=14)
    figure.tight_layout()
    figure.savefig(results_dir / "model_comparison.png", dpi=180)
    plt.close(figure)


def save_sample_predictions(
    model: tf.keras.Model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    results_dir: Path,
    sample_count: int = 12,
) -> None:
    """Save a grid of actual test images with CNN predictions and confidence."""

    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    rng = np.random.default_rng(42)
    sample_indices = rng.choice(len(x_test), size=min(sample_count, len(x_test)), replace=False)
    sample_images = prepare_cnn_data(x_test[sample_indices])
    probabilities = model.predict(sample_images, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    confidences = np.max(probabilities, axis=1)

    columns = 4
    rows = int(np.ceil(len(sample_indices) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(10, 2.8 * rows))
    axes = np.atleast_1d(axes).ravel()
    for axis, image, actual, predicted, confidence in zip(
        axes, x_test[sample_indices], y_test[sample_indices], predictions, confidences
    ):
        axis.imshow(image, cmap="gray")
        color = "#16803c" if actual == predicted else "#b42318"
        axis.set_title(
            f"Actual: {actual}\nPredicted: {predicted} ({confidence:.1%})",
            color=color,
        )
        axis.axis("off")
    for axis in axes[len(sample_indices) :]:
        axis.axis("off")
    figure.suptitle("CNN sample predictions on MNIST test images", fontsize=14)
    figure.tight_layout()
    results_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(results_dir / "sample_predictions.png", dpi=180)
    plt.close(figure)


def save_results_summary(metrics_by_model: dict[str, dict[str, float]], results_dir: Path) -> None:
    """Write a factual summary using only the measured evaluation values."""

    required_models = {"dense", "cnn"}
    if not required_models.issubset(metrics_by_model):
        raise ValueError("Results summary requires results for both dense and cnn models")

    lines = ["MNIST handwritten digit recognition results", "", "Dense:"]
    for key, label in (
        ("accuracy", "Accuracy"),
        ("test_loss", "Loss"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1_score", "F1-score"),
    ):
        lines.append(f"- {label}: {metrics_by_model['dense'][key]:.6f}")
    lines.append("")
    lines.append("CNN:")
    for key, label in (
        ("accuracy", "Accuracy"),
        ("test_loss", "Loss"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1_score", "F1-score"),
    ):
        lines.append(f"- {label}: {metrics_by_model['cnn'][key]:.6f}")

    dense_accuracy = metrics_by_model["dense"]["accuracy"]
    cnn_accuracy = metrics_by_model["cnn"]["accuracy"]
    if cnn_accuracy > dense_accuracy:
        conclusion = (
            "Conclusion: The CNN performed better on the measured MNIST test set. "
            "Its convolution and pooling layers preserve spatial relationships and learn local stroke patterns, "
            "which makes it appropriate for handwritten digit images."
        )
    elif dense_accuracy > cnn_accuracy:
        conclusion = (
            "Conclusion: The Dense model had higher measured test accuracy in this run. "
            "The CNN remains an appropriate image model because convolutional layers preserve local spatial patterns."
        )
    else:
        conclusion = (
            "Conclusion: The models had equal measured test accuracy in this run. "
            "The CNN remains an appropriate image model because convolutional layers preserve local spatial patterns."
        )
    lines.extend(["", conclusion, ""])
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "results_summary.txt").write_text("\n".join(lines), encoding="utf-8")
