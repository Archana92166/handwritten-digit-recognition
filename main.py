"""Command-line entry point for training and evaluating MNIST models."""

from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

from src.data_loader import load_mnist
from src.evaluate import (
    evaluate_saved_model,
    save_model_comparison,
    save_results_summary,
    save_sample_predictions,
)
from src.train import train_requested_models


PROJECT_ROOT = Path(__file__).resolve().parent
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
RESULTS_DIR = PROJECT_ROOT / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate MNIST digit classifiers.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--train", action="store_true", help="Train the selected model(s).")
    action.add_argument("--evaluate", action="store_true", help="Evaluate existing saved model(s).")
    action.add_argument("--all", action="store_true", help="Train and then evaluate the selected model(s).")
    parser.add_argument("--model", choices=("dense", "cnn", "both"), default="both")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=2)
    return parser.parse_args()


def selected_models(model_argument: str) -> list[str]:
    return ["dense", "cnn"] if model_argument == "both" else [model_argument]


def main() -> None:
    args = parse_args()
    if not (args.train or args.evaluate or args.all):
        print("No action selected. Use --train, --evaluate, or --all. See --help for options.")
        return

    model_names = selected_models(args.model)
    x_train, y_train, x_test, y_test = load_mnist()

    should_train = args.train or args.all
    if should_train:
        train_requested_models(
            x_train,
            y_train,
            model_names,
            SAVED_MODELS_DIR,
            RESULTS_DIR,
            epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
        )

    should_evaluate = args.evaluate or args.all
    if should_evaluate:
        metrics_by_model = {}
        for model_name in model_names:
            metrics_by_model[model_name] = evaluate_saved_model(
                SAVED_MODELS_DIR / f"{model_name}_model.keras",
                model_name,
                x_test,
                y_test,
                RESULTS_DIR,
            )
            print(f"{model_name}: {metrics_by_model[model_name]}")
        if set(model_names) == {"dense", "cnn"}:
            save_model_comparison(metrics_by_model, RESULTS_DIR)
            cnn_model = tf.keras.models.load_model(SAVED_MODELS_DIR / "cnn_model.keras")
            save_sample_predictions(cnn_model, x_test, y_test, RESULTS_DIR)
            save_results_summary(metrics_by_model, RESULTS_DIR)


if __name__ == "__main__":
    main()
