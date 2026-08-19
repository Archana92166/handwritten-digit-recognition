"""Prediction helpers and CLI for one external handwritten digit image."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

# When this file is executed as ``python src/predict.py``, Python starts with
# ``src/`` on sys.path rather than the project root. Add the root derived from
# this file so the normal package import works without a hardcoded path.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import prepare_cnn_data, prepare_dense_data


def predict_digit(model_path: Path, image: np.ndarray, model_name: str) -> tuple[int, np.ndarray]:
    """Return the predicted digit and all ten class probabilities."""

    image_array = np.asarray(image)
    if image_array.shape != (28, 28):
        raise ValueError(f"Expected one image with shape (28, 28), got {image_array.shape}")
    model = tf.keras.models.load_model(model_path)
    batch = image_array[np.newaxis, ...]
    prepared = prepare_dense_data(batch) if model_name == "dense" else prepare_cnn_data(batch)
    probabilities = model.predict(prepared, verbose=0)[0]
    return int(np.argmax(probabilities)), probabilities


def load_external_image(image_path: Path) -> np.ndarray:
    """Load, grayscale, resize, and normalize an external digit image.

    MNIST uses bright digits on a dark background. For the common scanned/photo
    convention of a dark digit on a bright background, the image is inverted.
    """

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not image_path.is_file():
        raise ValueError(f"Image path is not a file: {image_path}")
    try:
        with Image.open(image_path) as image:
            grayscale = image.convert("L").resize((28, 28), Image.Resampling.LANCZOS)
            image_array = np.asarray(grayscale, dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"Could not read a valid image from {image_path}") from error

    if float(image_array.mean()) > 127:
        image_array = 255 - image_array
    return image_array


def predict_image_file(image_path: Path, model_path: Path) -> tuple[int, float]:
    """Predict one external image with the saved CNN and return digit/confidence."""

    image = load_external_image(image_path)
    digit, probabilities = predict_digit(model_path, image, "cnn")
    return digit, float(probabilities[digit])


def main() -> int:
    """Run the external-image prediction command."""

    if len(sys.argv) != 2:
        print("Usage: python src/predict.py path/to/digit.png", file=sys.stderr)
        return 2

    image_path = Path(sys.argv[1]).expanduser()
    project_root = Path(__file__).resolve().parents[1]
    model_path = project_root / "saved_models" / "cnn_model.keras"
    try:
        digit, confidence = predict_image_file(image_path, model_path)
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"Prediction error: {error}", file=sys.stderr)
        return 1
    print(f"Predicted digit: {digit}")
    print(f"Confidence: {confidence:.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
