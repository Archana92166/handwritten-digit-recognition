# Handwritten Digit Recognition Using Deep Learning

## 1. Project Overview

This project recognises handwritten digits from 0 to 9 using the MNIST dataset and TensorFlow/Keras. It compares a fully connected Dense neural network baseline with a convolutional neural network (CNN), then uses the CNN as the selected model for image prediction.

## 2. Problem Statement

Given a 28x28 grayscale image of a handwritten digit, predict which one of ten classes it belongs to: 0, 1, 2, ..., 9. This is a supervised multi-class classification problem because every image has one known class label and the model chooses one class from ten possible classes.

## 3. Objective

The objectives are to:

- Load MNIST using TensorFlow/Keras.
- Normalize and prepare the images for Dense and CNN input formats.
- Train an explainable Dense baseline and a compact CNN.
- Evaluate both models with multiple classification metrics.
- Compare their results using real test-set measurements.
- Predict a digit from a local image using the saved CNN.

## 4. Dataset

MNIST is a standard handwritten-digit image dataset:

- 60,000 training images.
- 10,000 testing images.
- 28x28 pixels per image.
- Grayscale, with pixel values originally in the range 0-255.
- 10 classes labelled 0 through 9.

The project uses `tensorflow.keras.datasets.mnist`. TensorFlow/Keras downloads the built-in dataset to its local cache the first time it is loaded; no external dataset is stored in this repository.

## 5. Technologies Used

- Python 3.10
- TensorFlow/Keras
- NumPy
- Pandas
- Matplotlib
- scikit-learn
- Pillow for local image loading
- Jupyter Notebook and VS Code
- Git on Ubuntu/Linux

## 6. Deep Learning Concepts

- **Multi-class classification:** the model predicts one class out of ten digit classes.
- **Neural network:** connected layers learn a mapping from image pixels to class probabilities.
- **Dense layer:** connects every input value to every neuron in the next layer. It is a useful baseline after flattening an image.
- **ReLU:** `max(0, x)` keeps positive activations and helps hidden layers learn non-linear patterns.
- **Softmax:** converts the final ten outputs into probabilities that add up to 1.
- **Convolution:** a small learnable filter slides across an image and detects local features such as edges and digit strokes.
- **Pooling:** MaxPooling2D reduces the spatial size by keeping strong local responses, making the representation smaller and less sensitive to small shifts.
- **Flattening:** converts the learned feature maps into a vector before Dense layers.
- **Dropout:** temporarily disables a fraction of hidden units during training to help reduce overfitting.
- **Cross-entropy:** measures the difference between the true class and predicted class probabilities. Sparse categorical crossentropy works directly with integer labels.
- **Adam:** an adaptive gradient-based optimizer that updates model weights using the training error.

Pixel normalization changes values from 0-255 to 0-1. This keeps inputs on a small, consistent scale and makes neural-network optimization more stable.

## 7. Model Architectures

### Dense baseline

The Dense model receives each normalized image as 784 flattened pixel values:

```text
Input (784) → Flatten → Dense(128, ReLU) → Dense(64, ReLU)
→ Dense(10, Softmax)
```

It provides a simple, academically explainable baseline. Flattening removes the original two-dimensional neighbourhood structure before the Dense layers process the image.

### CNN final model

The CNN keeps the image shape `(28, 28, 1)`:

```text
Input (28, 28, 1) → Conv2D(32, 3x3, ReLU) → MaxPooling2D
→ Conv2D(64, 3x3, ReLU) → MaxPooling2D → Flatten
→ Dense(64, ReLU) → Dropout(0.25) → Dense(10, Softmax)
```

Both models use Adam, sparse categorical crossentropy, and accuracy as the Keras training metric.

## 8. Workflow

```text
MNIST
  → pixel normalization and input preparation
  → Dense baseline and CNN construction
  → training with a validation split and early stopping
  → saved Keras models
  → test-set evaluation and visualizations
  → local handwritten-digit prediction with the CNN
```

The Dense input is shaped as `(n, 784)`. The CNN input is shaped as `(n, 28, 28, 1)`. Training uses 10% of the training data for validation, with up to 10 epochs and validation-loss early stopping with patience 2 in the verified run. The best validation weights are restored before saving.

## 9. Results

The following values are the frozen, measured results from the verified run. Precision, recall, and F1-score are weighted averages from scikit-learn's classification report.

| Model | Accuracy | Test loss | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|
| Dense baseline | 0.971800 | 0.096178 | 0.972140 | 0.971800 | 0.971801 |
| CNN | 0.990200 | 0.028511 | 0.990223 | 0.990200 | 0.990195 |

The CNN is the final selected model because it achieved the stronger measured test-set performance.

## 10. Why CNN Performed Better

The Dense baseline sees a flattened list of pixels and must learn image relationships without an explicit spatial structure. The CNN processes local neighbourhoods using convolutional filters, so it can learn edges, curves, and stroke combinations while retaining their spatial arrangement. Pooling makes these features more compact and somewhat tolerant of small position changes. This representation is well suited to handwritten digits.

## 11. Evaluation

- **Accuracy:** proportion of all test images classified correctly.
- **Precision:** among images predicted as a class, the proportion that truly belongs to that class.
- **Recall:** among images belonging to a class, the proportion found by the model.
- **F1-score:** harmonic mean of precision and recall.
- **Confusion matrix:** a table whose rows are true digits and columns are predicted digits. Diagonal values are correct predictions; off-diagonal values show which digits are confused.

The project evaluates both models on the 10,000-image MNIST test set and saves per-class classification reports and digit-labelled confusion matrices.

## 12. Prediction

After the CNN has been trained or the included saved model is available, run:

```bash
python src/predict.py path/to/digit.png
```

The command checks the path, opens the image with Pillow, converts it to grayscale, resizes it to 28x28, normalizes the pixels, prepares the CNN channel dimension, loads `saved_models/cnn_model.keras`, and prints the predicted digit and confidence. Common dark-digit-on-light-background images are inverted to match MNIST's light-digit-on-dark-background convention. Missing, invalid, or unsupported image paths produce an error message instead of a traceback.

## 13. Project Structure

```text
handwritten-digit-recognition/
├── data/                         # Dataset placeholder; MNIST uses Keras cache
├── models/
│   ├── __init__.py
│   ├── dense_model.py            # Dense baseline architecture
│   └── cnn_model.py              # CNN architecture
├── notebooks/
│   └── mnist_exploration.ipynb   # Educational dataset exploration
├── results/                      # Reports, metrics, plots, and summaries
├── saved_models/                 # dense_model.keras and cnn_model.keras
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── main.py                       # Training/evaluation entry point
├── requirements.txt
├── README.md
└── .gitignore
```

## 14. Installation on Ubuntu

The verified environment uses Python 3.10. From the project directory:

```bash
python3.10 --version
python3.10 -m venv --copies .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On an Ubuntu installation where `python3` points to a Python version with the matching venv package installed, the equivalent standard command is:

```bash
python3 -m venv .venv
```

If Ubuntu reports that `ensurepip` is unavailable, install the matching `python3-venv` system package and repeat the virtual-environment command. `.venv/` is excluded by `.gitignore` and must not be committed.

## 15. Running the Project

Activate the environment first:

```bash
source .venv/bin/activate
```

Supported commands:

```bash
# Train both models; default is up to 10 epochs with early stopping
python main.py --train

# Train one selected model
python main.py --train --model cnn --epochs 10 --patience 2

# Train both models and evaluate them, creating all comparison outputs
python main.py --all --epochs 10 --patience 2

# Evaluate existing saved models without retraining
python main.py --evaluate --model both

# Predict a digit from a local image using the saved CNN
python src/predict.py path/to/digit.png
```

Running `python main.py` without an action does not train; it prints the available actions.

## 16. Results and Screenshots

The generated presentation materials are in `results/`:

- [Dense training history](results/dense_training_history.png)
- [CNN training history](results/cnn_training_history.png)
- [Dense confusion matrix](results/dense_confusion_matrix.png)
- [CNN confusion matrix](results/cnn_confusion_matrix.png)
- [Dense classification report](results/dense_classification_report.txt)
- [CNN classification report](results/cnn_classification_report.txt)
- [Model comparison CSV](results/model_comparison.csv)
- [Model comparison chart](results/model_comparison.png)
- [Sample predictions](results/sample_predictions.png)
- [Results summary](results/results_summary.txt)

## 17. Conclusion

Both models solve the MNIST ten-class problem successfully. The Dense network is a useful baseline, while the CNN achieved the stronger measured results because it learns spatially local stroke features directly from the image. Therefore, the CNN is selected as the final model for handwritten-digit recognition.

## 18. Future Enhancements

Realistic future extensions include:

- A browser or desktop interface for drawing a digit.
- Data augmentation for shifted, rotated, or noisy handwriting.
- Evaluation on larger or custom handwritten-digit datasets.
- Deployment as a small web application.

These enhancements are not implemented in the current project.
