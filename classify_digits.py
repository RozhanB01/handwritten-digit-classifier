"""
Handwritten Digit Classification with a Neural Network
--------------------------------------------------------
A small end-to-end machine learning project: load a dataset of
handwritten digit images, train a neural network classifier, and
evaluate its performance.

This project is meant as a portfolio piece demonstrating the same
core workflow (image data -> preprocessing -> neural network ->
evaluation) used in larger applied work, such as classifying
medical images.

Author: Rozhan Behrouzi
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay


def load_data():
    """Load the digits dataset (8x8 grayscale images of digits 0-9)."""
    digits = load_digits()
    X = digits.data          # flattened 8x8 pixel images -> 64 features
    y = digits.target        # digit labels 0-9
    images = digits.images   # original 8x8 image format, for visualization
    return X, y, images


def preprocess(X_train, X_test):
    """Scale pixel values to have zero mean and unit variance."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled


def train_model(X_train, y_train):
    """Train a simple feed-forward neural network classifier."""
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=500,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Print accuracy and a classification report; return predictions."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {acc:.4f}\n")
    print("Classification report:")
    print(classification_report(y_test, y_pred))
    return y_pred


def plot_confusion_matrix(y_test, y_pred, save_path="confusion_matrix.png"):
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=range(10))
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion matrix - digit classifier")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved confusion matrix plot to {save_path}")


def plot_sample_predictions(images, X_test_idx, y_test, y_pred, save_path="sample_predictions.png"):
    """Show a few test images with their true and predicted labels."""
    fig, axes = plt.subplots(2, 5, figsize=(10, 5))
    for ax, idx in zip(axes.ravel(), X_test_idx[:10]):
        ax.imshow(images[idx], cmap="gray")
        true_label = y_test[list(X_test_idx).index(idx)]
        pred_label = y_pred[list(X_test_idx).index(idx)]
        color = "green" if true_label == pred_label else "red"
        ax.set_title(f"True: {true_label} / Pred: {pred_label}", color=color, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved sample predictions plot to {save_path}")


def main():
    X, y, images = load_data()

    # Keep track of original indices so we can visualize the actual images later
    indices = np.arange(len(X))
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, indices, test_size=0.2, random_state=42, stratify=y
    )

    X_train_scaled, X_test_scaled = preprocess(X_train, X_test)

    print("Training neural network classifier...")
    model = train_model(X_train_scaled, y_train)

    print("\nEvaluating on held-out test set...")
    y_pred = evaluate_model(model, X_test_scaled, y_test)

    plot_confusion_matrix(y_test, y_pred)
    plot_sample_predictions(images, idx_test, y_test, y_pred)


if __name__ == "__main__":
    main()
