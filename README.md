# Handwritten Digit Classifier

A small end-to-end machine learning project that trains a neural network to recognize handwritten digits (0-9) from grayscale images.

This project demonstrates the core image-classification workflow — loading image data, preprocessing, training a neural network, and evaluating performance — on a simple scale. It reflects the same fundamental pipeline used in my ongoing research applying ResNet50 and transfer learning to classify SPECT medical images.

## What it does

1. Loads the `digits` dataset from scikit-learn (1,797 images of handwritten digits, 8x8 pixels each)
2. Splits the data into training and test sets
3. Scales pixel values for stable training
4. Trains a feed-forward neural network (`MLPClassifier`) to classify digits 0-9
5. Evaluates the model on unseen test data and reports accuracy and a classification report
6. Generates two visualizations:
   - A confusion matrix showing prediction performance across all 10 digit classes
   - A grid of sample test images with their true vs. predicted labels

## How to run

```bash
pip install -r requirements.txt
python classify_digits.py
```

## Example output

The script prints test accuracy and a per-class classification report to the console, and saves two PNG files:
- `confusion_matrix.png`
- `sample_predictions.png`

## Tech stack

- Python
- scikit-learn (neural network, dataset, preprocessing, metrics)
- NumPy
- Matplotlib (visualization)

## Why this project

I built this as a hands-on exercise in the image classification pipeline while working on a larger research paper about automatic coronary artery disease detection from SPECT myocardial perfusion images using ResNet50 and transfer learning. This smaller project uses the same conceptual steps — load images, preprocess, train a neural network, evaluate — in a simplified, fully reproducible form.

## Author

Rozhan Behrouzi
