
# Coffee Cup Fill-Level Classification Using CNN

## Project Overview

This project uses Convolutional Neural Networks (CNNs) to classify coffee cup fill levels from images.

The project has three classes:

- Empty (0%)
- Half-Filled (50%)
- Nearly Full (90%)

The main purpose is to understand CNN operations and compare two CNN models.

## Dataset

Dataset: C-CCM (CORSMAL Containers Manipulation)

Dataset link:
https://zenodo.org/records/4642577

The dataset contains RGB images of containers with different filling levels.

## Project Structure

```text
Coffee_Cup_CNN_Project/
├── dataset/
├── data/
│   └── processed/
│       └── split/
│           ├── train/
│           ├── val/
│           └── test/
├── notebooks/
├── src/
│   ├── prepare_dataset.py
│   ├── manual_cnn.py
│   ├── model1.py
│   ├── model2.py
│   ├── train.py
│   ├── evaluate.py
│   ├── visualize_cnn.py
│   ├── example_predictions.py
│   ├── train_loss_curves.py
│   ├── model_summary.py
│   └── failure_analysis.py
├── models/
├── results/
├── requirements.txt
└── README.md
```

## Requirements

- Python
- NumPy
- PyTorch
- Torchvision
- Matplotlib
- Scikit-learn
- Pillow

Install the required packages:

```bash
pip install -r requirements.txt
```

## Dataset Preparation

Run the following command to prepare the dataset:

```bash
python src/prepare_dataset.py
```

The script prepares the images and splits them into training, validation, and test sets.

## Manual CNN Operations

Run:

```bash
python src/manual_cnn.py
```

This file demonstrates CNN operations using NumPy:

- Convolution
- ReLU activation
- Max Pooling
- Flatten
- Dense Layer
- Softmax
- Cross-Entropy Loss

## Model Training

Train both CNN models:

```bash
python src/train.py
```

The models are trained from randomly initialized weights using a custom training loop.

## Model Evaluation

Run:

```bash
python src/evaluate.py
```

The evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Visualizations

### Training Curves

```bash
python src/train_loss_curves.py
```

### CNN Filters and Feature Maps

```bash
python src/visualize_cnn.py
```

### Example Predictions

```bash
python src/example_predictions.py
```

### Model Summary

```bash
python src/model_summary.py
```

### Failure Analysis

```bash
python src/failure_analysis.py
```

## Results

Actual training and evaluation results will be added after running the experiments.

## Project Goal

The goal is to understand CNN operations, train two CNN architectures, compare their performance, and analyze their predictions.

## Dataset Citation

C-CCM (CORSMAL Containers Manipulation) Dataset

https://zenodo.org/records/4642577
