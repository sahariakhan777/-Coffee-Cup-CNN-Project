# Coffee Cup Fill-Level Classification Using CNN

## Project Overview

This project uses Convolutional Neural Networks (CNNs) to classify coffee cup fill levels from RGB images.

The project has three classes:

- Empty (0%)
- Half-Filled (50%)
- Nearly Full (90%)

The main purpose of this project is to understand CNN operations, implement basic CNN operations using NumPy, train two CNN architectures using PyTorch, and compare their performance.

## Project Objectives

- Understand the basic operations of a CNN.
- Implement manual CNN operations using NumPy.
- Build and train two CNN models using PyTorch.
- Train models from randomly initialized weights using a custom training loop.
- Evaluate model performance using different metrics.
- Visualize CNN filters and feature maps.
- Analyze model predictions and classification errors.
- Compare the performance of BasicCNN and ImprovedCNN.

## Dataset

**Dataset:** C-CCM (CORSMAL Containers Manipulation)

**Official Dataset Link:**  
https://zenodo.org/records/4642577

The dataset contains RGB images of containers with different filling levels.

The images were prepared and organized into three classes:

- Empty (0%)
- Half-Filled (50%)
- Nearly Full (90%)

The dataset was divided into:

- Training set
- Validation set
- Test set

The test set was used to evaluate the final model performance.

## Project Structure

```text
Coffee_Cup_CNN_Project/
│
├── dataset/                    # Original dataset (Google Drive)
│
├── data/
│   └── processed/
│       └── split/
│           ├── train/           # Training images
│           ├── val/             # Validation images
│           └── test/             # Test images
│
├── notebooks/                   # Jupyter notebooks
│
├── src/
│   ├── prepare_dataset.py       # Dataset preparation
│   ├── manual_cnn.py            # Manual CNN implementation using NumPy
│   ├── model1.py                # BasicCNN architecture
│   ├── model2.py                # ImprovedCNN architecture
│   ├── train.py                 # Model training
│   ├── evaluate.py              # Model evaluation
│   ├── visualize_cnn.py         # CNN filters and feature maps
│   ├── example_predictions.py   # Example predictions
│   ├── train_loss_curves.py     # Training and validation curves
│   ├── model_summary.py         # Model architecture summary
│   └── failure_analysis.py      # Failure analysis
│
├── models/
│   ├── BasicCNN_best.pth
│   ├── BasicCNN_final.pth
│   ├── ImprovedCNN_best.pth
│   └── ImprovedCNN_final.pth
│
├── results/                     # Evaluation results and visualizations
│
├── requirements.txt
└── README.md
```

## Requirements

The project uses the following Python libraries:

- Python
- NumPy
- PyTorch
- Torchvision
- Matplotlib
- Scikit-learn
- Pillow

## Installation

### 1. Clone the GitHub Repository

```bash
git clone https://github.com/sahariakhan777/-Coffee-Cup-CNN-Project.git
```

### 2. Navigate to the Project Folder

```bash
cd -Coffee-Cup-CNN-Project
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install the Required Packages

```bash
pip install -r requirements.txt
```

## Dataset and Trained Model Access

The original dataset, processed dataset, and backup files are stored in Google Drive because of their large size.

**Google Drive Backup:**

[Coffee Cup CNN Project Backup](https://drive.google.com/drive/folders/1Y9Rl-Mouu2qkIpbcFJdvhX7BDt7aflMX?usp=sharing)

The Google Drive backup contains:

- `dataset/`: Original C-CCM dataset.
- `data/`: Processed images and training, validation, and test splits.
- `models/`: Trained CNN model checkpoints.

The trained model files are also available in the GitHub repository under the `models/` folder.

## Dataset Preparation

Run the following command to prepare the dataset:

```bash
python src/prepare_dataset.py
```

The script prepares the images and splits them into training, validation, and test sets.

## Manual CNN Operations Using NumPy

Run:

```bash
python src/manual_cnn.py
```

This file demonstrates basic CNN operations using NumPy:

- Convolution
- ReLU activation
- Max Pooling
- Flatten
- Dense Layer
- Softmax
- Cross-Entropy Loss

The purpose is to understand how CNN operations work step by step.

## CNN Model Architectures

Two CNN architectures were implemented and compared.

### BasicCNN

BasicCNN is the first CNN architecture implemented in the project.

It was trained from randomly initialized weights using a custom training loop.

### ImprovedCNN

ImprovedCNN is the second CNN architecture.

It was designed to provide a different CNN structure for comparison with BasicCNN.

Both models were trained and evaluated using the same classification task.

## Model Training

Train both CNN models using:

```bash
python src/train.py
```

The models are trained from randomly initialized weights using a custom training loop.

The training process includes:

- Forward propagation
- Loss calculation
- Backpropagation
- Weight updates
- Training accuracy calculation
- Validation accuracy calculation
- Training and validation loss tracking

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

The models were evaluated using the test dataset.

## Results

Both CNN models were trained and evaluated for coffee cup fill-level classification.

### Test Performance

| Model | Test Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| BasicCNN | 88.05% | 86.13% | 84.99% | 85.52% |
| ImprovedCNN | 84.07% | 80.91% | 80.89% | 80.85% |

### Training Performance

| Model | Training Accuracy | Validation Accuracy |
|---|---:|---:|
| BasicCNN | 97.00% | 90.65% |
| ImprovedCNN | 82.17% | 86.64% |

### Results Analysis

BasicCNN achieved the highest test accuracy of 88.05%.

ImprovedCNN achieved a test accuracy of 84.07%.

BasicCNN performed better than ImprovedCNN on the test dataset.

The results show that a more complex CNN architecture does not always provide better classification performance.

The project also includes failure analysis to understand incorrect predictions.

## Visualizations

### Training and Validation Curves

Run:

```bash
python src/train_loss_curves.py
```

This script generates training and validation loss curves.

### CNN Filters and Feature Maps

Run:

```bash
python src/visualize_cnn.py
```

This script visualizes CNN filters and feature maps.

### Example Predictions

Run:

```bash
python src/example_predictions.py
```

This script displays example predictions from the trained models.

### Model Summary

Run:

```bash
python src/model_summary.py
```

This script displays model architecture information and trainable parameters.

### Failure Analysis

Run:

```bash
python src/failure_analysis.py
```

This script analyzes incorrect predictions and model errors.

## Trained Model Files

The following trained model checkpoints are included in the GitHub repository:

| Model File | Description |
|---|---|
| `BasicCNN_best.pth` | Best BasicCNN checkpoint |
| `BasicCNN_final.pth` | Final BasicCNN checkpoint |
| `ImprovedCNN_best.pth` | Best ImprovedCNN checkpoint |
| `ImprovedCNN_final.pth` | Final ImprovedCNN checkpoint |

The model files are stored in the `models/` directory.

## Conclusion

This project demonstrates how Convolutional Neural Networks can be used to classify coffee cup fill levels.

The project includes manual CNN implementation using NumPy, two CNN architectures implemented using PyTorch, model training, evaluation, visualization, and failure analysis.

BasicCNN achieved the best test accuracy of 88.05%.

Through this project, the basic operations of CNNs, model training, performance evaluation, and prediction analysis were studied and implemented.

## Dataset Citation

C-CCM (CORSMAL Containers Manipulation) Dataset.

Official Dataset Source:  
https://zenodo.org/records/4642577

## AI Assistance Disclosure

AI tools were used for learning support, code explanation, debugging assistance, and improving project documentation.

The project code, experiments, model training, evaluation, and results were reviewed and tested by the student.

## Author

**Khan Md Saharia**

Kyungsung University  
Computer Vision Independent CNN Project