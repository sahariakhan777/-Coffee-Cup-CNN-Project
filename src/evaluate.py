
"""
Evaluation Script
Coffee Cup Fill-Level Classification CNN Project

Evaluates trained CNN models on the unseen test dataset.
"""

import csv
from pathlib import Path

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns

from model1 import create_model1
from model2 import create_model2


# ================= PROJECT PATHS =================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed" / "split"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_SIZE = 128
BATCH_SIZE = 32

print("Using device:", DEVICE)


# ================= TRANSFORM =================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# ================= TEST DATASET =================

test_path = DATA_DIR / "test"

if not test_path.exists():
    raise FileNotFoundError(
        f"Test dataset folder not found: {test_path}"
    )

test_dataset = datasets.ImageFolder(
    test_path,
    transform=transform
)

if len(test_dataset) == 0:
    raise ValueError("Test dataset is empty.")

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

class_names = test_dataset.classes
class_labels = list(range(len(class_names)))

print("Test classes:", class_names)
print("Test images:", len(test_dataset))


# ================= EVALUATION FUNCTION =================

def evaluate_model(model, model_name, model_path):

    print(f"\nEvaluating {model_name}...")

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}\n"
            "Please train the model first."
        )

    model = model.to(DEVICE)

    state_dict = torch.load(
        model_path,
        map_location=DEVICE
    )

    model.load_state_dict(state_dict)
    model.eval()

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    # ---------- Metrics ----------

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        labels=class_labels,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        labels=class_labels,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        labels=class_labels,
        average="macro",
        zero_division=0
    )

    print("\nTest Results")
    print("----------------------------")
    print(f"Accuracy : {accuracy * 100:.2f}%")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    # ---------- Classification Report ----------

    report = classification_report(
        all_labels,
        all_predictions,
        labels=class_labels,
        target_names=class_names,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    # ---------- Confusion Matrix ----------

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=class_labels
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    plt.tight_layout()

    confusion_path = (
        RESULTS_DIR / f"{model_name}_confusion_matrix.png"
    )

    plt.savefig(confusion_path)
    plt.close()

    # ---------- Save Metrics ----------

    metrics_path = RESULTS_DIR / f"{model_name}_metrics.txt"

    with open(metrics_path, "w", encoding="utf-8") as file:

        file.write(f"Model: {model_name}\n")
        file.write(f"Test Images: {len(test_dataset)}\n")
        file.write(f"Accuracy: {accuracy:.4f}\n")
        file.write(f"Precision: {precision:.4f}\n")
        file.write(f"Recall: {recall:.4f}\n")
        file.write(f"F1-score: {f1:.4f}\n\n")
        file.write(report)

    print(f"Confusion matrix saved: {confusion_path}")
    print(f"Metrics saved: {metrics_path}")

    return {
        "model": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }


# ================= MAIN =================

if __name__ == "__main__":

    model1 = create_model1()

    results1 = evaluate_model(
        model1,
        "BasicCNN",
        MODEL_DIR / "BasicCNN_best.pth"
    )

    model2 = create_model2()

    results2 = evaluate_model(
        model2,
        "ImprovedCNN",
        MODEL_DIR / "ImprovedCNN_best.pth"
    )

    # ---------- Save Model Comparison ----------

    comparison_path = RESULTS_DIR / "model_comparison.csv"

    with open(
        comparison_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model",
                "accuracy",
                "precision",
                "recall",
                "f1_score"
            ]
        )

        writer.writeheader()
        writer.writerows([results1, results2])

    print("\nModel comparison saved:")
    print(comparison_path)

    print("\nEvaluation completed.")
