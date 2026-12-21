
"""
Training Script
Coffee Cup Fill-Level Classification CNN Project

Trains Model 1 and Model 2.
Saves model weights and training history.
"""

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from model1 import create_model1
from model2 import create_model2


# ================= PROJECT SETTINGS =================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed" / "split"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# ================= DATA TRANSFORM =================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# ================= DATA LOADERS =================

train_dataset = datasets.ImageFolder(
    DATA_DIR / "train",
    transform=transform
)

val_dataset = datasets.ImageFolder(
    DATA_DIR / "val",
    transform=transform
)

print("Classes:", train_dataset.classes)
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))

if len(train_dataset) == 0 or len(val_dataset) == 0:
    raise ValueError(
        "Training or validation dataset is empty. "
        "Please check the dataset folders."
    )

if train_dataset.classes != val_dataset.classes:
    raise ValueError(
        "Training and validation classes do not match."
    )

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ================= TRAINING FUNCTION =================

def train_model(model, model_name):

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }

    best_val_loss = float("inf")

    print("\n" + "=" * 50)
    print(f"Training {model_name}")
    print("=" * 50)

    for epoch in range(EPOCHS):

        # ---------- Training ----------
        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item() * images.size(0)

            predictions = torch.argmax(outputs, dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

        epoch_train_loss = running_loss / total
        train_accuracy = 100.0 * correct / total

        # ---------- Validation ----------
        model.eval()

        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)

                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * images.size(0)

                predictions = torch.argmax(outputs, dim=1)

                val_total += labels.size(0)
                val_correct += (
                    predictions == labels
                ).sum().item()

        epoch_val_loss = val_running_loss / val_total
        val_accuracy = 100.0 * val_correct / val_total

        # ---------- Save History ----------
        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)

        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        # ---------- Print Results ----------
        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {epoch_train_loss:.4f} "
            f"Train Acc: {train_accuracy:.2f}% "
            f"Val Loss: {epoch_val_loss:.4f} "
            f"Val Acc: {val_accuracy:.2f}%"
        )

        # ---------- Save Best Model ----------
        if epoch_val_loss < best_val_loss:

            best_val_loss = epoch_val_loss

            torch.save(
                model.state_dict(),
                MODEL_DIR / f"{model_name}_best.pth"
            )

    # ---------- Save Final Model ----------
    torch.save(
        model.state_dict(),
        MODEL_DIR / f"{model_name}_final.pth"
    )

    # ---------- Save History as JSON ----------
    history_path = RESULTS_DIR / f"{model_name}_history.json"

    with open(history_path, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    print(f"\n{model_name} training completed.")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"History saved to: {history_path}")

    return history


# ================= MAIN =================

if __name__ == "__main__":

    model1 = create_model1()

    train_model(
        model1,
        "BasicCNN"
    )

    model2 = create_model2()

    train_model(
        model2,
        "ImprovedCNN"
    )

    print("\nBoth models have been trained and saved.")
