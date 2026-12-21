
import json
import os

import matplotlib
matplotlib.use("Agg")  # Save graphs without opening windows

import matplotlib.pyplot as plt


# ================= PROJECT PATHS =================

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")


# ================= PLOT TRAINING HISTORY =================

def plot_history(model_name, history_path):

    if not os.path.exists(history_path):
        print(f"History file not found: {history_path}")
        return

    with open(history_path, "r", encoding="utf-8") as file:
        history = json.load(file)

    required_keys = [
        "train_loss",
        "val_loss",
        "train_accuracy",
        "val_accuracy"
    ]

    for key in required_keys:
        if key not in history:
            print(f"Missing '{key}' in history file: {history_path}")
            return

    epochs = range(1, len(history["train_loss"]) + 1)

    # ================= LOSS GRAPH =================

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history["train_loss"],
        label="Training Loss",
        linewidth=2
    )

    plt.plot(
        epochs,
        history["val_loss"],
        label="Validation Loss",
        linewidth=2
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{model_name} - Training and Validation Loss")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    loss_path = os.path.join(
        RESULTS_DIR,
        f"{model_name}_loss_curve.png"
    )

    plt.savefig(loss_path, dpi=300)
    plt.close()

    print(f"Loss graph saved: {loss_path}")

    # ================= ACCURACY GRAPH =================

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history["train_accuracy"],
        label="Training Accuracy",
        linewidth=2
    )

    plt.plot(
        epochs,
        history["val_accuracy"],
        label="Validation Accuracy",
        linewidth=2
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"{model_name} - Training and Validation Accuracy")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    accuracy_path = os.path.join(
        RESULTS_DIR,
        f"{model_name}_accuracy_curve.png"
    )

    plt.savefig(accuracy_path, dpi=300)
    plt.close()

    print(f"Accuracy graph saved: {accuracy_path}")


# ================= MAIN FUNCTION =================

def main():

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 50)
    print("GENERATING TRAINING GRAPHS")
    print("=" * 50)

    # BasicCNN
    plot_history(
        "BasicCNN",
        os.path.join(RESULTS_DIR, "BasicCNN_history.json")
    )

    # ImprovedCNN
    plot_history(
        "ImprovedCNN",
        os.path.join(RESULTS_DIR, "ImprovedCNN_history.json")
    )

    print("\nAll training graphs generated successfully!")


# ================= RUN PROGRAM =================

if __name__ == "__main__":
    main()
