
import os

import torch
import matplotlib

matplotlib.use("Agg")  # Save images without opening windows

import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from model1 import BasicCNN
from model2 import ImprovedCNN


# ================= PROJECT PATHS =================

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(ROOT_DIR, "data", "processed", "split", "test")
MODEL_DIR = os.path.join(ROOT_DIR, "models")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")


# ================= SETTINGS =================

IMAGE_SIZE = 128
BATCH_SIZE = 32

CLASS_NAMES = [
    "Empty (0%)",
    "Half-Filled (50%)",
    "Nearly-Full (90%)",
]


# ================= LOAD MODEL =================

def load_model(model_class, model_path, device):

    model = model_class(num_classes=3).to(device)

    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        return None

    state_dict = torch.load(
        model_path,
        map_location=device
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


# ================= FIND INCORRECT PREDICTIONS =================

def find_failures(model, model_name, dataloader, device):

    failures = []

    with torch.no_grad():

        for images, labels in dataloader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            wrong_indices = torch.where(
                predictions != labels
            )[0]

            for index in wrong_indices:

                failures.append(
                    (
                        images[index].cpu(),
                        labels[index].item(),
                        predictions[index].item(),
                    )
                )

    print(
        f"{model_name}: "
        f"{len(failures)} incorrect predictions"
    )

    return failures


# ================= DISPLAY AND SAVE FAILURE IMAGES =================

def show_failures(failures, model_name):

    if not failures:
        print(f"No failures found for {model_name}.")
        return

    number_to_show = min(9, len(failures))

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(12, 10)
    )

    axes = axes.flatten()

    for index in range(number_to_show):

        image, true_label, predicted_label = failures[index]

        # Undo image normalization
        image = image * 0.5 + 0.5

        image = image.permute(
            1, 2, 0
        ).numpy()

        axes[index].imshow(image)

        axes[index].set_title(
            f"True: {CLASS_NAMES[true_label]}\n"
            f"Predicted: {CLASS_NAMES[predicted_label]}"
        )

        axes[index].axis("off")

    # Hide unused subplots
    for index in range(number_to_show, 9):
        axes[index].axis("off")

    plt.suptitle(
        f"{model_name} - Failure Analysis",
        fontsize=16
    )

    plt.tight_layout()

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True
    )

    output_path = os.path.join(
        RESULTS_DIR,
        f"{model_name}_failure_analysis.png"
    )

    # Save the failure analysis image
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    # Close the figure without opening a window
    plt.close(fig)

    print(
        f"Saved failure analysis: {output_path}"
    )


# ================= MAIN FUNCTION =================

def main():

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # Image preprocessing
    transform = transforms.Compose([

        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5]
        ),
    ])

    # Load test dataset
    dataset = datasets.ImageFolder(
        DATA_DIR,
        transform=transform
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print(f"Test images: {len(dataset)}")

    # ================= BASIC CNN =================

    print("\nAnalyzing BasicCNN...")

    basic_model = load_model(
        BasicCNN,
        os.path.join(
            MODEL_DIR,
            "BasicCNN_best.pth"
        ),
        device
    )

    if basic_model is not None:

        failures = find_failures(
            basic_model,
            "BasicCNN",
            dataloader,
            device
        )

        show_failures(
            failures,
            "BasicCNN"
        )

    # ================= IMPROVED CNN =================

    print("\nAnalyzing ImprovedCNN...")

    improved_model = load_model(
        ImprovedCNN,
        os.path.join(
            MODEL_DIR,
            "ImprovedCNN_best.pth"
        ),
        device
    )

    if improved_model is not None:

        failures = find_failures(
            improved_model,
            "ImprovedCNN",
            dataloader,
            device
        )

        show_failures(
            failures,
            "ImprovedCNN"
        )

    print("\nFailure analysis completed successfully!")


# ================= RUN PROGRAM =================

if __name__ == "__main__":
    main()
