
"""
CNN Visualization
Coffee Cup Fill-Level Classification

Visualizes learned filters and intermediate feature maps.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np

from torchvision import datasets, transforms

from pathlib import Path

from model1 import create_model1


# ================= PROJECT PATHS =================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed" / "split"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ================= IMAGE TRANSFORM =================

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# ================= LOAD MODEL =================

model = create_model1()

model.load_state_dict(
    torch.load(
        MODEL_DIR / "BasicCNN_best.pth",
        map_location=DEVICE
    )
)

model = model.to(DEVICE)
model.eval()


# ================= VISUALIZE LEARNED FILTERS =================

def visualize_filters():

    first_conv = model.features[0]

    filters = first_conv.weight.data.cpu()

    number_of_filters = min(16, filters.shape[0])

    fig, axes = plt.subplots(
        4, 4,
        figsize=(10, 10)
    )

    for i, ax in enumerate(axes.flat):

        if i < number_of_filters:

            filter_image = filters[i]

            # Convert 3 channels to display format
            filter_image = filter_image.permute(1, 2, 0)

            # Normalize for visualization
            filter_image = filter_image - filter_image.min()

            filter_image = filter_image / (
                filter_image.max() + 1e-8
            )

            ax.imshow(filter_image)

            ax.set_title(f"Filter {i + 1}")

        ax.axis("off")

    plt.suptitle("Learned CNN Filters")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "learned_filters.png"
    )

    plt.close()


# ================= VISUALIZE FEATURE MAPS =================

def visualize_feature_maps():

    test_dataset = datasets.ImageFolder(
        DATA_DIR / "test",
        transform=transform
    )

    image, label = test_dataset[0]

    image = image.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        x = model.features[0](image)

        x = model.features[1](x)

        feature_maps = x.squeeze(0).cpu()

    number_of_maps = min(16, feature_maps.shape[0])

    fig, axes = plt.subplots(
        4, 4,
        figsize=(10, 10)
    )

    for i, ax in enumerate(axes.flat):

        if i < number_of_maps:

            ax.imshow(
                feature_maps[i],
                cmap="viridis"
            )

            ax.set_title(f"Feature Map {i + 1}")

        ax.axis("off")

    plt.suptitle("Intermediate Feature Maps")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "intermediate_feature_maps.png"
    )

    plt.close()


# ================= MAIN =================

if __name__ == "__main__":

    visualize_filters()

    visualize_feature_maps()

    print("CNN visualization completed.")
