
"""
Example Predictions and Inference
Coffee Cup Fill-Level Classification
"""

import torch
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from pathlib import Path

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

CLASS_NAMES = [
    "Empty (0%)",
    "Half-Filled (50%)",
    "Nearly Full (90%)"
]


# ================= TRANSFORM =================

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# ================= LOAD TEST DATA =================

test_dataset = datasets.ImageFolder(
    DATA_DIR / "test",
    transform=transform
)


# ================= PREDICTION FUNCTION =================

def predict_image(model, image):

    model.eval()

    image = image.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        outputs = model(image)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_class = torch.max(
            probabilities,
            dim=1
        )

    return (
        predicted_class.item(),
        confidence.item(),
        probabilities.cpu().numpy()[0]
    )


# ================= DISPLAY PREDICTIONS =================

def show_predictions(model, model_name):

    model = model.to(DEVICE)

    plt.figure(figsize=(15, 10))

    number_of_images = min(9, len(test_dataset))

    for i in range(number_of_images):

        image, true_label = test_dataset[i]

        predicted_class, confidence, probabilities = predict_image(
            model,
            image
        )

        # Convert normalized tensor to display image
        display_image = image.permute(1, 2, 0).numpy()

        display_image = display_image * 0.5 + 0.5

        plt.subplot(3, 3, i + 1)

        plt.imshow(display_image)

        plt.title(
            f"True: {CLASS_NAMES[true_label]}\n"
            f"Pred: {CLASS_NAMES[predicted_class]}\n"
            f"Confidence: {confidence * 100:.1f}%"
        )

        plt.axis("off")

    plt.suptitle(f"{model_name} Example Predictions")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"{model_name}_example_predictions.png"
    )

    plt.close()


# ================= MAIN =================

if __name__ == "__main__":

    model1 = create_model1()

    model1.load_state_dict(
        torch.load(
            MODEL_DIR / "BasicCNN_best.pth",
            map_location=DEVICE
        )
    )

    show_predictions(
        model1,
        "BasicCNN"
    )

    model2 = create_model2()

    model2.load_state_dict(
        torch.load(
            MODEL_DIR / "ImprovedCNN_best.pth",
            map_location=DEVICE
        )
    )

    show_predictions(
        model2,
        "ImprovedCNN"
    )

    print("Example predictions completed.")
