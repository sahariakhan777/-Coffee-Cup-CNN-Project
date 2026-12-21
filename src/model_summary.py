
import torch

from model1 import BasicCNN
from model2 import ImprovedCNN


def count_parameters(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def show_model_summary(model, model_name):
    print("\n" + "=" * 60)
    print(f"{model_name} SUMMARY")
    print("=" * 60)

    print(model)
    print("-" * 60)

    total_parameters = count_parameters(model)

    print(f"Total trainable parameters: {total_parameters:,}")
    print(f"Model input: (Batch, 3, 128, 128)")
    print(f"Number of output classes: 3")


def main():
    basic_model = BasicCNN(num_classes=3)
    improved_model = ImprovedCNN(num_classes=3)

    show_model_summary(basic_model, "Basic CNN")
    show_model_summary(improved_model, "Improved CNN")


if __name__ == "__main__":
    main()
