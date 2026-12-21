
"""
Model 1: Basic CNN Architecture
Coffee Cup Fill-Level Classification

Classes:
0 - Empty (0%)
1 - Half-Filled (50%)
2 - Nearly Full (90%)
"""

import torch
import torch.nn as nn


class BasicCNN(nn.Module):

    def __init__(self, num_classes=3):
        super(BasicCNN, self).__init__()

        # Convolutional layers
        self.features = nn.Sequential(

            # First convolution block
            nn.Conv2d(
                in_channels=3,
                out_channels=16,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Second convolution block
            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Third convolution block
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Fully connected layers
        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(64 * 16 * 16, 128),

            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


# Model creation function
def create_model1(num_classes=3):

    model = BasicCNN(num_classes=num_classes)

    return model


# Main example
if __name__ == "__main__":

    model = create_model1()

    dummy_input = torch.randn(1, 3, 128, 128)

    output = model(dummy_input)

    print("Model 1 Architecture:")
    print(model)

    print("\nOutput Shape:")
    print(output.shape)
