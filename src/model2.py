
"""
Model 2: Improved CNN Architecture
Coffee Cup Fill-Level Classification

Classes:
0 - Empty (0%)
1 - Half-Filled (50%)
2 - Nearly Full (90%)
"""

import torch
import torch.nn as nn


class ImprovedCNN(nn.Module):

    def __init__(self, num_classes=3):
        super(ImprovedCNN, self).__init__()

        # Feature extraction layers
        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        # Classification layers
        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(256 * 8 * 8, 256),

            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


# Model creation function
def create_model2(num_classes=3):

    model = ImprovedCNN(num_classes=num_classes)

    return model


# Main example
if __name__ == "__main__":

    model = create_model2()

    dummy_input = torch.randn(1, 3, 128, 128)

    output = model(dummy_input)

    print("Model 2 Architecture:")
    print(model)

    print("\nOutput Shape:")
    print(output.shape)
