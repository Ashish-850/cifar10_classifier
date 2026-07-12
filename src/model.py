import torch
from torch import nn


class CIFAR10NN(nn.Module):
    """
    Convolutional Neural Network (CNN) for CIFAR-10 image classification.

    Architecture:
        Input (3 x 32 x 32)
            │
            ▼
        Conv Block 1
            ├── Conv2d (3 → hidden_units)
            ├── BatchNorm2d
            ├── ReLU
            ├── Conv2d (hidden_units → hidden_units)
            ├── BatchNorm2d
            ├── ReLU
            └── MaxPool2d
                Output: hidden_units x 16 x 16

            ▼
        Conv Block 2
            ├── Conv2d (hidden_units → hidden_units * 2)
            ├── BatchNorm2d
            ├── ReLU
            ├── Conv2d (hidden_units * 2 → hidden_units * 2)
            ├── BatchNorm2d
            ├── ReLU
            └── MaxPool2d
                Output: (hidden_units * 2) x 8 x 8

            ▼
        Classifier
            ├── Flatten
            ├── Dropout(0.5)
            └── Linear
                Output: output_shape
    """

    def __init__(
        self,
        input_shape: int,
        hidden_units: int,
        output_shape: int,
    ):
        """
        Initialize the CNN model.

        Args:
            input_shape: Number of input channels (3 for RGB images).
            hidden_units: Number of filters in the first convolution block.
            output_shape: Number of output classes.
        """
        super().__init__()

        # -------------------- Feature Extractor -------------------- #

        # Input : 3 x 32 x 32
        # Output: hidden_units x 16 x 16
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(
                in_channels=input_shape,
                out_channels=hidden_units,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.BatchNorm2d(hidden_units),
            nn.ReLU(),

            nn.Conv2d(
                in_channels=hidden_units,
                out_channels=hidden_units,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.BatchNorm2d(hidden_units),
            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2)
        )

        # Input : hidden_units x 16 x 16
        # Output: (hidden_units * 2) x 8 x 8
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(
                in_channels=hidden_units,
                out_channels=hidden_units * 2,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.BatchNorm2d(hidden_units * 2),
            nn.ReLU(),

            nn.Conv2d(
                in_channels=hidden_units * 2,
                out_channels=hidden_units * 2,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.BatchNorm2d(hidden_units * 2),
            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2)
        )

        # ---------------------- Classifier ------------------------- #

        # Input : (hidden_units * 2) x 8 x 8
        # Output: output_shape
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(
                in_features=(hidden_units * 2) * 8 * 8,
                out_features=output_shape,
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Perform a forward pass through the network.

        Args:
            x: Input image tensor of shape
               (batch_size, 3, 32, 32)

        Returns:
            Logits for each CIFAR-10 class.
        """
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.classifier(x)

        return x