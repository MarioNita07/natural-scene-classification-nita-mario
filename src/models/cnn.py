"""CNN models trained from scratch.
TutorialCNN is the starting point of the project, ported from the Keras tutorial [49] (Sadhu, 2023) to PyTorch."""

import torch
import torch.nn as nn

class TutorialCNN(nn.Module):
    """Two conv blocks + dropout + linear classifier"""

    def __init__(self, num_classes=6):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.dropout = nn.Dropout(p=0.5) # p (dropout probability)

        # 150 -> conv 148 -> pool 74 -> conv 72 -> pool 36, so 64 * 36 * 36 features
        flat_features = 64 * 36 * 36
        self.classifier = nn.Linear(flat_features, num_classes)

    def forward(self, x):
        # x: (B, 3, 150, 150)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)    # (B, 32, 74, 74)

        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)    # (B, 64, 36, 36)

        x = torch.flatten(x, start_dim=1)   # (B, 82944)
        x = self.dropout(x)
        # No softmax here: nn.CrossEntropyLoss applies it internally
        y_hat = self.classifier(x)  # y_hat: (B, 6) class scores
        return y_hat