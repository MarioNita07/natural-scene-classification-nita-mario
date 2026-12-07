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

class SceneCNN(nn.Module):
    """The CNN from scratch: N conv blocks + global average pooling + classifier.
    Each block has Conv 3x3 with padding 1, BatchNorm, ReLU, MaxPool 2x2.
    The list of channels comes from the config, so the same classs builds cnn_small consisting of 3 blocks,
    cnn_medium with 4 blocks and cnn_large with 5 blocks."""

    def __init__(self, channels, dropout=0.5, num_classes=6):
        super().__init__()
        blocks = []
        in_channels = 3 # RGB input
        for out_channels in channels:
            block = nn.Sequential(
                # padding=1 keeps the size after the 3x3 conv; only pooling halves it
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                # Normalizes the activations of each channel: faster, more stable training
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2),
            )
            blocks.append(block)
            in_channels = out_channels

        # The * passes the list items as separate arguments to nn.Sequential
        self.features = nn.Sequential(*blocks)

        # Global average pooling: one number per channel (the mean of its features map), replaces large Flatten + Linear of TutorialCNN
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=dropout) # p (dropout probability)
        self.classifier = nn.Linear(in_channels, num_classes)

    def forward(self, x):
        x = self.features(x) # (B, C_last, H', W')
        x = self.global_pool(x) # (B, C_last, 1, 1)
        x = torch.flatten(x, start_dim=1) # (B, C_last)
        x = self.dropout(x)
        y_hat = self.classifier(x)  # y_hat: (B,6) class scores
        return y_hat
