# backend/models/rppg_model.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class RPPG1DCNN(nn.Module):
    """
    FALSEFACET 1D CNN for binary rPPG classification.

    Input:
        (B, T) or (B, 1, T)

    Output:
        Raw logits (B, 1)

    Labels:
        0 = REAL
        1 = FAKE
    """

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv1d(1, 32, kernel_size=15, stride=1, padding=7)
        self.bn1 = nn.BatchNorm1d(32)
        self.pool1 = nn.MaxPool1d(kernel_size=2)

        self.conv2 = nn.Conv1d(32, 64, kernel_size=9, stride=1, padding=4)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool2 = nn.MaxPool1d(kernel_size=2)

        self.conv3 = nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2)
        self.bn3 = nn.BatchNorm1d(128)
        self.pool3 = nn.MaxPool1d(kernel_size=2)

        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.fc1 = nn.Linear(128, 64)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a PyTorch tensor.")

        if not x.is_floating_point():
            raise TypeError("Input must have a floating-point dtype.")

        if x.dim() == 2:
            x = x.unsqueeze(1)

        if x.dim() != 3 or x.size(1) != 1:
            raise ValueError(
                f"Expected (B, T) or (B, 1, T), got {tuple(x.shape)}."
            )

        if x.size(0) < 1 or x.size(2) < 8:
            raise ValueError("Invalid input batch or sequence length.")

        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))

        x = self.global_pool(x)
        x = x.squeeze(-1)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)

        return self.fc2(x)