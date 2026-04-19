"""Neural network models for the UPV watermark algorithm.

Contains the generator (green-list predictor) and detector (watermark classifier)
networks used by UPV for unforgeable publicly-verifiable watermarking.
"""

from __future__ import annotations

import torch
from torch import nn


class UPVSubNet(nn.Module):
    """Shared sub-network used by both generator and detector."""

    def __init__(self, input_dim: int, num_layers: int, hidden_dim: int = 64) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
        layers.append(nn.Linear(hidden_dim, hidden_dim))
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class UPVGenerator(nn.Module):
    """Watermark generator: predicts whether a token belongs to the green-list."""

    def __init__(
        self,
        input_dim: int,
        window_size: int,
        num_layers: int = 5,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.sub_net = UPVSubNet(input_dim, num_layers, hidden_dim)
        self.window_size = window_size
        self.relu = nn.ReLU()
        self.combine_layer = nn.Linear(window_size * hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        x = x.view(-1, x.shape[-1])
        sub_out = self.sub_net(x)
        sub_out = sub_out.view(batch_size, -1)
        combined = self.relu(self.combine_layer(sub_out))
        return self.sigmoid(self.output_layer(combined))


class UPVDetector(nn.Module):
    """Watermark detector: classifies whether a token sequence is watermarked."""

    def __init__(
        self,
        bit_number: int,
        b_layers: int = 5,
        input_dim: int = 64,
        hidden_dim: int = 128,
        num_classes: int = 1,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.binary_classifier = UPVSubNet(bit_number, b_layers)
        self.classifier = nn.LSTM(
            input_dim, hidden_dim, num_layers, batch_first=True
        )
        self.fc_hidden = nn.Linear(hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, num_classes)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x.view(-1, x.shape[-1])
        features = self.binary_classifier(x1).view(x.size(0), x.size(1), -1)
        lstm_output, _ = self.classifier(features)
        last_output = lstm_output[:, -1, :]
        hidden = self.sigmoid(self.fc_hidden(last_output))
        return self.sigmoid(self.fc(hidden))
