"""Convolutional encoder."""

import torch
from torch import nn

from vqstudy.blocks import ResidualStack

DOWNSAMPLE_FACTOR = 4


class Encoder(nn.Module):
    """Two stride-2 convolutions, one 3x3 convolution and a residual stack.

    Maps ``(B, in_channels, H, W)`` to ``(B, hidden_channels, H/4, W/4)``.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_residual_layers: int,
        residual_hidden_channels: int,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels // 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels // 2, hidden_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            ResidualStack(hidden_channels, residual_hidden_channels, num_residual_layers),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x)
        return out
