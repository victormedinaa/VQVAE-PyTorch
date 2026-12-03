"""Residual building blocks shared by the encoder and the decoder."""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class StackSpec:
    """Width and depth shared by the encoder and the decoder.

    ``num_resamplings`` is the number of stride-2 stages: convolutions in the
    encoder, transposed convolutions in the decoder.
    """

    hidden_channels: int
    num_resamplings: int
    num_residual_layers: int
    residual_hidden_channels: int


class ResidualBlock(nn.Module):
    """Pre-activation residual block: ReLU, 3x3 conv, ReLU, 1x1 conv, identity skip.

    Input and output both have shape ``(B, channels, H, W)``.
    """

    def __init__(self, channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = x + self.block(x)
        return out


class ResidualStack(nn.Module):
    """``num_layers`` residual blocks followed by a ReLU. Shape is preserved."""

    def __init__(self, channels: int, hidden_channels: int, num_layers: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            *[ResidualBlock(channels, hidden_channels) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.layers(x)
        return torch.relu(out)
