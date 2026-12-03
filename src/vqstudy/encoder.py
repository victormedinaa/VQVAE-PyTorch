"""Convolutional encoder."""

import torch
from torch import nn

from vqstudy.blocks import ResidualStack, StackSpec


class Encoder(nn.Module):
    """``num_downsamples`` stride-2 convolutions, a 3x3 convolution and a residual stack.

    Maps ``(B, in_channels, H, W)`` to ``(B, hidden_channels, H/2^n, W/2^n)``.
    Intermediate stages have ``hidden_channels // 2`` channels; the last one has
    ``hidden_channels``.
    """

    def __init__(self, in_channels: int, spec: StackSpec) -> None:
        super().__init__()
        hidden = spec.hidden_channels
        widths = [hidden // 2] * (spec.num_resamplings - 1) + [hidden]
        layers: list[nn.Module] = []
        previous = in_channels
        for width in widths:
            layers += [nn.Conv2d(previous, width, kernel_size=4, stride=2, padding=1), nn.ReLU()]
            previous = width
        layers += [
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            ResidualStack(hidden, spec.residual_hidden_channels, spec.num_residual_layers),
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x)
        return out
