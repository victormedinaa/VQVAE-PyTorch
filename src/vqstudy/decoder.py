"""Convolutional decoder."""

import torch
from torch import nn

from vqstudy.blocks import ResidualStack


class Decoder(nn.Module):
    """A 3x3 convolution, a residual stack and two stride-2 transposed convolutions.

    Maps ``(B, in_channels, h, w)`` to ``(B, out_channels, 4h, 4w)``. The output
    is unbounded; the reconstruction loss compares it with images in [0, 1].
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_residual_layers: int,
        residual_hidden_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            ResidualStack(hidden_channels, residual_hidden_channels, num_residual_layers),
            nn.ConvTranspose2d(hidden_channels, hidden_channels // 2, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(hidden_channels // 2, out_channels, 4, stride=2, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(z)
        return out
