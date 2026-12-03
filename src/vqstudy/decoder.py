"""Convolutional decoder."""

from itertools import pairwise

import torch
from torch import nn

from vqstudy.blocks import ResidualStack, StackSpec


class Decoder(nn.Module):
    """A 3x3 convolution, a residual stack and ``num_upsamples`` stride-2 transposed convolutions.

    Maps ``(B, in_channels, h, w)`` to ``(B, out_channels, h*2^n, w*2^n)``. The
    output is unbounded; the reconstruction loss compares it with images in [0, 1].
    """

    def __init__(self, in_channels: int, spec: StackSpec, out_channels: int) -> None:
        super().__init__()
        hidden = spec.hidden_channels
        widths = [hidden] + [hidden // 2] * (spec.num_resamplings - 1) + [out_channels]
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            ResidualStack(hidden, spec.residual_hidden_channels, spec.num_residual_layers),
        ]
        for index, (before, after) in enumerate(pairwise(widths)):
            layers.append(nn.ConvTranspose2d(before, after, 4, stride=2, padding=1))
            if index < spec.num_resamplings - 1:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(z)
        return out
