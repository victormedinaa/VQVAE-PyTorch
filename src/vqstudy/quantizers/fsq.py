"""Finite scalar quantisation."""

import math
from collections.abc import Sequence

import torch
from torch import nn

from vqstudy.quantizers.base import QuantizerOutput, count_statistics

BOUND_EPS = 1e-3


def implicit_codebook_size(levels: Sequence[int]) -> int:
    """Number of distinct codes, the product of the levels."""
    return math.prod(levels)


class FSQQuantizer(nn.Module):
    """Round each channel to one of ``levels[i]`` values (Mentzer et al., arXiv:2309.15505).

    Channel ``i`` is bounded with ``tanh`` so that rounding yields ``levels[i]``
    integers, using the shift and offset of the paper's reference code so that
    even level counts are supported. The rounded value is rescaled to
    ``[-1, 1]`` and passed on with a straight-through gradient. The index is
    the mixed-radix number of the per-channel integer codes. There is no
    codebook and no auxiliary loss. The input must have ``len(levels)`` channels.
    """

    levels: torch.Tensor
    basis: torch.Tensor

    def __init__(self, levels: Sequence[int]) -> None:
        super().__init__()
        self.num_embeddings = implicit_codebook_size(levels)
        self.register_buffer("levels", torch.tensor(levels, dtype=torch.long), persistent=False)
        basis = torch.cumprod(torch.tensor([1, *levels[:-1]]), dim=0)
        self.register_buffer("basis", basis, persistent=False)

    def bound(self, z: torch.Tensor) -> torch.Tensor:
        """Squash channel ``i`` into the range that rounds to ``levels[i]`` integers."""
        levels = self.levels.to(z.dtype).view(1, -1, 1, 1)
        half = (levels - 1) * (1 - BOUND_EPS) / 2
        offset = torch.where(self.levels.view(1, -1, 1, 1) % 2 == 0, 0.5, 0.0)
        shift = torch.atanh(offset / half)
        return torch.tanh(z + shift) * half - offset

    def forward(self, z: torch.Tensor) -> QuantizerOutput:
        """Quantise ``z`` of shape ``(B, len(levels), H, W)``."""
        bounded = self.bound(z)
        rounded = bounded + (torch.round(bounded) - bounded).detach()
        half_width = (self.levels // 2).view(1, -1, 1, 1)
        digits = (rounded.detach() + half_width).round().long()
        indices = (digits * self.basis.view(1, -1, 1, 1)).sum(dim=1)
        perplexity, usage = count_statistics(indices, self.num_embeddings)
        return QuantizerOutput(
            quantized=rounded / half_width,
            indices=indices,
            losses={},
            perplexity=perplexity,
            usage=usage,
        )
