"""Quantiser contracts shared by every variant."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

import torch

PERPLEXITY_EPS = 1e-10

CodebookInit = Literal["uniform", "normal", "kmeans"]


@dataclass(frozen=True)
class QuantizerOutput:
    """Result of one quantiser call.

    Attributes
    ----------
    quantized
        Tensor ``(B, D, H, W)``. Its gradient flows to the quantiser input.
    indices
        Long tensor ``(B, H, W)`` of code indices in ``[0, num_codes)``.
    losses
        Named scalar losses the quantiser adds to the objective; may be empty.
    perplexity
        Scalar ``exp`` of the entropy of this batch's code histogram.
    usage
        Scalar fraction of codes that appear in this batch.
    latents
        Detached ``(N, D')`` vectors that were compared with the codebook, or ``None``.
    codebook
        Detached ``(K, D')`` codes in the same space as ``latents``, or ``None``.
    """

    quantized: torch.Tensor
    indices: torch.Tensor
    losses: Mapping[str, torch.Tensor]
    perplexity: torch.Tensor
    usage: torch.Tensor
    latents: torch.Tensor | None = None
    codebook: torch.Tensor | None = None

    @property
    def total_loss(self) -> torch.Tensor:
        """Sum of ``losses``, or a zero scalar when there are none."""
        if not self.losses:
            return torch.zeros((), device=self.quantized.device)
        return torch.stack(list(self.losses.values())).sum()


class Quantizer(Protocol):
    """Maps encoder output ``(B, D, H, W)`` to a :class:`QuantizerOutput`."""

    def forward(self, z: torch.Tensor) -> QuantizerOutput: ...


def to_vectors(z: torch.Tensor) -> torch.Tensor:
    """Reshape ``(B, D, H, W)`` to ``(B*H*W, D)``."""
    return z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])


def to_feature_map(vectors: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`to_vectors` for a tensor shaped ``like`` ``(B, D, H, W)``."""
    batch, _, height, width = like.shape
    return vectors.view(batch, height, width, -1).permute(0, 3, 1, 2).contiguous()


def nearest_codes(vectors: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """Index of the nearest codebook row (Euclidean) for each of ``(N, D)`` vectors."""
    distances = (
        vectors.pow(2).sum(1, keepdim=True) + codebook.pow(2).sum(1) - 2 * vectors @ codebook.t()
    )
    return distances.argmin(dim=1)


def count_statistics(indices: torch.Tensor, num_codes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(perplexity, usage)`` of a batch of code indices.

    Zero-probability codes contribute nothing to the entropy; a tiny constant
    inside the logarithm keeps it finite.
    """
    counts = torch.bincount(indices.reshape(-1), minlength=num_codes).float()
    probs = counts / counts.sum()
    perplexity = torch.exp(-(probs * torch.log(probs + PERPLEXITY_EPS)).sum())
    return perplexity, (counts > 0).float().mean()


def init_codebook(weight: torch.Tensor, init: CodebookInit) -> None:
    """Fill a ``(K, D)`` codebook in place for the ``uniform`` or ``normal`` schemes.

    ``uniform`` draws from ``(-1/K, 1/K)`` as in the original reference code;
    ``normal`` draws from a standard normal. ``kmeans`` is applied on the first
    batch by the quantiser itself, so it starts from the uniform scheme.
    """
    with torch.no_grad():
        if init == "normal":
            weight.normal_()
        else:
            bound = 1 / weight.shape[0]
            weight.uniform_(-bound, bound)


def kmeans_codebook(vectors: torch.Tensor, num_codes: int, iterations: int = 10) -> torch.Tensor:
    """Lloyd's algorithm from ``num_codes`` random vectors; returns ``(K, D)`` centroids.

    Empty clusters keep their previous centre. When fewer vectors than codes
    are given, starting vectors are drawn with replacement.
    """
    start = torch.randint(len(vectors), (num_codes,), device=vectors.device)
    centres = vectors[start].clone()
    for _ in range(iterations):
        assignment = nearest_codes(vectors, centres)
        sums = torch.zeros_like(centres).index_add_(0, assignment, vectors)
        counts = torch.bincount(assignment, minlength=num_codes).unsqueeze(1)
        centres = torch.where(counts > 0, sums / counts.clamp(min=1), centres)
    return centres
