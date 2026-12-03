"""Codebook-health diagnostics that need only code indices.

Nothing here imports a concrete quantiser. Any module that returns code indices,
and optionally the vectors it compared and its codebook, can be inspected.
"""

from dataclasses import dataclass
from typing import Protocol

import torch

from vqstudy.quantizers.base import PERPLEXITY_EPS, Quantizer

DISTANCE_CHUNK = 1024


@dataclass(frozen=True)
class CodeObservation:
    """What a quantiser exposes for one batch.

    ``indices`` may have any shape. ``latents`` ``(N, D)`` and ``codebook``
    ``(K, D)`` are in the same space and are ``None`` for codebook-free methods.
    """

    indices: torch.Tensor
    latents: torch.Tensor | None = None
    codebook: torch.Tensor | None = None


class IndexSource(Protocol):
    """Anything that turns an encoder output into a :class:`CodeObservation`."""

    num_codes: int

    def observe(self, z: torch.Tensor) -> CodeObservation: ...


class QuantizerSource:
    """Adapts a :class:`Quantizer` from this package to :class:`IndexSource`."""

    def __init__(self, quantizer: Quantizer, num_codes: int) -> None:
        self.quantizer = quantizer
        self.num_codes = num_codes

    def observe(self, z: torch.Tensor) -> CodeObservation:
        output = self.quantizer.forward(z)
        return CodeObservation(output.indices, output.latents, output.codebook)


@dataclass(frozen=True)
class HealthReport:
    """Usage statistics of a count histogram plus optional distances.

    ``encoder_to_code`` is the mean distance from each encoder vector to its
    nearest code; ``code_to_encoder`` the mean distance from each code to its
    nearest encoder vector. A large second value with a small first one means
    unused codes lie far from the data. Both are ``None`` without a codebook.
    """

    usage: float
    perplexity: float
    dead_codes: int
    encoder_to_code: float | None
    code_to_encoder: float | None


class CodeCounter:
    """Accumulates a code histogram over any number of batches."""

    def __init__(self, num_codes: int) -> None:
        self.counts = torch.zeros(num_codes, dtype=torch.long)

    def add(self, indices: torch.Tensor) -> None:
        flat = indices.detach().reshape(-1).cpu()
        self.counts += torch.bincount(flat, minlength=len(self.counts))

    def reset(self) -> None:
        self.counts.zero_()


def usage_from_counts(counts: torch.Tensor) -> tuple[float, float, int]:
    """Return ``(usage fraction, perplexity, dead code count)`` of a histogram.

    Perplexity is ``exp`` of the entropy of the normalised counts, so it is
    computed on aggregated counts and not averaged over batches.
    """
    total = counts.sum()
    if total == 0:
        raise ValueError("no code assignments were counted")
    probs = counts.float() / total
    perplexity = torch.exp(-(probs * torch.log(probs + PERPLEXITY_EPS)).sum()).item()
    dead = int((counts == 0).sum())
    return 1 - dead / len(counts), perplexity, dead


def code_distances(latents: torch.Tensor, codebook: torch.Tensor) -> tuple[float, float]:
    """Mean nearest-code distance of the vectors and mean nearest-vector distance of the codes."""
    nearest_code = torch.full((len(latents),), float("inf"))
    nearest_vector = []
    for start in range(0, len(codebook), DISTANCE_CHUNK):
        distances = torch.cdist(latents, codebook[start : start + DISTANCE_CHUNK])
        nearest_code = torch.minimum(nearest_code, distances.min(dim=1).values)
        nearest_vector.append(distances.min(dim=0).values)
    return nearest_code.mean().item(), torch.cat(nearest_vector).mean().item()


@torch.no_grad()
def health_report(counts: torch.Tensor, observation: CodeObservation | None = None) -> HealthReport:
    """Build a :class:`HealthReport` from a histogram and, if available, one observation."""
    usage, perplexity, dead = usage_from_counts(counts)
    if observation is None or observation.latents is None or observation.codebook is None:
        return HealthReport(usage, perplexity, dead, None, None)
    to_code, to_vector = code_distances(observation.latents, observation.codebook)
    return HealthReport(usage, perplexity, dead, to_code, to_vector)


@torch.no_grad()
def inspect(source: IndexSource, batches: list[torch.Tensor]) -> HealthReport:
    """Run ``source`` over encoder outputs and report health from the aggregated counts.

    Distances come from the last batch only.
    """
    counter = CodeCounter(source.num_codes)
    observation = None
    for z in batches:
        observation = source.observe(z)
        counter.add(observation.indices)
    return health_report(counter.counts, observation)
