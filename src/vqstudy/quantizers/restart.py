"""Plain vector quantiser with restarts of dead codes."""

import torch
from torch import nn

from vqstudy.quantizers.base import QuantizerOutput, to_vectors
from vqstudy.quantizers.vq import VectorQuantizer


class RestartVectorQuantizer(nn.Module):
    """A :class:`VectorQuantizer` that re-seeds codes nobody uses.

    Each code has a moving average of its per-step assignment count with decay
    ``decay``. A code is dead when that average falls below ``threshold``, that
    is, when it is chosen less than ``threshold`` vectors per step on average.
    Dead codes are replaced by vectors drawn at random, with replacement, from
    the current batch of encoder outputs, and their average is reset to one so
    they get a grace period. This follows the restart idea of Jukebox
    (arXiv:2005.00341); the codebook is otherwise trained by gradient, so the
    variant isolates the effect of restarts. Nothing changes in eval mode.

    The averages start at one: no code can be declared dead before about
    ``log(threshold) / log(decay)`` steps.
    """

    usage_average: torch.Tensor

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        commitment_cost: float,
        decay: float,
        threshold: float,
    ) -> None:
        super().__init__()
        self.decay = decay
        self.threshold = threshold
        self.base = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)
        self.register_buffer("usage_average", torch.ones(num_embeddings))

    @torch.no_grad()
    def restart_dead_codes(self, vectors: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """Update the averages from ``(N,)`` indices and replace dead codes; return their mask."""
        counts = torch.bincount(indices, minlength=self.usage_average.numel()).float()
        self.usage_average.mul_(self.decay).add_(counts, alpha=1 - self.decay)
        dead = self.usage_average < self.threshold
        count = int(dead.sum())
        if count:
            picks = torch.randint(len(vectors), (count,), device=vectors.device)
            self.base.embedding.weight.data[dead] = vectors[picks]
            self.usage_average[dead] = 1.0
        return dead

    def forward(self, z: torch.Tensor) -> QuantizerOutput:
        """Quantise ``z`` of shape ``(B, D, H, W)``; restarts dead codes in training mode."""
        output: QuantizerOutput = self.base(z)
        if self.training:
            self.restart_dead_codes(to_vectors(z).detach(), output.indices.reshape(-1))
        return output
