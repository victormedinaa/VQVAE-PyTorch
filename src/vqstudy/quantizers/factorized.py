"""Low-dimensional, l2-normalised codes."""

import torch
from torch import nn
from torch.nn.functional import mse_loss, normalize

from vqstudy.quantizers.base import (
    QuantizerOutput,
    count_statistics,
    init_codebook,
    nearest_codes,
    to_feature_map,
    to_vectors,
)


class FactorizedQuantizer(nn.Module):
    """Look codes up in a small normalised space, as in ViT-VQGAN (arXiv:2110.04627).

    ``z`` of dimension ``D`` is projected to ``code_dim`` dimensions by a 1x1
    convolution, l2-normalised, matched to the nearest l2-normalised code (for
    unit vectors the nearest code in Euclidean distance is also the one with
    the highest cosine similarity), and projected back to ``D`` dimensions.
    Codebook and commitment losses are computed on the normalised vectors.
    ``QuantizerOutput.latents`` and ``codebook`` live in the ``code_dim`` space.
    """

    def __init__(
        self, num_embeddings: int, embedding_dim: int, code_dim: int, commitment_cost: float
    ) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        self.down = nn.Conv2d(embedding_dim, code_dim, kernel_size=1)
        self.up = nn.Conv2d(code_dim, embedding_dim, kernel_size=1)
        self.embedding = nn.Embedding(num_embeddings, code_dim)
        init_codebook(self.embedding.weight, "normal")

    def normalized_codebook(self) -> torch.Tensor:
        """Codebook rows scaled to unit length, shape ``(K, code_dim)``."""
        return normalize(self.embedding.weight, dim=1)

    def forward(self, z: torch.Tensor) -> QuantizerOutput:
        """Quantise ``z`` of shape ``(B, D, H, W)``."""
        latents = normalize(to_vectors(self.down(z)), dim=1)
        codebook = self.normalized_codebook()
        indices = nearest_codes(latents.detach(), codebook.detach())
        codes = codebook[indices]
        losses = {
            "codebook": mse_loss(codes, latents.detach()),
            "commitment": self.commitment_cost * mse_loss(codes.detach(), latents),
        }
        straight_through = latents + (codes - latents).detach()
        low_dim = to_feature_map(straight_through, self.down(z))
        perplexity, usage = count_statistics(indices, self.num_embeddings)
        return QuantizerOutput(
            quantized=self.up(low_dim),
            indices=indices.view(z.shape[0], z.shape[2], z.shape[3]),
            losses=losses,
            perplexity=perplexity,
            usage=usage,
            latents=latents.detach(),
            codebook=codebook.detach(),
        )
