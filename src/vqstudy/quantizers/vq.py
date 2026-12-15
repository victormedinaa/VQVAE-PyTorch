"""Plain vector quantiser with codebook and commitment losses."""

import torch
from torch import nn
from torch.nn.functional import mse_loss

from vqstudy.quantizers.base import (
    CodebookInit,
    QuantizerOutput,
    count_statistics,
    init_codebook,
    kmeans_codebook,
    nearest_codes,
    to_feature_map,
    to_vectors,
)


class VectorQuantizer(nn.Module):
    """Nearest-neighbour lookup of van den Oord et al. (arXiv:1711.00937, Eq. 3).

    The loss is ``||sg[z] - e||^2 + beta * ||z - sg[e]||^2``. Gradients reach
    the encoder through ``z + sg[e - z]``.

    Parameters
    ----------
    num_embeddings
        Codebook size K.
    embedding_dim
        Dimension D of each code.
    commitment_cost
        Weight beta of the commitment term.
    init
        Codebook initialisation, see :func:`init_codebook`. With ``kmeans`` the
        codebook is replaced by k-means centroids of the first training batch.
    """

    pending_kmeans: torch.Tensor

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        commitment_cost: float,
        init: CodebookInit = "uniform",
    ) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        init_codebook(self.embedding.weight, init)
        self.register_buffer("pending_kmeans", torch.tensor(init == "kmeans"))

    def forward(self, z: torch.Tensor) -> QuantizerOutput:
        """Quantise ``z`` of shape ``(B, D, H, W)``."""
        vectors = to_vectors(z)
        if self.training and bool(self.pending_kmeans):
            self.embedding.weight.data.copy_(kmeans_codebook(vectors.detach(), self.num_embeddings))
            self.pending_kmeans.fill_(False)
        indices = nearest_codes(vectors.detach(), self.embedding.weight.detach())
        codes = self.embedding(indices)
        losses = {
            "codebook": mse_loss(codes, vectors.detach()),
            "commitment": self.commitment_cost * mse_loss(codes.detach(), vectors),
        }
        quantized = vectors + (codes - vectors).detach()
        perplexity, usage = count_statistics(indices, self.num_embeddings)
        return QuantizerOutput(
            quantized=to_feature_map(quantized, z),
            indices=indices.view(z.shape[0], z.shape[2], z.shape[3]),
            losses=losses,
            perplexity=perplexity,
            usage=usage,
            latents=vectors.detach(),
            codebook=self.embedding.weight.detach().clone(),
        )
