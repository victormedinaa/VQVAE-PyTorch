"""Vector quantiser whose codebook follows exponential moving averages."""

import torch
from torch import nn
from torch.nn.functional import mse_loss

from vqstudy.quantizers.base import (
    QuantizerOutput,
    count_statistics,
    init_codebook,
    nearest_codes,
    to_feature_map,
    to_vectors,
)


class EMAVectorQuantizer(nn.Module):
    """Codebook updated by moving averages instead of a gradient.

    With ``N_i`` the decayed count of vectors assigned to code ``i`` and
    ``m_i`` the decayed sum of those vectors, the update is
    ``N_i <- gamma N_i + (1 - gamma) n_i``, ``m_i <- gamma m_i + (1 - gamma) sum_j z_ij``
    and ``e_i = m_i / N_i`` (Appendix A.1, Eqs. 6 to 8 of arXiv:1711.00937,
    which recommends gamma = 0.99). The paper does not smooth the counts. I add
    Laplace smoothing ``N_i <- (N_i + eps) / (n + K eps) * n`` where ``n`` is
    the sum of the ``N_i``, as in the widely used reference implementation, so
    a code with a near-zero count cannot blow up its centre.

    The counts start at one and the sums at the initial codebook, which makes
    the first updates a blend of the initial codes and the data.

    Only the commitment loss reaches the encoder; the codebook has no gradient.
    """

    codebook: torch.Tensor
    cluster_size: torch.Tensor
    embed_sum: torch.Tensor

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        commitment_cost: float,
        decay: float,
        epsilon: float,
    ) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.epsilon = epsilon
        codebook = torch.empty(num_embeddings, embedding_dim)
        init_codebook(codebook, "uniform")
        self.register_buffer("codebook", codebook)
        self.register_buffer("cluster_size", torch.ones(num_embeddings))
        self.register_buffer("embed_sum", codebook.clone())

    @torch.no_grad()
    def update(self, vectors: torch.Tensor, indices: torch.Tensor) -> None:
        """Apply one moving-average step from ``(N, D)`` vectors and their ``(N,)`` indices."""
        counts = torch.bincount(indices, minlength=self.num_embeddings).float()
        sums = torch.zeros_like(self.embed_sum).index_add_(0, indices, vectors)
        self.cluster_size.mul_(self.decay).add_(counts, alpha=1 - self.decay)
        self.embed_sum.mul_(self.decay).add_(sums, alpha=1 - self.decay)
        total = self.cluster_size.sum()
        smoothed = (self.cluster_size + self.epsilon) / (total + self.num_embeddings * self.epsilon)
        self.codebook.copy_(self.embed_sum / (smoothed * total).unsqueeze(1))

    def forward(self, z: torch.Tensor) -> QuantizerOutput:
        """Quantise ``z`` of shape ``(B, D, H, W)``; updates the codebook in training mode."""
        vectors = to_vectors(z)
        indices = nearest_codes(vectors.detach(), self.codebook)
        codes = self.codebook[indices]
        if self.training:
            self.update(vectors.detach(), indices)
        quantized = vectors + (codes - vectors).detach()
        perplexity, usage = count_statistics(indices, self.num_embeddings)
        return QuantizerOutput(
            quantized=to_feature_map(quantized, z),
            indices=indices.view(z.shape[0], z.shape[2], z.shape[3]),
            losses={"commitment": self.commitment_cost * mse_loss(codes, vectors)},
            perplexity=perplexity,
            usage=usage,
            latents=vectors.detach(),
            codebook=self.codebook.clone(),
        )
