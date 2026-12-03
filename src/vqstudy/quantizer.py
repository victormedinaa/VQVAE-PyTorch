"""Plain vector quantiser with a straight-through estimator."""

import torch
from torch import nn
from torch.nn.functional import mse_loss

PERPLEXITY_EPS = 1e-10


class VectorQuantizer(nn.Module):
    """Nearest-neighbour codebook lookup from van den Oord et al. (arXiv:1711.00937).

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
    """

    def __init__(self, num_embeddings: int, embedding_dim: int, commitment_cost: float) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        nn.init.uniform_(self.embedding.weight, -1 / num_embeddings, 1 / num_embeddings)

    def forward(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantise ``z`` of shape ``(B, D, H, W)``.

        Returns
        -------
        loss
            Scalar codebook plus commitment loss.
        quantized
            Tensor of shape ``(B, D, H, W)`` whose gradient flows to ``z``.
        perplexity
            Scalar ``exp`` of the entropy of the batch code histogram.
        indices
            Long tensor of shape ``(B, H, W)``.
        """
        z_channels_last = z.permute(0, 2, 3, 1).contiguous()
        flat = z_channels_last.view(-1, self.embedding_dim)
        weight = self.embedding.weight
        distances = flat.pow(2).sum(1, keepdim=True) + weight.pow(2).sum(1) - 2 * flat @ weight.t()
        indices = distances.argmin(dim=1)
        quantized = self.embedding(indices).view(z_channels_last.shape)

        codebook_loss = mse_loss(quantized, z_channels_last.detach())
        commitment_loss = mse_loss(quantized.detach(), z_channels_last)
        loss = codebook_loss + self.commitment_cost * commitment_loss

        quantized = z_channels_last + (quantized - z_channels_last).detach()
        probs = torch.bincount(indices, minlength=self.num_embeddings).float() / indices.numel()
        perplexity = torch.exp(-(probs * torch.log(probs + PERPLEXITY_EPS)).sum())
        return (
            loss,
            quantized.permute(0, 3, 1, 2).contiguous(),
            perplexity,
            indices.view(z.shape[0], z.shape[2], z.shape[3]),
        )
