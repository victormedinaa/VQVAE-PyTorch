"""VQ-VAE assembled from an encoder, a quantiser and a decoder."""

import torch
from torch import nn

from vqstudy.config import ModelConfig
from vqstudy.decoder import Decoder
from vqstudy.encoder import Encoder
from vqstudy.quantizer import VectorQuantizer


class VQVAE(nn.Module):
    """Single-level VQ-VAE.

    ``forward`` maps images ``(B, C, H, W)`` to the quantiser loss, the
    reconstruction ``(B, C, H, W)`` and the batch perplexity.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.encoder = Encoder(
            config.in_channels,
            config.hidden_channels,
            config.num_residual_layers,
            config.residual_hidden_channels,
        )
        self.pre_quant = nn.Conv2d(config.hidden_channels, config.embedding_dim, kernel_size=1)
        self.quantizer = VectorQuantizer(
            config.num_embeddings, config.embedding_dim, config.commitment_cost
        )
        self.decoder = Decoder(
            config.embedding_dim,
            config.hidden_channels,
            config.num_residual_layers,
            config.residual_hidden_channels,
            config.in_channels,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        loss, quantized, perplexity, _ = self.quantizer(self.pre_quant(self.encoder(x)))
        return loss, self.decoder(quantized), perplexity
