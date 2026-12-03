"""VQ-VAE assembled from an encoder, a quantiser and a decoder."""

from dataclasses import dataclass

import torch
from torch import nn

from vqstudy.blocks import StackSpec
from vqstudy.config import ModelConfig
from vqstudy.decoder import Decoder
from vqstudy.encoder import Encoder
from vqstudy.quantizers.base import QuantizerOutput
from vqstudy.quantizers.registry import build_quantizer, quantizer_channels


@dataclass(frozen=True)
class ModelOutput:
    """Reconstruction ``(B, C, H, W)``, the quantiser result and the encoder output."""

    recon: torch.Tensor
    quantizer: QuantizerOutput
    encoded: torch.Tensor


class VQVAE(nn.Module):
    """Single-level VQ-VAE with a configurable quantiser.

    A 1x1 convolution maps the encoder output to the channels the quantiser
    expects and another maps the quantised tensor to ``embedding_dim`` before
    the decoder, so every variant shares the same encoder and decoder.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.num_codes = config.quantizer.num_embeddings
        channels = quantizer_channels(config.quantizer, config.embedding_dim)
        spec = StackSpec(
            config.hidden_channels,
            config.num_downsamples,
            config.num_residual_layers,
            config.residual_hidden_channels,
        )
        self.encoder = Encoder(config.in_channels, spec)
        self.pre_quant = nn.Conv2d(config.hidden_channels, channels, kernel_size=1)
        self.quantizer = build_quantizer(config.quantizer, config.embedding_dim)
        self.post_quant = nn.Conv2d(channels, config.embedding_dim, kernel_size=1)
        self.decoder = Decoder(config.embedding_dim, spec, config.in_channels)

    def forward(self, x: torch.Tensor) -> ModelOutput:
        encoded = self.pre_quant(self.encoder(x))
        quantized: QuantizerOutput = self.quantizer(encoded)
        recon = self.decoder(self.post_quant(quantized.quantized))
        return ModelOutput(recon=recon, quantizer=quantized, encoded=encoded)
