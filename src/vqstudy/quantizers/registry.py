"""Selection of a quantiser from configuration."""

from collections.abc import Callable

from torch import nn

from vqstudy.config import QuantizerConfig
from vqstudy.quantizers.ema import EMAVectorQuantizer
from vqstudy.quantizers.factorized import FactorizedQuantizer
from vqstudy.quantizers.fsq import FSQQuantizer
from vqstudy.quantizers.restart import RestartVectorQuantizer
from vqstudy.quantizers.vq import VectorQuantizer

QuantizerBuilder = Callable[[QuantizerConfig, int], nn.Module]


def _vq(config: QuantizerConfig, dim: int) -> nn.Module:
    return VectorQuantizer(config.num_embeddings, dim, config.commitment_cost, config.init)


def _ema(config: QuantizerConfig, dim: int) -> nn.Module:
    return EMAVectorQuantizer(
        config.num_embeddings, dim, config.commitment_cost, config.ema_decay, config.ema_epsilon
    )


def _restart(config: QuantizerConfig, dim: int) -> nn.Module:
    return RestartVectorQuantizer(
        config.num_embeddings,
        dim,
        config.commitment_cost,
        config.restart_decay,
        config.restart_threshold,
    )


def _factorized(config: QuantizerConfig, dim: int) -> nn.Module:
    return FactorizedQuantizer(config.num_embeddings, dim, config.code_dim, config.commitment_cost)


def _fsq(config: QuantizerConfig, dim: int) -> nn.Module:
    return FSQQuantizer(config.fsq_levels)


QUANTIZERS: dict[str, QuantizerBuilder] = {
    "vq": _vq,
    "ema": _ema,
    "restart": _restart,
    "factorized": _factorized,
    "fsq": _fsq,
}


def build_quantizer(config: QuantizerConfig, embedding_dim: int) -> nn.Module:
    """Construct the quantiser named by ``config.name``.

    Raises
    ------
    KeyError
        If the name is not registered.
    """
    return QUANTIZERS[config.name](config, embedding_dim)


def quantizer_channels(config: QuantizerConfig, embedding_dim: int) -> int:
    """Channels the quantiser expects: one per FSQ level, otherwise ``embedding_dim``."""
    return len(config.fsq_levels) if config.name == "fsq" else embedding_dim
