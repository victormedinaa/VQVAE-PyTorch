import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from vqstudy.config import QuantizerConfig
from vqstudy.quantizers.base import (
    Quantizer,
    QuantizerOutput,
    count_statistics,
    kmeans_codebook,
)
from vqstudy.quantizers.registry import QUANTIZERS, build_quantizer, quantizer_channels
from vqstudy.quantizers.vq import VectorQuantizer

DIM = 8
K = 16
FSQ_LEVELS = (4, 4, 4, 4)


def config_for(name: str) -> QuantizerConfig:
    levels = FSQ_LEVELS if name == "fsq" else ()
    return QuantizerConfig(name=name, num_embeddings=256 if name == "fsq" else K, fsq_levels=levels)


def build(name: str) -> torch.nn.Module:
    torch.manual_seed(0)
    return build_quantizer(config_for(name), DIM)


def make_vq() -> VectorQuantizer:
    torch.manual_seed(0)
    quantizer = VectorQuantizer(K, DIM, commitment_cost=0.25)
    torch.nn.init.normal_(quantizer.embedding.weight)
    return quantizer


@pytest.mark.parametrize("name", sorted(QUANTIZERS))
class TestQuantizerContract:
    def test_output_shapes_and_ranges(self, name: str) -> None:
        quantizer = build(name)
        channels = quantizer_channels(config_for(name), DIM)
        out: QuantizerOutput = quantizer(torch.randn(2, channels, 3, 5))
        num_codes = config_for(name).num_embeddings
        assert out.indices.shape == (2, 3, 5)
        assert out.indices.dtype == torch.long
        assert out.indices.min() >= 0
        assert out.indices.max() < num_codes
        assert out.perplexity.ndim == 0
        assert out.usage.ndim == 0
        assert 1 <= out.perplexity.item() <= num_codes
        assert 0 < out.usage.item() <= 1
        assert out.quantized.shape[0] == 2
        assert out.quantized.shape[2:] == (3, 5)

    def test_gradient_reaches_input(self, name: str) -> None:
        quantizer = build(name)
        channels = quantizer_channels(config_for(name), DIM)
        z = torch.randn(2, channels, 3, 3, requires_grad=True)
        out = quantizer(z)
        (out.quantized.sum() + out.total_loss).backward()
        assert z.grad is not None
        assert z.grad.abs().sum() > 0

    def test_eval_mode_does_not_change_state(self, name: str) -> None:
        quantizer = build(name).eval()
        channels = quantizer_channels(config_for(name), DIM)
        before = {k: v.clone() for k, v in quantizer.state_dict().items()}
        quantizer(torch.randn(2, channels, 3, 3))
        for key, value in quantizer.state_dict().items():
            torch.testing.assert_close(value, before[key])


def test_straight_through_passes_gradient_unchanged() -> None:
    quantizer = make_vq()
    z = torch.randn(2, DIM, 3, 3, requires_grad=True)
    quantized = quantizer(z).quantized
    upstream = torch.randn_like(quantized)
    (quantized * upstream).sum().backward()
    assert z.grad is not None
    torch.testing.assert_close(z.grad, upstream)


def test_quantized_vectors_are_codebook_rows() -> None:
    quantizer = make_vq()
    out = quantizer(torch.randn(2, DIM, 3, 3))
    expected = quantizer.embedding.weight[out.indices].permute(0, 3, 1, 2)
    torch.testing.assert_close(out.quantized, expected)


def test_indices_are_nearest_codes() -> None:
    quantizer = make_vq()
    z = torch.randn(2, DIM, 3, 3)
    out = quantizer(z)
    flat = z.permute(0, 2, 3, 1).reshape(-1, DIM)
    nearest = torch.cdist(flat, quantizer.embedding.weight).argmin(dim=1)
    assert torch.equal(out.indices.reshape(-1), nearest)


def test_vq_loss_matches_hand_computation() -> None:
    quantizer = make_vq()
    z = torch.randn(1, DIM, 2, 2)
    out = quantizer(z)
    squared_error = (out.quantized.detach() - z).pow(2).mean()
    assert out.total_loss.item() == pytest.approx(1.25 * squared_error.item(), rel=1e-5)


def test_perplexity_is_one_for_a_single_code() -> None:
    quantizer = make_vq()
    z = quantizer.embedding.weight[3].detach().view(1, DIM, 1, 1).expand(1, DIM, 4, 4).clone()
    out = quantizer(z)
    assert out.indices.unique().tolist() == [3]
    assert out.perplexity.item() == pytest.approx(1.0, abs=1e-4)
    assert out.usage.item() == pytest.approx(1 / K)


@settings(deadline=None, max_examples=20)
@given(num_codes=st.integers(2, 64), repeats=st.integers(1, 5))
def test_perplexity_is_k_for_uniform_assignments(num_codes: int, repeats: int) -> None:
    indices = torch.arange(num_codes).repeat(repeats)
    perplexity, usage = count_statistics(indices, num_codes)
    assert perplexity.item() == pytest.approx(num_codes, rel=1e-4)
    assert usage.item() == 1.0
    assert math.isfinite(perplexity.item())


def test_init_schemes_differ_in_scale() -> None:
    torch.manual_seed(0)
    uniform = VectorQuantizer(K, DIM, 0.25, init="uniform").embedding.weight.detach()
    normal = VectorQuantizer(K, DIM, 0.25, init="normal").embedding.weight.detach()
    assert uniform.abs().max() <= 1 / K
    assert normal.std() > 0.5


def test_kmeans_init_uses_first_batch_only() -> None:
    torch.manual_seed(0)
    quantizer = VectorQuantizer(4, 2, 0.25, init="kmeans")
    blobs = torch.cat([torch.randn(50, 2) * 0.01 + c for c in (-5.0, 5.0)])
    z = blobs.t().reshape(1, 2, 10, 10)
    quantizer(z)
    centres = quantizer.embedding.weight.detach().clone()
    assert (centres.abs() > 4).all()
    quantizer(z * 0 + 100)
    torch.testing.assert_close(quantizer.embedding.weight.detach(), centres)


def test_kmeans_codebook_recovers_separated_clusters() -> None:
    torch.manual_seed(0)
    vectors = torch.cat([torch.randn(100, 2) * 0.01 + 3, torch.randn(100, 2) * 0.01 - 3])
    centres = kmeans_codebook(vectors, 2)
    assert sorted(centres.mean(dim=1).round().tolist()) == [-3.0, 3.0]


def test_init_other_than_uniform_is_rejected_outside_plain_vq() -> None:
    with pytest.raises(ValueError, match="only defined for the vq"):
        QuantizerConfig(name="ema", init="normal")


def test_quantizer_protocol_is_satisfied() -> None:
    quantizer: Quantizer = make_vq()
    assert quantizer.forward(torch.randn(1, DIM, 2, 2)).indices.shape == (1, 2, 2)


@pytest.mark.parametrize("name", sorted(QUANTIZERS))
def test_returned_codebook_is_a_snapshot_of_the_forward_pass(name: str) -> None:
    quantizer = build(name)
    out = quantizer(torch.randn(2, quantizer_channels(config_for(name), DIM), 3, 3))
    if out.codebook is None:
        return
    snapshot = out.codebook.clone()
    with torch.no_grad():
        for tensor in [*quantizer.parameters(), *quantizer.buffers()]:
            if tensor.is_floating_point():
                tensor.add_(1.0)
    torch.testing.assert_close(out.codebook, snapshot)
