import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from vqstudy.quantizer import VectorQuantizer


def make_quantizer(num_embeddings: int = 16, dim: int = 8) -> VectorQuantizer:
    torch.manual_seed(0)
    quantizer = VectorQuantizer(num_embeddings, dim, commitment_cost=0.25)
    torch.nn.init.normal_(quantizer.embedding.weight)
    return quantizer


def test_straight_through_passes_gradient_unchanged() -> None:
    quantizer = make_quantizer()
    z = torch.randn(2, 8, 3, 3, requires_grad=True)
    _, quantized, _, _ = quantizer(z)
    upstream = torch.randn_like(quantized)
    (quantized * upstream).sum().backward()
    assert z.grad is not None
    torch.testing.assert_close(z.grad, upstream)


def test_quantized_vectors_are_codebook_rows() -> None:
    quantizer = make_quantizer()
    z = torch.randn(2, 8, 3, 3)
    _, quantized, _, indices = quantizer(z)
    expected = quantizer.embedding.weight[indices].permute(0, 3, 1, 2)
    torch.testing.assert_close(quantized, expected)


def test_indices_are_nearest_codes() -> None:
    quantizer = make_quantizer()
    z = torch.randn(2, 8, 3, 3)
    _, _, _, indices = quantizer(z)
    flat = z.permute(0, 2, 3, 1).reshape(-1, 8)
    nearest = torch.cdist(flat, quantizer.embedding.weight).argmin(dim=1)
    assert torch.equal(indices.reshape(-1), nearest)


def test_loss_matches_hand_computation() -> None:
    quantizer = make_quantizer()
    z = torch.randn(1, 8, 2, 2)
    loss, quantized, _, _ = quantizer(z)
    squared_error = (quantized.detach() - z).pow(2).mean()
    assert loss.item() == pytest.approx((1 + 0.25) * squared_error.item(), rel=1e-5)


def test_perplexity_is_one_for_a_single_code() -> None:
    quantizer = make_quantizer()
    z = quantizer.embedding.weight[3].detach().view(1, 8, 1, 1).expand(1, 8, 4, 4).clone()
    _, _, perplexity, indices = quantizer(z)
    assert indices.unique().tolist() == [3]
    assert perplexity.item() == pytest.approx(1.0, abs=1e-4)


@settings(deadline=None, max_examples=20)
@given(num_embeddings=st.integers(2, 32), repeats=st.integers(1, 4))
def test_perplexity_is_k_for_uniform_assignments(num_embeddings: int, repeats: int) -> None:
    quantizer = make_quantizer(num_embeddings)
    codes = quantizer.embedding.weight.detach()
    z = codes.repeat(repeats, 1).t().reshape(1, 8, 1, -1)
    _, _, perplexity, _ = quantizer(z)
    assert perplexity.item() == pytest.approx(num_embeddings, rel=1e-4)
    assert math.isfinite(perplexity.item())
