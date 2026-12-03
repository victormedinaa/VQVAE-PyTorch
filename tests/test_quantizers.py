import pytest
import torch

from vqstudy.config import QuantizerConfig
from vqstudy.quantizers.ema import EMAVectorQuantizer
from vqstudy.quantizers.factorized import FactorizedQuantizer
from vqstudy.quantizers.fsq import FSQQuantizer, implicit_codebook_size
from vqstudy.quantizers.restart import RestartVectorQuantizer

DIM = 8
K = 16


def test_ema_quantized_vectors_are_codebook_rows() -> None:
    quantizer = EMAVectorQuantizer(K, DIM, 0.25, decay=0.99, epsilon=1e-5).eval()
    quantizer.codebook.normal_()
    out = quantizer(torch.randn(2, DIM, 3, 3))
    torch.testing.assert_close(out.quantized, quantizer.codebook[out.indices].permute(0, 3, 1, 2))


def test_ema_update_matches_closed_form() -> None:
    quantizer = EMAVectorQuantizer(2, 1, 0.25, decay=0.5, epsilon=1e-5)
    quantizer.codebook.copy_(torch.tensor([[0.0], [10.0]]))
    quantizer.cluster_size.copy_(torch.tensor([1.0, 1.0]))
    quantizer.embed_sum.copy_(torch.tensor([[0.0], [10.0]]))
    vectors = torch.tensor([[1.0], [3.0], [9.0]])
    indices = torch.tensor([0, 0, 1])
    quantizer.update(vectors, indices)
    size = torch.tensor([0.5 * 1 + 0.5 * 2, 0.5 * 1 + 0.5 * 1])
    total = size.sum()
    smoothed = (size + 1e-5) / (total + 2 * 1e-5) * total
    total_sum = torch.tensor([[0.5 * 0 + 0.5 * 4], [0.5 * 10 + 0.5 * 9]])
    torch.testing.assert_close(quantizer.cluster_size, size)
    torch.testing.assert_close(quantizer.codebook, total_sum / smoothed.unsqueeze(1))


def test_ema_codes_move_towards_assigned_data() -> None:
    torch.manual_seed(0)
    quantizer = EMAVectorQuantizer(4, 2, 0.25, decay=0.9, epsilon=1e-5)
    data = torch.tensor([5.0, 5.0]).view(1, 2, 1, 1).expand(1, 2, 4, 4)
    for _ in range(100):
        quantizer(data)
    used = quantizer(data).indices[0, 0, 0]
    expected = torch.tensor([5.0, 5.0])
    torch.testing.assert_close(quantizer.codebook[used], expected, atol=1e-2, rtol=0)


def test_factorized_quantized_vectors_are_projected_normalised_rows() -> None:
    torch.manual_seed(0)
    quantizer = FactorizedQuantizer(K, DIM, code_dim=4, commitment_cost=0.25)
    out = quantizer(torch.randn(2, DIM, 3, 3))
    rows = quantizer.normalized_codebook()[out.indices].permute(0, 3, 1, 2)
    torch.testing.assert_close(out.quantized, quantizer.up(rows))
    torch.testing.assert_close(quantizer.normalized_codebook().norm(dim=1), torch.ones(K))


def test_restart_replaces_exactly_the_dead_codes() -> None:
    torch.manual_seed(0)
    quantizer = RestartVectorQuantizer(K, DIM, 0.25, decay=0.5, threshold=0.2)
    quantizer.base.embedding.weight.data.normal_()
    quantizer.usage_average.fill_(1.0)
    quantizer.usage_average[[2, 5, 11]] = 0.0
    before = quantizer.base.embedding.weight.detach().clone()
    vectors = torch.randn(64, DIM) + 100
    indices = torch.zeros(64, dtype=torch.long)
    dead = quantizer.restart_dead_codes(vectors, indices)
    after = quantizer.base.embedding.weight.detach()
    assert dead.nonzero().flatten().tolist() == [2, 5, 11]
    assert (after != before).any(dim=1).nonzero().flatten().tolist() == [2, 5, 11]
    assert all(any(torch.equal(row, v) for v in vectors) for row in after[[2, 5, 11]])
    assert quantizer.usage_average[[2, 5, 11]].tolist() == [1.0, 1.0, 1.0]


def test_restart_leaves_codebook_unchanged_when_all_codes_live() -> None:
    quantizer = RestartVectorQuantizer(K, DIM, 0.25, decay=0.99, threshold=0.01)
    before = quantizer.base.embedding.weight.detach().clone()
    quantizer(torch.randn(2, DIM, 3, 3))
    torch.testing.assert_close(quantizer.base.embedding.weight.detach(), before)


@pytest.mark.parametrize(
    ("levels", "size"), [((8, 8, 8), 512), ((8, 8, 4, 4), 1024), ((8, 8, 8, 4, 4), 8192)]
)
def test_fsq_levels_give_the_documented_codebook_size(levels: tuple[int, ...], size: int) -> None:
    assert implicit_codebook_size(levels) == size
    quantizer = FSQQuantizer(levels)
    assert quantizer.num_embeddings == size
    out = quantizer(torch.randn(4, len(levels), 16, 16) * 3)
    assert out.indices.min() >= 0
    assert out.indices.max() < size


def test_fsq_indices_cover_every_code_of_the_grid() -> None:
    torch.manual_seed(0)
    out = FSQQuantizer((3, 4))(torch.randn(1, 2, 64, 64) * 2)
    assert sorted(out.indices.unique().tolist()) == list(range(12))


def test_fsq_has_no_codebook_and_no_loss() -> None:
    out = FSQQuantizer((4, 4))(torch.randn(1, 2, 3, 3))
    assert out.codebook is None
    assert out.latents is None
    assert out.total_loss.item() == 0.0


def test_fsq_config_rejects_levels_that_do_not_multiply_to_k() -> None:
    with pytest.raises(ValueError, match="product"):
        QuantizerConfig(name="fsq", num_embeddings=100, fsq_levels=(8, 8, 8))
