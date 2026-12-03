import pytest
import torch

from vqstudy.health import (
    CodeCounter,
    CodeObservation,
    code_distances,
    health_report,
    inspect,
    usage_from_counts,
)


class StubQuantizer:
    num_codes = 8

    def __init__(self, with_codebook: bool) -> None:
        self.codebook = torch.eye(8)[:, :4] * 0 + torch.arange(8.0).view(8, 1)
        self.with_codebook = with_codebook

    def observe(self, z: torch.Tensor) -> CodeObservation:
        vectors = z.permute(0, 2, 3, 1).reshape(-1, 1)
        indices = (vectors.squeeze(1).round().clamp(0, 7)).long()
        if not self.with_codebook:
            return CodeObservation(indices)
        return CodeObservation(indices, vectors, self.codebook[:, :1])


def test_usage_perplexity_and_dead_codes_from_counts() -> None:
    usage, perplexity, dead = usage_from_counts(torch.tensor([5, 5, 0, 0]))
    assert usage == pytest.approx(0.5)
    assert perplexity == pytest.approx(2.0, rel=1e-4)
    assert dead == 2


def test_counts_are_aggregated_across_batches_not_averaged() -> None:
    counter = CodeCounter(4)
    counter.add(torch.tensor([0, 0, 0, 0]))
    counter.add(torch.tensor([1, 1, 1, 1]))
    _, perplexity, _ = usage_from_counts(counter.counts)
    assert perplexity == pytest.approx(2.0, rel=1e-4)


def test_empty_histogram_is_an_error() -> None:
    with pytest.raises(ValueError, match="no code assignments"):
        usage_from_counts(torch.zeros(4, dtype=torch.long))


def test_distances_separate_unused_codes_from_far_data() -> None:
    latents = torch.tensor([[0.0], [0.1], [0.2]])
    codebook = torch.tensor([[0.0], [10.0]])
    to_code, to_vector = code_distances(latents, codebook)
    assert to_code == pytest.approx((0.0 + 0.1 + 0.2) / 3)
    assert to_vector == pytest.approx((0.0 + 9.8) / 2)


def test_distances_agree_across_chunks() -> None:
    torch.manual_seed(0)
    latents, codebook = torch.randn(50, 3), torch.randn(2500, 3)
    to_code, to_vector = code_distances(latents, codebook)
    full = torch.cdist(latents, codebook)
    assert to_code == pytest.approx(full.min(dim=1).values.mean().item(), rel=1e-5)
    assert to_vector == pytest.approx(full.min(dim=0).values.mean().item(), rel=1e-5)


def test_diagnostics_run_on_a_stub_that_exposes_indices() -> None:
    z = torch.tensor([0.0, 1.0, 1.0, 2.0]).view(1, 1, 2, 2)
    report = inspect(StubQuantizer(with_codebook=False), [z])
    assert report.dead_codes == 5
    assert report.usage == pytest.approx(3 / 8)
    assert report.encoder_to_code is None
    assert report.code_to_encoder is None


def test_diagnostics_use_the_codebook_when_the_stub_exposes_one() -> None:
    z = torch.tensor([0.0, 1.0, 1.0, 2.0]).view(1, 1, 2, 2)
    report = inspect(StubQuantizer(with_codebook=True), [z])
    assert report.encoder_to_code == pytest.approx(0.0)
    assert report.code_to_encoder == pytest.approx(sum([0, 0, 0, 1, 2, 3, 4, 5]) / 8)


def test_health_report_without_observation_has_no_distances() -> None:
    report = health_report(torch.tensor([1, 1]))
    assert report.encoder_to_code is None
