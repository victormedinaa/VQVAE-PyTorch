import pytest
import torch

from vqstudy.health import CodeObservation, inspect

vector_quantize_pytorch = pytest.importorskip("vector_quantize_pytorch")

pytestmark = pytest.mark.slow


class LucidrainsSource:
    def __init__(self, num_codes: int, dim: int) -> None:
        self.num_codes = num_codes
        self.quantizer = vector_quantize_pytorch.VectorQuantize(dim=dim, codebook_size=num_codes)

    def observe(self, z: torch.Tensor) -> CodeObservation:
        sequence = z.flatten(2).transpose(1, 2)
        _, indices, _ = self.quantizer(sequence)
        return CodeObservation(
            indices=indices,
            latents=sequence.reshape(-1, sequence.shape[-1]).detach(),
            codebook=self.quantizer.codebook.detach(),
        )


def test_health_report_runs_on_vector_quantize_pytorch() -> None:
    torch.manual_seed(0)
    source = LucidrainsSource(num_codes=16, dim=8)
    batches = [torch.randn(2, 8, 4, 4) for _ in range(3)]
    report = inspect(source, batches)
    assert 0 < report.usage <= 1
    assert 1 <= report.perplexity <= 16
    assert report.dead_codes == round((1 - report.usage) * 16)
    assert report.encoder_to_code is not None
    assert report.code_to_encoder is not None
