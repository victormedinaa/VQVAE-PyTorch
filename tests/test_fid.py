from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from vqstudy.config import ModelConfig
from vqstudy.fid import (
    WEIGHTS_FILE,
    WeightsMismatchError,
    frechet_distance,
    reconstruction_fid,
    verify_weights,
)
from vqstudy.model import VQVAE


def test_a_wrong_weight_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "weights.pth"
    path.write_bytes(b"not the weights")
    with pytest.raises(WeightsMismatchError):
        verify_weights(path)


def test_frechet_distance_matches_the_closed_form_for_diagonal_covariances() -> None:
    mean_a, mean_b = np.array([0.0, 1.0]), np.array([3.0, 5.0])
    cov_a, cov_b = np.diag([4.0, 1.0]), np.diag([1.0, 9.0])
    expected = 9 + 16 + (2 - 1) ** 2 + (1 - 3) ** 2
    assert frechet_distance(mean_a, cov_a, mean_b, cov_b) == pytest.approx(expected)


def test_frechet_distance_of_identical_statistics_is_zero() -> None:
    rng = np.random.default_rng(0)
    samples = rng.normal(size=(200, 5))
    mean, cov = samples.mean(0), np.cov(samples, rowvar=False)
    assert frechet_distance(mean, cov, mean, cov) == pytest.approx(0.0, abs=1e-8)


@pytest.mark.slow
def test_rfid_of_an_untrained_model_is_positive() -> None:
    pytest.importorskip("pytorch_fid")
    cached = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS_FILE
    if not cached.exists():
        pytest.skip("Inception weights are not cached")
    torch.manual_seed(0)
    images = torch.rand(64, 3, 32, 32)
    loader = DataLoader(TensorDataset(images, torch.zeros(64)), batch_size=32)
    model = VQVAE(ModelConfig(in_channels=3, image_size=32, hidden_channels=16))
    score = reconstruction_fid(model, loader, torch.device("cpu"))
    assert score > 0
