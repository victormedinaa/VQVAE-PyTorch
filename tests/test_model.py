import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from vqstudy.config import ModelConfig
from vqstudy.model import VQVAE
from vqstudy.trainer import evaluate, reconstruction_loss


def small_config(**overrides: int) -> ModelConfig:
    base = {
        "in_channels": 1,
        "image_size": 28,
        "hidden_channels": 16,
        "residual_hidden_channels": 8,
        "num_residual_layers": 1,
        "embedding_dim": 8,
        "num_embeddings": 32,
    }
    return ModelConfig(**(base | overrides))


@pytest.mark.parametrize(("channels", "size"), [(1, 28), (3, 32), (3, 64)])
def test_output_shape_matches_input(channels: int, size: int) -> None:
    config = small_config(in_channels=channels, image_size=size)
    x = torch.rand(2, channels, size, size)
    _, recon, perplexity = VQVAE(config)(x)
    assert recon.shape == x.shape
    assert perplexity.ndim == 0


def test_every_parameter_receives_gradient() -> None:
    torch.manual_seed(0)
    model = VQVAE(small_config())
    x = torch.rand(4, 1, 28, 28)
    vq_loss, recon, _ = model(x)
    (reconstruction_loss(recon, x) + vq_loss).backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.any()]
    assert missing == []


def test_overfits_a_tiny_batch() -> None:
    torch.manual_seed(0)
    model = VQVAE(small_config(image_size=8))
    x = torch.rand(4, 1, 8, 8)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(60):
        vq_loss, recon, _ = model(x)
        loss = reconstruction_loss(recon, x) + vq_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]


def test_reconstruction_loss_is_plain_mse() -> None:
    target = torch.tensor([[0.0, 1.0], [1.0, 0.5]])
    recon = torch.tensor([[0.5, 1.0], [0.0, 0.5]])
    assert reconstruction_loss(recon, target).item() == pytest.approx(0.3125)


def test_reconstruction_loss_does_not_depend_on_target_variance() -> None:
    constant = torch.full((2, 4), 0.5)
    recon = constant + 0.1
    assert reconstruction_loss(recon, constant).item() == pytest.approx(0.01, rel=1e-4)


def test_evaluate_is_per_element_across_uneven_batches() -> None:
    torch.manual_seed(0)
    model = VQVAE(small_config()).eval()
    images = torch.rand(5, 1, 28, 28)
    loader = DataLoader(TensorDataset(images, torch.zeros(5)), batch_size=2)
    with torch.no_grad():
        _, recon, _ = model(images)
    expected = reconstruction_loss(recon, images).item()
    assert evaluate(model, loader, torch.device("cpu")) == pytest.approx(expected, rel=1e-4)
