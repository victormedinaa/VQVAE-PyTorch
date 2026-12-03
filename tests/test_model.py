import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from vqstudy.config import ModelConfig, QuantizerConfig
from vqstudy.evaluation import evaluate
from vqstudy.model import VQVAE
from vqstudy.quantizers.registry import QUANTIZERS
from vqstudy.trainer import reconstruction_loss

FSQ_LEVELS = (4, 4, 3)


def quantizer_config(name: str) -> QuantizerConfig:
    if name == "fsq":
        return QuantizerConfig(name="fsq", num_embeddings=48, fsq_levels=FSQ_LEVELS)
    return QuantizerConfig(name=name, num_embeddings=32)  # type: ignore[arg-type]


def small_config(name: str = "vq", **overrides: int) -> ModelConfig:
    base: dict[str, object] = {
        "in_channels": 1,
        "image_size": 28,
        "hidden_channels": 16,
        "residual_hidden_channels": 8,
        "num_residual_layers": 1,
        "embedding_dim": 8,
        "quantizer": quantizer_config(name),
    }
    return ModelConfig(**(base | overrides))


@pytest.mark.parametrize(("channels", "size"), [(1, 28), (3, 32), (3, 64)])
def test_output_shape_matches_input(channels: int, size: int) -> None:
    config = small_config(in_channels=channels, image_size=size)
    x = torch.rand(2, channels, size, size)
    output = VQVAE(config)(x)
    assert output.recon.shape == x.shape
    assert output.quantizer.perplexity.ndim == 0


@pytest.mark.parametrize(("downsamples", "size"), [(1, 28), (2, 28), (3, 32), (3, 64)])
def test_depth_changes_the_latent_grid(downsamples: int, size: int) -> None:
    config = small_config(num_downsamples=downsamples, image_size=size)
    output = VQVAE(config)(torch.rand(2, 1, size, size))
    assert output.recon.shape == (2, 1, size, size)
    side = size // 2**downsamples
    assert output.quantizer.indices.shape == (2, side, side)


def test_image_size_must_match_the_downsampling() -> None:
    with pytest.raises(ValueError, match="divisible by 8"):
        small_config(num_downsamples=3, image_size=28)


@pytest.mark.parametrize("name", sorted(QUANTIZERS))
def test_every_parameter_receives_gradient(name: str) -> None:
    torch.manual_seed(0)
    model = VQVAE(small_config(name))
    x = torch.rand(4, 1, 28, 28)
    output = model(x)
    (reconstruction_loss(output.recon, x) + output.quantizer.total_loss).backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert missing == []
    if name != "fsq":
        zero = [n for n, p in model.named_parameters() if p.grad is not None and not p.grad.any()]
        assert zero == []


@pytest.mark.parametrize("name", sorted(QUANTIZERS))
def test_overfits_a_tiny_batch(name: str) -> None:
    torch.manual_seed(0)
    model = VQVAE(small_config(name, image_size=8))
    x = torch.rand(4, 1, 8, 8)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(60):
        output = model(x)
        loss = reconstruction_loss(output.recon, x) + output.quantizer.total_loss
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
        recon = model(images).recon
    expected = reconstruction_loss(recon, images).item()
    result = evaluate(model, loader, torch.device("cpu"))
    assert result.mse == pytest.approx(expected, rel=1e-4)
