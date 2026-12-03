"""Step-based training and validation of a VQ-VAE."""

import logging
import random
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
import yaml
from torch.nn.functional import mse_loss
from torchvision.utils import save_image

from vqstudy.config import RunConfig
from vqstudy.data import ImageLoader, build_loaders
from vqstudy.model import VQVAE

logger = logging.getLogger(__name__)

GRID_IMAGES = 8


@dataclass(frozen=True)
class RunResult:
    """Final numbers of one run. ``val_mse`` is per element on [0, 1] images."""

    final_train_mse: float
    val_mse: float


def set_seed(seed: int) -> None:
    """Seed ``random``, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)


def reconstruction_loss(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Plain mean squared error between images in [0, 1], with no variance scaling."""
    return mse_loss(recon, target)


def _cycle(loader: ImageLoader) -> Iterator[torch.Tensor]:
    while True:
        for images, _ in loader:
            yield images


@torch.no_grad()
def evaluate(model: VQVAE, loader: ImageLoader, device: torch.device) -> float:
    """Mean squared error per element over the whole loader.

    Squared errors are summed and divided by the element count, so a short
    last batch does not get extra weight.
    """
    model.eval()
    total, count = 0.0, 0
    for batch, _ in loader:
        images = batch.to(device)
        _, recon, _ = model(images)
        total += mse_loss(recon, images, reduction="sum").item()
        count += images.numel()
    return total / count


def train(config: RunConfig) -> RunResult:
    """Train for ``config.train.steps`` steps and write outputs to ``config.output_dir``.

    The output directory receives ``resolved_config.yaml`` and
    ``reconstructions.png`` (originals above reconstructions).
    """
    settings = config.train
    set_seed(settings.seed)
    device = torch.device(settings.device)
    train_loader, val_loader = build_loaders(config.data, config.model, settings.seed)
    model = VQVAE(config.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    (config.output_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config.model_dump(mode="json"))
    )

    batches = _cycle(train_loader)
    mse = float("nan")
    model.train()
    for step in range(1, settings.steps + 1):
        images = next(batches).to(device)
        vq_loss, recon, perplexity = model(images)
        recon_loss = reconstruction_loss(recon, images)
        optimizer.zero_grad()
        (recon_loss + vq_loss).backward()
        optimizer.step()
        mse = recon_loss.item()
        if step % settings.log_every == 0 or step == settings.steps:
            logger.info(
                "step=%d mse=%.5f vq_loss=%.5f perplexity=%.2f",
                step,
                mse,
                vq_loss.item(),
                perplexity.item(),
            )

    val_mse = evaluate(model, val_loader, device)
    _save_reconstructions(model, val_loader, device, config)
    return RunResult(final_train_mse=mse, val_mse=val_mse)


@torch.no_grad()
def _save_reconstructions(
    model: VQVAE, loader: ImageLoader, device: torch.device, config: RunConfig
) -> None:
    model.eval()
    images = next(iter(loader))[0][:GRID_IMAGES].to(device)
    _, recon, _ = model(images)
    grid = torch.cat([images, recon.clamp(0, 1)])
    save_image(grid, config.output_dir / "reconstructions.png", nrow=len(images))
