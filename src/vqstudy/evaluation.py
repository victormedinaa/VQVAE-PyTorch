"""Whole-set evaluation from aggregated sums and counts."""

from dataclasses import asdict, dataclass

import torch
from torch.nn.functional import mse_loss

from vqstudy.data import ImageLoader
from vqstudy.health import CodeCounter, usage_from_counts
from vqstudy.metrics import psnr_from_mse, ssim
from vqstudy.model import VQVAE


@dataclass(frozen=True)
class EvalResult:
    """Metrics over a whole loader on images in [0, 1].

    ``mse`` is the summed squared error over all pixels divided by the pixel
    count and ``psnr`` is computed from that aggregate. ``ssim`` is the mean
    over images, ``NaN`` when images are smaller than the SSIM window.
    ``perplexity``, ``usage`` and ``dead_codes`` come from one code histogram
    over every position of every image.
    """

    mse: float
    psnr: float
    ssim: float
    perplexity: float
    usage: float
    dead_codes: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _batch_ssim(recon: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
    try:
        return ssim(recon.clamp(0, 1), images)
    except ValueError:
        return torch.full((len(images),), float("nan"))


@torch.no_grad()
def evaluate(model: VQVAE, loader: ImageLoader, device: torch.device) -> EvalResult:
    """Evaluate ``model`` in eval mode over every batch of ``loader``."""
    model.eval()
    counter = CodeCounter(model.num_codes)
    squared_error, pixels, ssim_sum, images_seen = 0.0, 0, 0.0, 0
    for batch, _ in loader:
        images = batch.to(device)
        output = model(images)
        squared_error += mse_loss(output.recon, images, reduction="sum").item()
        pixels += images.numel()
        ssim_sum += _batch_ssim(output.recon, images).sum().item()
        images_seen += len(images)
        counter.add(output.quantizer.indices)
    usage, perplexity, dead = usage_from_counts(counter.counts)
    mse = squared_error / pixels
    return EvalResult(mse, psnr_from_mse(mse), ssim_sum / images_seen, perplexity, usage, dead)
