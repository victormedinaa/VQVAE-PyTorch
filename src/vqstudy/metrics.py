"""Image quality metrics on images in [0, 1]."""

import math

import torch
from torch.nn.functional import conv2d

SSIM_WINDOW = 11
SSIM_SIGMA = 1.5
SSIM_K1 = 0.01
SSIM_K2 = 0.03


def psnr_from_mse(mse: float, data_range: float = 1.0) -> float:
    """PSNR in dB of a mean squared error over a set of images."""
    if mse <= 0:
        return math.inf
    return 10 * math.log10(data_range**2 / mse)


def gaussian_window(size: int, sigma: float) -> torch.Tensor:
    """Normalised 2-D Gaussian kernel of shape ``(size, size)``."""
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    kernel = torch.exp(-(coords**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    return kernel[:, None] * kernel[None, :]


def ssim(
    x: torch.Tensor,
    y: torch.Tensor,
    window: int = SSIM_WINDOW,
    sigma: float = SSIM_SIGMA,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Structural similarity of Wang et al. (2004), one value per image.

    Inputs have shape ``(B, C, H, W)``. Local statistics use a Gaussian window
    without padding, so ``H`` and ``W`` must be at least ``window``. The result
    has shape ``(B,)`` and averages the SSIM map over channels and positions.

    Raises
    ------
    ValueError
        If the images are smaller than the window or the shapes differ.
    """
    if x.shape != y.shape:
        raise ValueError("images must have the same shape")
    if min(x.shape[-2:]) < window:
        raise ValueError(f"images must be at least {window} pixels per side")
    channels = x.shape[1]
    kernel = gaussian_window(window, sigma).to(x).expand(channels, 1, window, window)

    def blur(t: torch.Tensor) -> torch.Tensor:
        return conv2d(t, kernel, groups=channels)

    mu_x, mu_y = blur(x), blur(y)
    var_x = blur(x * x) - mu_x**2
    var_y = blur(y * y) - mu_y**2
    cov = blur(x * y) - mu_x * mu_y
    c1, c2 = (SSIM_K1 * data_range) ** 2, (SSIM_K2 * data_range) ** 2
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / (
        (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
    )
    return ssim_map.mean(dim=(1, 2, 3))
