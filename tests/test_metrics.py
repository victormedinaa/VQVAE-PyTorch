import math

import pytest
import torch

from vqstudy.metrics import gaussian_window, psnr_from_mse, ssim


def reference_ssim(x: torch.Tensor, y: torch.Tensor, window: int, sigma: float) -> float:
    kernel = gaussian_window(window, sigma)
    height, width = x.shape
    c1, c2 = 0.01**2, 0.03**2
    values = []
    for i in range(height - window + 1):
        for j in range(width - window + 1):
            px, py = x[i : i + window, j : j + window], y[i : i + window, j : j + window]
            mx, my = (kernel * px).sum(), (kernel * py).sum()
            vx = (kernel * px * px).sum() - mx**2
            vy = (kernel * py * py).sum() - my**2
            cov = (kernel * px * py).sum() - mx * my
            values.append(
                ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
            )
    return float(torch.stack(values).mean())


def test_psnr_of_known_mse() -> None:
    assert psnr_from_mse(0.01) == pytest.approx(20.0)
    assert psnr_from_mse(1.0) == pytest.approx(0.0)
    assert math.isinf(psnr_from_mse(0.0))


def test_ssim_of_identical_images_is_one() -> None:
    x = torch.rand(2, 1, 16, 16)
    torch.testing.assert_close(ssim(x, x), torch.ones(2))


def test_ssim_matches_a_loop_reference() -> None:
    torch.manual_seed(0)
    x, y = torch.rand(1, 1, 14, 13), torch.rand(1, 1, 14, 13)
    expected = reference_ssim(x[0, 0], y[0, 0], window=5, sigma=1.5)
    assert ssim(x, y, window=5).item() == pytest.approx(expected, rel=1e-4)


def test_ssim_decreases_with_noise() -> None:
    torch.manual_seed(0)
    x = torch.rand(1, 1, 28, 28)
    noisy = (x + 0.3 * torch.randn_like(x)).clamp(0, 1)
    assert ssim(x, noisy).item() < ssim(x, (x + 0.05 * torch.randn_like(x)).clamp(0, 1)).item()


def test_ssim_rejects_small_images() -> None:
    with pytest.raises(ValueError, match="at least"):
        ssim(torch.rand(1, 1, 8, 8), torch.rand(1, 1, 8, 8))
