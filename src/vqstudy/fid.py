"""Reconstruction FID with the ``pytorch-fid`` Inception weights.

Scores are internal to this repository: ``pytorch-fid`` differs slightly from the
TensorFlow reference and the images here are small, so they are not comparable
with published numbers.
"""

import hashlib
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import linalg

from vqstudy.data import ImageLoader
from vqstudy.model import VQVAE

WEIGHTS_FILE = "pt_inception-2015-12-05-6726825d.pth"
WEIGHTS_SHA256 = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"
FEATURE_DIM = 2048
HASH_BLOCK_BYTES = 1 << 20
SINGULAR_RIDGE = 1e-6
IMAGINARY_TOLERANCE = 1e-3


class WeightsMismatchError(RuntimeError):
    """The Inception weight file does not have the recorded SHA-256."""


def verify_weights(path: Path) -> None:
    """Raise :class:`WeightsMismatchError` unless ``path`` hashes to ``WEIGHTS_SHA256``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(HASH_BLOCK_BYTES):
            digest.update(block)
    if digest.hexdigest() != WEIGHTS_SHA256:
        raise WeightsMismatchError(f"{path}: sha256 {digest.hexdigest()} != {WEIGHTS_SHA256}")


def build_inception(device: torch.device) -> Any:
    """Load the 2048-dimensional pool features network and check its weights.

    Raises
    ------
    ImportError
        If the ``fid`` dependency group is not installed.
    """
    try:
        inception = import_module("pytorch_fid.inception")
    except ImportError as error:
        raise ImportError("rFID needs the fid extra: uv sync --extra fid") from error
    index = inception.InceptionV3.BLOCK_INDEX_BY_DIM[FEATURE_DIM]
    network = inception.InceptionV3([index]).to(device).eval()
    verify_weights(Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS_FILE)
    return network


def frechet_distance(
    mean_a: np.ndarray, cov_a: np.ndarray, mean_b: np.ndarray, cov_b: np.ndarray
) -> float:
    """Frechet distance ``|mu_a - mu_b|^2 + tr(C_a + C_b - 2 sqrt(C_a C_b))`` (arXiv:1706.08500).

    The matrix square root is computed with SciPy directly because
    ``pytorch_fid.fid_score`` calls ``sqrtm(..., disp=False)``, which current
    SciPy no longer accepts. A small ridge is added when the product is
    near-singular, and a negligible imaginary part is discarded.

    Raises
    ------
    ValueError
        If the square root has a significant imaginary component.
    """
    root = linalg.sqrtm(cov_a @ cov_b)
    if not np.isfinite(root).all():
        ridge = np.eye(cov_a.shape[0]) * SINGULAR_RIDGE
        root = linalg.sqrtm((cov_a + ridge) @ (cov_b + ridge))
    if np.iscomplexobj(root):
        if not np.allclose(np.diagonal(root).imag, 0, atol=IMAGINARY_TOLERANCE):
            raise ValueError("square root of the covariance product has an imaginary part")
        root = root.real
    diff = mean_a - mean_b
    return float(diff @ diff + np.trace(cov_a) + np.trace(cov_b) - 2 * np.trace(root))


@torch.no_grad()
def _features(network: Any, images: torch.Tensor) -> np.ndarray:
    pooled: torch.Tensor = network(images)[0]
    return pooled.squeeze(-1).squeeze(-1).cpu().numpy().astype(np.float64)


@torch.no_grad()
def reconstruction_fid(model: VQVAE, loader: ImageLoader, device: torch.device) -> float:
    """Frechet distance between Inception features of test images and their reconstructions.

    Images are 3-channel in [0, 1]; the network resizes them to 299x299.
    """
    network = build_inception(device)
    model.eval()
    real, fake = [], []
    for batch, _ in loader:
        images = batch.to(device)
        real.append(_features(network, images))
        fake.append(_features(network, model(images).recon.clamp(0, 1)))
    real_features, fake_features = np.concatenate(real), np.concatenate(fake)
    return frechet_distance(
        real_features.mean(0),
        np.cov(real_features, rowvar=False),
        fake_features.mean(0),
        np.cov(fake_features, rowvar=False),
    )
