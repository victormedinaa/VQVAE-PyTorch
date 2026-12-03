from pathlib import Path

import torch

from vqstudy.config import DataConfig, ModelConfig
from vqstudy.data import build_loaders

ROOT = Path(__file__).parent.parent
MODEL = ModelConfig(in_channels=1, image_size=28)


def test_sample_subset_is_small_and_splits_are_disjoint() -> None:
    sample = ROOT / "data" / "sample" / "fashion_mnist_512.npz"
    assert sample.stat().st_size < 1_000_000
    loaders = build_loaders(DataConfig(name="fashion_mnist_sample", root=ROOT / "data"), MODEL, 0)
    sizes = [len(loader.dataset) for loader in (loaders.train, loaders.val, loaders.test)]  # type: ignore[arg-type]
    assert sum(sizes) == 512
    splits = [
        torch.cat([b for b, _ in loader]) for loader in (loaders.train, loaders.val, loaders.test)
    ]
    assert splits[0].min() >= 0
    assert splits[0].max() <= 1
    fingerprints = [{img.numpy().tobytes() for img in split} for split in splits]
    assert not fingerprints[0] & fingerprints[1]
    assert not fingerprints[0] & fingerprints[2]
    assert not fingerprints[1] & fingerprints[2]


def test_training_loader_is_deterministic_under_a_seed() -> None:
    config = DataConfig(name="fashion_mnist_sample", root=ROOT / "data", batch_size=32)
    first = next(iter(build_loaders(config, MODEL, 3).train))[0]
    second = next(iter(build_loaders(config, MODEL, 3).train))[0]
    torch.testing.assert_close(first, second)
