"""Datasets and loaders. Images are in [0, 1] with no further normalisation."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import datasets, transforms

from vqstudy.config import DataConfig, ModelConfig
from vqstudy.fashion_mnist import ensure_files, load_split

ImageLoader = DataLoader[tuple[torch.Tensor, ...]]
SAMPLE_FILE = "fashion_mnist_512.npz"
SAMPLE_TRAIN = 384
SAMPLE_VAL = 64
UINT8_MAX = 255.0


@dataclass(frozen=True)
class Loaders:
    """Disjoint training, validation and test loaders yielding ``(images, labels)``."""

    train: ImageLoader
    val: ImageLoader
    test: ImageLoader


def build_loaders(data: DataConfig, model: ModelConfig, seed: int) -> Loaders:
    """Build the three loaders for ``data.name``.

    Raises
    ------
    FileNotFoundError
        If the dataset is missing and ``data.download`` is false, or a download fails.
    ChecksumError
        If Fashion-MNIST files fail the published MD5 check.
    """
    generator = torch.Generator().manual_seed(seed)
    if data.name == "random":
        train, val, test = _random_sets(data, model, generator)
    elif data.name == "cifar10":
        train, val, test = _cifar10_sets(data)
    elif data.name == "fashion_mnist":
        train, val, test = _fashion_mnist_sets(data)
    else:
        train, val, test = _sample_sets(data.root)
    return Loaders(
        train=DataLoader(train, data.batch_size, shuffle=True, drop_last=True, generator=generator),
        val=DataLoader(val, data.batch_size),
        test=DataLoader(test, data.batch_size),
    )


def _holdout(
    dataset: Dataset[tuple[torch.Tensor, ...]], length: int, val_size: int
) -> tuple[Dataset[tuple[torch.Tensor, ...]], Dataset[tuple[torch.Tensor, ...]]]:
    if not 0 < val_size < length:
        raise ValueError(f"val_size must be in (0, {length}), got {val_size}")
    cut = length - val_size
    return Subset(dataset, range(cut)), Subset(dataset, range(cut, length))


def _random_sets(
    data: DataConfig, model: ModelConfig, generator: torch.Generator
) -> tuple[Dataset[tuple[torch.Tensor, ...]], ...]:
    shape = (data.num_random_images, model.in_channels, model.image_size, model.image_size)
    images = torch.rand(shape, generator=generator)
    dataset = TensorDataset(images, torch.zeros(len(images), dtype=torch.long))
    return dataset, dataset, dataset


def _cifar10_sets(
    data: DataConfig,
) -> tuple[Dataset[tuple[torch.Tensor, ...]], ...]:
    transform = transforms.ToTensor()
    try:
        full = datasets.CIFAR10(data.root, True, transform, download=data.download)
        test = datasets.CIFAR10(data.root, False, transform, download=data.download)
    except RuntimeError as error:
        raise FileNotFoundError(
            f"CIFAR-10 not found under {data.root}; set data.download: true to fetch it"
        ) from error
    train, val = _holdout(full, len(full), data.val_size)
    return train, val, test


def _to_unit_range(images: torch.Tensor, labels: torch.Tensor) -> TensorDataset:
    return TensorDataset(images.float() / UINT8_MAX, labels)


def _fashion_mnist_sets(
    data: DataConfig,
) -> tuple[Dataset[tuple[torch.Tensor, ...]], ...]:
    directory = ensure_files(data.root, data.download)
    full = _to_unit_range(*load_split(directory, train=True))
    test = _to_unit_range(*load_split(directory, train=False))
    train, val = _holdout(full, len(full), data.val_size)
    return train, val, test


def _sample_sets(root: Path) -> tuple[Dataset[tuple[torch.Tensor, ...]], ...]:
    path = root / "sample" / SAMPLE_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; it ships with the repository under data/sample"
        )
    with np.load(path) as archive:
        images, labels = torch.from_numpy(archive["images"]), torch.from_numpy(archive["labels"])
    full = _to_unit_range(images, labels.long())
    cut = SAMPLE_TRAIN + SAMPLE_VAL
    return (
        Subset(full, range(SAMPLE_TRAIN)),
        Subset(full, range(SAMPLE_TRAIN, cut)),
        Subset(full, range(cut, len(full))),
    )
