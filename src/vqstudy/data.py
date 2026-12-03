"""Datasets and loaders. Images are in [0, 1] with no further normalisation."""

import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from vqstudy.config import DataConfig, ModelConfig

ImageLoader = DataLoader[tuple[torch.Tensor, ...]]


def build_loaders(
    data: DataConfig, model: ModelConfig, seed: int
) -> tuple[ImageLoader, ImageLoader]:
    """Return ``(train, validation)`` loaders yielding ``(images, labels)``.

    Raises
    ------
    FileNotFoundError
        If CIFAR-10 is missing under ``data.root`` and ``data.download`` is false.
    """
    if data.name == "random":
        return _random_loaders(data, model, seed)
    return _cifar10_loaders(data, seed)


def _random_loaders(
    data: DataConfig, model: ModelConfig, seed: int
) -> tuple[ImageLoader, ImageLoader]:
    generator = torch.Generator().manual_seed(seed)
    shape = (data.num_random_images, model.in_channels, model.image_size, model.image_size)
    images = torch.rand(shape, generator=generator)
    labels = torch.zeros(len(images), dtype=torch.long)
    dataset = TensorDataset(images, labels)
    train = DataLoader(dataset, data.batch_size, shuffle=True, generator=generator)
    return train, DataLoader(dataset, data.batch_size)


def _cifar10_loaders(data: DataConfig, seed: int) -> tuple[ImageLoader, ImageLoader]:
    transform = transforms.ToTensor()
    try:
        train_set = datasets.CIFAR10(data.root, True, transform, download=data.download)
        val_set = datasets.CIFAR10(data.root, False, transform, download=data.download)
    except RuntimeError as error:
        raise FileNotFoundError(
            f"CIFAR-10 not found under {data.root}; set data.download: true to fetch it"
        ) from error
    generator = torch.Generator().manual_seed(seed)
    train = DataLoader(
        train_set,
        data.batch_size,
        shuffle=True,
        num_workers=data.num_workers,
        generator=generator,
    )
    val = DataLoader(val_set, data.batch_size, num_workers=data.num_workers)
    return train, val
