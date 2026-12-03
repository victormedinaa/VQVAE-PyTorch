"""Pydantic run configuration loaded from YAML."""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from vqstudy.encoder import DOWNSAMPLE_FACTOR

CIFAR10_CHANNELS = 3
CIFAR10_IMAGE_SIZE = 32


class ModelConfig(BaseModel):
    """Architecture and quantiser hyperparameters."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    in_channels: int = Field(3, gt=0)
    image_size: int = Field(32, gt=0)
    hidden_channels: int = Field(128, ge=2)
    residual_hidden_channels: int = Field(32, gt=0)
    num_residual_layers: int = Field(2, ge=0)
    embedding_dim: int = Field(64, gt=0)
    num_embeddings: int = Field(512, gt=1)
    commitment_cost: float = Field(0.25, ge=0)

    @model_validator(mode="after")
    def check_image_size(self) -> Self:
        if self.image_size % DOWNSAMPLE_FACTOR:
            raise ValueError(f"image_size must be divisible by {DOWNSAMPLE_FACTOR}")
        return self


class DataConfig(BaseModel):
    """Dataset selection. ``random`` produces uniform noise images for smoke runs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Literal["random", "cifar10"] = "cifar10"
    root: Path = Path("data")
    batch_size: int = Field(128, gt=0)
    num_workers: int = Field(0, ge=0)
    num_random_images: int = Field(64, gt=0)
    download: bool = False


class TrainConfig(BaseModel):
    """Optimisation budget and logging cadence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    steps: int = Field(1000, gt=0)
    learning_rate: float = Field(1e-3, gt=0)
    log_every: int = Field(100, gt=0)
    seed: int = 0
    device: str = "cpu"


class RunConfig(BaseModel):
    """Complete description of one run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: ModelConfig = ModelConfig()
    data: DataConfig = DataConfig()
    train: TrainConfig = TrainConfig()
    output_dir: Path = Path("results/run")

    @model_validator(mode="after")
    def check_data_matches_model(self) -> Self:
        if self.data.name == "cifar10" and (
            self.model.in_channels != CIFAR10_CHANNELS
            or self.model.image_size != CIFAR10_IMAGE_SIZE
        ):
            raise ValueError(
                f"cifar10 needs in_channels={CIFAR10_CHANNELS}, image_size={CIFAR10_IMAGE_SIZE}"
            )
        return self


def load_config(path: Path) -> RunConfig:
    """Read and validate a YAML file.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    pydantic.ValidationError
        If the contents do not match the schema.
    """
    return RunConfig.model_validate(yaml.safe_load(path.read_text()))
