"""Pydantic run configuration loaded from YAML."""

import math
from pathlib import Path
from typing import Literal, Self, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from vqstudy.quantizers.base import CodebookInit

DATASET_SHAPES = {
    "cifar10": (3, 32),
    "fashion_mnist": (1, 28),
    "fashion_mnist_sample": (1, 28),
}

QuantizerName = Literal["vq", "ema", "restart", "factorized", "fsq"]
QUANTIZER_NAMES = get_args(QuantizerName)
MIN_FSQ_LEVEL = 3


class QuantizerConfig(BaseModel):
    """Quantiser choice and its hyperparameters.

    ``num_embeddings`` is the codebook size K. For ``fsq`` it must equal the
    product of ``fsq_levels``. ``init`` applies to plain VQ only; it is the
    init-scale ablation.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: QuantizerName = "vq"
    num_embeddings: int = Field(512, gt=1)
    commitment_cost: float = Field(0.25, ge=0)
    init: CodebookInit = "uniform"
    ema_decay: float = Field(0.99, gt=0, lt=1)
    ema_epsilon: float = Field(1e-5, gt=0)
    restart_decay: float = Field(0.99, gt=0, lt=1)
    restart_threshold: float = Field(0.01, gt=0)
    code_dim: int = Field(8, gt=0)
    fsq_levels: tuple[int, ...] = ()

    @model_validator(mode="after")
    def check_variant_fields(self) -> Self:
        if self.init != "uniform" and self.name != "vq":
            raise ValueError("init other than uniform is only defined for the vq quantiser")
        if self.name != "fsq":
            return self
        if not self.fsq_levels or min(self.fsq_levels) < MIN_FSQ_LEVEL:
            raise ValueError(f"fsq needs fsq_levels with every level >= {MIN_FSQ_LEVEL}")
        if math.prod(self.fsq_levels) != self.num_embeddings:
            raise ValueError("product of fsq_levels must equal num_embeddings")
        return self


class ModelConfig(BaseModel):
    """Architecture: encoder and decoder size plus the quantiser."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    in_channels: int = Field(3, gt=0)
    image_size: int = Field(32, gt=0)
    hidden_channels: int = Field(128, ge=2)
    residual_hidden_channels: int = Field(32, gt=0)
    num_residual_layers: int = Field(2, ge=0)
    num_downsamples: int = Field(2, ge=1)
    embedding_dim: int = Field(64, gt=0)
    quantizer: QuantizerConfig = QuantizerConfig()

    @model_validator(mode="after")
    def check_image_size(self) -> Self:
        factor = 2**self.num_downsamples
        if self.image_size % factor:
            raise ValueError(f"image_size must be divisible by {factor}")
        return self


class DataConfig(BaseModel):
    """Dataset selection.

    ``random`` produces uniform noise images for smoke runs. ``fashion_mnist_sample``
    uses the committed 512-image subset under ``data/sample`` and needs no download.
    Training, validation and test sets are disjoint: the last ``val_size`` training
    images are held out for validation and the official test set is used only for the
    final evaluation.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Literal["random", "cifar10", "fashion_mnist", "fashion_mnist_sample"] = "cifar10"
    root: Path = Path("data")
    batch_size: int = Field(128, gt=0)
    num_workers: int = Field(0, ge=0)
    num_random_images: int = Field(64, gt=0)
    val_size: int = Field(5000, gt=0)
    download: bool = False


class TrainConfig(BaseModel):
    """Optimisation budget and logging cadence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    steps: int = Field(1000, gt=0)
    learning_rate: float = Field(1e-3, gt=0)
    log_every: int = Field(100, gt=0)
    seed: int = 0
    device: str = "cpu"


class EvalConfig(BaseModel):
    """Optional evaluation extras. ``fid`` needs the ``fid`` dependency group."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fid: bool = False


class RunConfig(BaseModel):
    """Complete description of one run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: ModelConfig = ModelConfig()
    data: DataConfig = DataConfig()
    train: TrainConfig = TrainConfig()
    evaluation: EvalConfig = EvalConfig()
    output_dir: Path = Path("results/run")

    @model_validator(mode="after")
    def check_data_matches_model(self) -> Self:
        expected = DATASET_SHAPES.get(self.data.name)
        actual = (self.model.in_channels, self.model.image_size)
        if expected is not None and actual != expected:
            raise ValueError(
                f"{self.data.name} needs in_channels={expected[0]}, image_size={expected[1]}"
            )
        if self.evaluation.fid and self.data.name != "cifar10":
            raise ValueError("rFID is only supported for cifar10")
        return self


DEFAULT_FSQ_LEVELS: dict[int, tuple[int, ...]] = {
    64: (4, 4, 4),
    512: (8, 8, 8),
    1024: (8, 8, 4, 4),
    8192: (8, 8, 8, 4, 4),
}


def with_quantizer(
    config: RunConfig,
    name: QuantizerName,
    num_embeddings: int,
    init: CodebookInit = "uniform",
    fsq_levels: tuple[int, ...] = (),
) -> RunConfig:
    """Copy ``config`` with another quantiser and codebook size.

    For ``fsq`` the levels default to the table ``DEFAULT_FSQ_LEVELS``.

    Raises
    ------
    ValueError
        If ``fsq`` is requested for a size with no levels.
    """
    levels = fsq_levels or (DEFAULT_FSQ_LEVELS.get(num_embeddings, ()) if name == "fsq" else ())
    quantizer = config.model.quantizer.model_copy(
        update={
            "name": name,
            "num_embeddings": num_embeddings,
            "init": init,
            "fsq_levels": levels,
        }
    )
    quantizer = QuantizerConfig.model_validate(quantizer.model_dump())
    model = config.model.model_copy(update={"quantizer": quantizer})
    return config.model_copy(update={"model": model})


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
