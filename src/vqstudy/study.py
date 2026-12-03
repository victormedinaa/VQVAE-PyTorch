"""Grid of runs over variants, codebook sizes and seeds, resumable by run."""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from vqstudy.config import DEFAULT_FSQ_LEVELS, QuantizerName, RunConfig, with_quantizer
from vqstudy.quantizers.base import CodebookInit
from vqstudy.trainer import RunResult, train

logger = logging.getLogger(__name__)

FINISHED_MARKER = "final.json"


class VariantSpec(BaseModel):
    """One column of the study: a quantiser, its init and an optional learning rate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    quantizer: QuantizerName
    init: CodebookInit = "uniform"
    learning_rate: float | None = Field(None, gt=0)


class StudyConfig(BaseModel):
    """Equal-budget grid: every variant runs at every codebook size and seed.

    ``base`` fixes the encoder, decoder, data, steps and batch size. A variant's
    ``learning_rate`` overrides the base one. Outputs go to
    ``output_dir/<variant>_K<size>_s<seed>/``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    base: RunConfig
    output_dir: Path
    variants: tuple[VariantSpec, ...]
    codebook_sizes: tuple[int, ...]
    seeds: tuple[int, ...]
    fsq_levels: dict[int, tuple[int, ...]] = DEFAULT_FSQ_LEVELS

    @model_validator(mode="after")
    def check_grid(self) -> Self:
        names = [variant.name for variant in self.variants]
        if len(set(names)) != len(names):
            raise ValueError("variant names must be unique")
        missing = [
            size
            for size in self.codebook_sizes
            if any(v.quantizer == "fsq" for v in self.variants) and size not in self.fsq_levels
        ]
        if missing:
            raise ValueError(f"fsq_levels has no entry for codebook sizes {missing}")
        return self


@dataclass(frozen=True)
class PlannedRun:
    """One cell of the grid with its fully resolved configuration."""

    name: str
    config: RunConfig

    @property
    def finished(self) -> bool:
        return (self.config.output_dir / FINISHED_MARKER).is_file()


def load_study(path: Path) -> StudyConfig:
    """Read and validate a study YAML file.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    pydantic.ValidationError
        If the contents do not match the schema.
    """
    return StudyConfig.model_validate(yaml.safe_load(path.read_text()))


def plan(study: StudyConfig) -> list[PlannedRun]:
    """Expand the grid in the order variant, codebook size, seed."""
    runs = []
    for variant in study.variants:
        for size in study.codebook_sizes:
            for seed in study.seeds:
                name = f"{variant.name}_K{size}_s{seed}"
                config = with_quantizer(
                    study.base,
                    variant.quantizer,
                    size,
                    init=variant.init,
                    fsq_levels=study.fsq_levels.get(size, ()),
                )
                train_settings = config.train.model_copy(
                    update={
                        "seed": seed,
                        "learning_rate": variant.learning_rate or config.train.learning_rate,
                    }
                )
                config = config.model_copy(
                    update={"train": train_settings, "output_dir": study.output_dir / name}
                )
                runs.append(PlannedRun(name, config))
    return runs


def run_study(study: StudyConfig, on_result: Callable[[str, RunResult], None] | None = None) -> int:
    """Run every unfinished cell of the grid and return how many were run.

    A cell counts as finished when its ``final.json`` exists, so an interrupted
    study resumes at the first unfinished cell and a partial cell restarts from
    step 0.
    """
    runs = plan(study)
    executed = 0
    for index, run in enumerate(runs, start=1):
        if run.finished:
            logger.info("[%d/%d] skip %s", index, len(runs), run.name)
            continue
        started = time.perf_counter()
        result = train(run.config)
        executed += 1
        logger.info(
            "[%d/%d] done %s in %.0f s test_psnr=%.2f usage=%.3f",
            index,
            len(runs),
            run.name,
            time.perf_counter() - started,
            result.test.psnr,
            result.test.usage,
        )
        if on_result is not None:
            on_result(run.name, result)
    return executed
