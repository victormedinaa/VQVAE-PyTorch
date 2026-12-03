"""Step-based training of a VQ-VAE with per-step health logging."""

import json
import logging
import random
import time
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
import yaml
from torch.nn.functional import mse_loss
from torchvision.utils import save_image

from vqstudy.config import RunConfig
from vqstudy.data import ImageLoader, build_loaders
from vqstudy.evaluation import EvalResult, evaluate
from vqstudy.fid import reconstruction_fid
from vqstudy.health import CodeCounter, CodeObservation, health_report
from vqstudy.metrics_log import MetricsWriter, StepMetrics
from vqstudy.model import VQVAE, ModelOutput
from vqstudy.provenance import write_provenance

logger = logging.getLogger(__name__)

GRID_IMAGES = 8


@dataclass(frozen=True)
class RunResult:
    """Outcome of one run: last training MSE, held-out metrics and timing."""

    final_train_mse: float
    val: EvalResult
    test: EvalResult
    seconds_per_step: float
    train_seconds: float
    rfid: float | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "final_train_mse": self.final_train_mse,
            "val": self.val.as_dict(),
            "test": self.test.as_dict(),
            "seconds_per_step": self.seconds_per_step,
            "train_seconds": self.train_seconds,
            "rfid": self.rfid,
        }


def set_seed(seed: int) -> None:
    """Seed ``random``, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)


def reconstruction_loss(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Plain mean squared error between images in [0, 1], with no variance scaling."""
    return mse_loss(recon, target)


def _cycle(loader: ImageLoader) -> Iterator[torch.Tensor]:
    while True:
        for images, _ in loader:
            yield images


def _row(
    step: int, mse: float, output: ModelOutput, counter: CodeCounter, seconds: float
) -> StepMetrics:
    quantizer = output.quantizer
    observation = CodeObservation(quantizer.indices, quantizer.latents, quantizer.codebook)
    report = health_report(counter.counts, observation)
    return StepMetrics(
        step=step,
        recon_mse=mse,
        quantizer_loss=quantizer.total_loss.item(),
        perplexity=report.perplexity,
        usage=report.usage,
        dead_codes=report.dead_codes,
        encoder_to_code=report.encoder_to_code,
        code_to_encoder=report.code_to_encoder,
        seconds=seconds,
    )


def _fit(
    model: VQVAE,
    config: RunConfig,
    loader: ImageLoader,
    device: torch.device,
    writer: MetricsWriter,
) -> tuple[float, float]:
    settings = config.train
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    batches = _cycle(loader)
    counter = CodeCounter(model.num_codes)
    mse, elapsed = float("nan"), 0.0
    model.train()
    for step in range(1, settings.steps + 1):
        images = next(batches).to(device)
        started = time.perf_counter()
        output = model(images)
        recon_loss = reconstruction_loss(output.recon, images)
        optimizer.zero_grad()
        (recon_loss + output.quantizer.total_loss).backward()
        optimizer.step()
        elapsed += time.perf_counter() - started
        mse = recon_loss.item()
        counter.add(output.quantizer.indices)
        if step % settings.log_every == 0 or step == settings.steps:
            row = _row(step, mse, output, counter, elapsed)
            writer.write(row)
            counter.reset()
            logger.info(
                "step=%d mse=%.5f perplexity=%.2f usage=%.3f dead=%d",
                step,
                row.recon_mse,
                row.perplexity,
                row.usage,
                row.dead_codes,
            )
    return mse, elapsed


@torch.no_grad()
def _save_reconstructions(
    model: VQVAE, loader: ImageLoader, device: torch.device, config: RunConfig
) -> None:
    model.eval()
    images = next(iter(loader))[0][:GRID_IMAGES].to(device)
    recon = model(images).recon
    grid = torch.cat([images, recon.clamp(0, 1)])
    save_image(grid, config.output_dir / "reconstructions.png", nrow=len(images))


def train(config: RunConfig) -> RunResult:
    """Train for ``config.train.steps`` steps, evaluate and write outputs.

    ``config.output_dir`` receives ``resolved_config.yaml``, ``run_metadata.json``,
    ``metrics.csv`` (one row per ``log_every`` steps), ``reconstructions.png``
    (originals above reconstructions, test images) and ``final.json``. Training
    uses only the training split; ``final.json`` holds validation and test metrics.
    The final file is written last, so its presence marks a finished run.
    """
    settings = config.train
    set_seed(settings.seed)
    device = torch.device(settings.device)
    loaders = build_loaders(config.data, config.model, settings.seed)
    model = VQVAE(config.model).to(device)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    (config.output_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config.model_dump(mode="json"))
    )
    write_provenance(config.output_dir / "run_metadata.json", settings.seed)
    with MetricsWriter(config.output_dir / "metrics.csv") as writer:
        mse, elapsed = _fit(model, config, loaders.train, device, writer)
    result = RunResult(
        final_train_mse=mse,
        val=evaluate(model, loaders.val, device),
        test=evaluate(model, loaders.test, device),
        seconds_per_step=elapsed / settings.steps,
        train_seconds=elapsed,
        rfid=_maybe_rfid(model, loaders.test, device, config),
    )
    _save_reconstructions(model, loaders.test, device, config)
    (config.output_dir / "final.json").write_text(json.dumps(result.as_dict(), indent=2))
    return result


def _maybe_rfid(
    model: VQVAE, loader: ImageLoader, device: torch.device, config: RunConfig
) -> float | None:
    if not config.evaluation.fid:
        return None
    return reconstruction_fid(model, loader, device)
