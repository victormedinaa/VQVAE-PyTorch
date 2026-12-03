"""Aggregation of finished study runs: curves, tables and paired comparisons."""

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

RUN_NAME = re.compile(r"^(?P<variant>.+)_K(?P<size>\d+)_s(?P<seed>\d+)$")
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
CONFIDENCE = 0.95
TABLE_METRICS = ("psnr", "ssim", "mse", "perplexity", "usage", "dead_codes")


@dataclass(frozen=True)
class RunRecord:
    """Curves and final test metrics of one finished run."""

    variant: str
    size: int
    seed: int
    curves: dict[str, np.ndarray]
    test: dict[str, float]


def read_curves(path: Path) -> dict[str, np.ndarray]:
    """Read a ``metrics.csv`` into float arrays; empty cells become ``NaN``."""
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        key: np.array([float(row[key]) if row[key] else np.nan for row in rows]) for key in rows[0]
    }


def load_runs(directory: Path) -> list[RunRecord]:
    """Load every finished run under ``directory``; unfinished runs are skipped.

    Raises
    ------
    FileNotFoundError
        If no finished run exists.
    """
    records = []
    for final in sorted(directory.glob("*/final.json")):
        match = RUN_NAME.match(final.parent.name)
        if match is None:
            continue
        test = json.loads(final.read_text())["test"]
        records.append(
            RunRecord(
                match["variant"],
                int(match["size"]),
                int(match["seed"]),
                read_curves(final.parent / "metrics.csv"),
                test,
            )
        )
    if not records:
        raise FileNotFoundError(f"no finished runs under {directory}")
    return records


def select(records: list[RunRecord], variant: str, size: int) -> list[RunRecord]:
    """Runs of one variant and codebook size, ordered by seed."""
    chosen = [r for r in records if r.variant == variant and r.size == size]
    return sorted(chosen, key=lambda r: r.seed)


def mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (``ddof=1``; ``NaN`` for a single value)."""
    array = np.array(values)
    std = float(array.std(ddof=1)) if len(array) > 1 else float("nan")
    return float(array.mean()), std


@dataclass(frozen=True)
class PairedComparison:
    """Paired difference of one metric against a reference, matched by seed.

    ``effect`` is the mean of ``variant - reference`` over seeds, ``interval`` a
    percentile bootstrap interval of that mean, and ``standardized`` the mean
    divided by the standard deviation of the differences (Cohen's d_z).
    """

    effect: float
    interval: tuple[float, float]
    standardized: float
    n: int


def paired_comparison(
    variant: list[float], reference: list[float], resamples: int = BOOTSTRAP_RESAMPLES
) -> PairedComparison:
    """Bootstrap the mean paired difference over seeds.

    Raises
    ------
    ValueError
        If the lists differ in length or are empty.
    """
    if len(variant) != len(reference) or not variant:
        raise ValueError("paired samples must be non-empty and of equal length")
    diffs = np.array(variant) - np.array(reference)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = rng.choice(diffs, size=(resamples, len(diffs)), replace=True).mean(axis=1)
    tail = (1 - CONFIDENCE) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    spread = float(diffs.std(ddof=1)) if len(diffs) > 1 else float("nan")
    standardized = float(diffs.mean() / spread) if spread and np.isfinite(spread) else float("nan")
    return PairedComparison(
        float(diffs.mean()), (float(low), float(high)), standardized, len(diffs)
    )


def metric_values(runs: list[RunRecord], metric: str) -> list[float]:
    """Final test ``metric`` of each run, in seed order."""
    return [r.test[metric] for r in runs]


def best_learning_rates(directory: Path) -> dict[str, float]:
    """Learning rate with the lowest mean validation MSE for each quantiser in a sweep.

    Each run directory needs ``resolved_config.yaml`` and ``final.json``. Test
    metrics are never read, so the choice cannot leak the test set.

    Raises
    ------
    FileNotFoundError
        If no finished run exists.
    """
    scores: dict[tuple[str, float], list[float]] = {}
    for final in sorted(directory.glob("*/final.json")):
        config = yaml.safe_load((final.parent / "resolved_config.yaml").read_text())
        key = (config["model"]["quantizer"]["name"], float(config["train"]["learning_rate"]))
        scores.setdefault(key, []).append(json.loads(final.read_text())["val"]["mse"])
    if not scores:
        raise FileNotFoundError(f"no finished runs under {directory}")
    best: dict[str, tuple[float, float]] = {}
    for (name, rate), values in scores.items():
        mean = float(np.mean(values))
        if name not in best or mean < best[name][1]:
            best[name] = (rate, mean)
    return {name: rate for name, (rate, _) in best.items()}
