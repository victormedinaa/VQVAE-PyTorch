"""Figures and tables for one run or a whole study."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from vqstudy.analysis import (
    TABLE_METRICS,
    RunRecord,
    metric_values,
    paired_comparison,
    read_curves,
    select,
)

REFERENCE_VARIANT = "vq"
HEALTH_COLUMNS = ("usage", "perplexity", "dead_codes", "encoder_to_code", "code_to_encoder")
FIGURE_DPI = 150


def health_table(run: Path) -> str:
    """Markdown table of the logged health columns at the first, middle and last logged step."""
    curves = read_curves(run / "metrics.csv")
    picks = sorted({0, len(curves["step"]) // 2, len(curves["step"]) - 1})
    header = "| step | " + " | ".join(HEALTH_COLUMNS) + " |"
    lines = [header, "|" + "---|" * (len(HEALTH_COLUMNS) + 1)]
    for index in picks:
        cells = [f"{curves[name][index]:.4g}" for name in HEALTH_COLUMNS]
        lines.append(f"| {int(curves['step'][index])} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_run_usage(run: Path, out: Path) -> None:
    """Usage fraction and perplexity against step for one run."""
    curves = read_curves(run / "metrics.csv")
    figure = Figure(figsize=(9, 3.2))
    left, right = figure.subplots(1, 2)
    left.plot(curves["step"], curves["usage"])
    left.set_xlabel("step")
    left.set_ylabel("fraction of codes used")
    left.set_ylim(0, 1.02)
    right.plot(curves["step"], curves["perplexity"])
    right.set_xlabel("step")
    right.set_ylabel("perplexity")
    figure.tight_layout()
    figure.savefig(out, dpi=FIGURE_DPI)


def write_run_report(run: Path, out_dir: Path) -> list[Path]:
    """Write the health table, usage plot and reconstruction grid of ``run`` into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = run.name
    table = out_dir / f"{stem}_health.md"
    table.write_text(health_table(run) + "\n")
    usage = out_dir / f"{stem}_usage.png"
    plot_run_usage(run, usage)
    grid = out_dir / f"{stem}_reconstructions.png"
    grid.write_bytes((run / "reconstructions.png").read_bytes())
    return [table, usage, grid]


def band(runs: list[RunRecord], key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Step axis plus mean, min and max across seeds of curve ``key``."""
    length = min(len(r.curves[key]) for r in runs)
    stack = np.stack([r.curves[key][:length] for r in runs])
    return runs[0].curves["step"][:length], stack.mean(0), stack.min(0), stack.max(0)


def plot_usage_grid(records: list[RunRecord], out: Path) -> None:
    """Variants by codebook sizes; usage and perplexity curves with mean and min-max band."""
    variants = list(dict.fromkeys(r.variant for r in records))
    sizes = sorted({r.size for r in records})
    figure = Figure(figsize=(2.6 * len(variants), 2.2 * 2 * len(sizes)))
    axes = figure.subplots(2 * len(sizes), len(variants), squeeze=False, sharex=True)
    for column, variant in enumerate(variants):
        for row, size in enumerate(sizes):
            runs = select(records, variant, size)
            for offset, key in enumerate(("usage", "perplexity")):
                axis = axes[2 * row + offset][column]
                if runs:
                    steps, mean, low, high = band(runs, key)
                    axis.plot(steps, mean)
                    axis.fill_between(steps, low, high, alpha=0.25)
                if row == 0 and offset == 0:
                    axis.set_title(variant)
                if column == 0:
                    axis.set_ylabel(f"K={size}\n{key}")
    figure.supxlabel("training step")
    figure.tight_layout()
    figure.savefig(out, dpi=FIGURE_DPI)


def study_table(records: list[RunRecord]) -> str:
    """Markdown table of mean +- std of test metrics and paired effects against plain VQ."""
    columns = [*TABLE_METRICS, "usage vs vq", "psnr vs vq"]
    lines = ["| variant | K | n | " + " | ".join(columns) + " |", "|" + "---|" * (len(columns) + 3)]
    variants = list(dict.fromkeys(r.variant for r in records))
    for variant in variants:
        for size in sorted({r.size for r in records}):
            runs = select(records, variant, size)
            if not runs:
                continue
            cells = [_mean_std_cell(runs, m) for m in TABLE_METRICS]
            cells += [_effect_cell(records, variant, size, m) for m in ("usage", "psnr")]
            lines.append(f"| {variant} | {size} | {len(runs)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _mean_std_cell(runs: list[RunRecord], metric: str) -> str:
    values = np.array(metric_values(runs, metric))
    spread = values.std(ddof=1) if len(values) > 1 else float("nan")
    return f"{values.mean():.4g} +- {spread:.2g}"


def _effect_cell(records: list[RunRecord], variant: str, size: int, metric: str) -> str:
    if variant == REFERENCE_VARIANT:
        return "reference"
    runs, reference = select(records, variant, size), select(records, REFERENCE_VARIANT, size)
    if [r.seed for r in runs] != [r.seed for r in reference] or not runs:
        return "n/a"
    comparison = paired_comparison(metric_values(runs, metric), metric_values(reference, metric))
    low, high = comparison.interval
    return f"{comparison.effect:+.3g} [{low:+.3g}, {high:+.3g}], d_z {comparison.standardized:+.2f}"
