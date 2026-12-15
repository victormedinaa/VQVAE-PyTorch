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
GRID_CURVES = ("usage", "perplexity", "dead_codes")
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


def variant_order(records: list[RunRecord], reference: str) -> list[str]:
    """Variant names in first-seen order, with ``reference`` first when present."""
    variants = list(dict.fromkeys(r.variant for r in records))
    if reference in variants:
        variants.remove(reference)
        variants.insert(0, reference)
    return variants


def usage_grid_figure(records: list[RunRecord], reference: str = REFERENCE_VARIANT) -> Figure:
    """Variants by codebook sizes; one row per curve in ``GRID_CURVES`` and size.

    Each panel shows the mean over seeds and the min-max band. Panels in a row
    share their y-axis, so variants are compared on one scale.
    """
    variants = variant_order(records, reference)
    sizes = sorted({r.size for r in records})
    rows = len(GRID_CURVES) * len(sizes)
    figure = Figure(figsize=(2.6 * len(variants), 2.0 * rows))
    axes = figure.subplots(rows, len(variants), squeeze=False, sharex=True, sharey="row")
    for column, variant in enumerate(variants):
        for block, size in enumerate(sizes):
            runs = select(records, variant, size)
            for offset, key in enumerate(GRID_CURVES):
                axis = axes[len(GRID_CURVES) * block + offset][column]
                if runs:
                    steps, mean, low, high = band(runs, key)
                    axis.plot(steps, mean)
                    axis.fill_between(steps, low, high, alpha=0.25)
                if block == 0 and offset == 0:
                    axis.set_title(variant)
                if column == 0:
                    axis.set_ylabel(f"K={size}\n{key}")
    figure.supxlabel("training step")
    figure.tight_layout()
    return figure


def plot_usage_grid(
    records: list[RunRecord], out: Path, reference: str = REFERENCE_VARIANT
) -> None:
    """Save :func:`usage_grid_figure` to ``out``."""
    usage_grid_figure(records, reference).savefig(out, dpi=FIGURE_DPI)


def study_table(records: list[RunRecord], reference: str = REFERENCE_VARIANT) -> str:
    """Markdown table of mean +- std of test metrics and paired effects against ``reference``.

    Variants appear in first-seen order. The paired cells are described in
    :func:`vqstudy.analysis.paired_comparison`.
    """
    columns = [*TABLE_METRICS, f"usage vs {reference}", f"psnr vs {reference}"]
    lines = ["| variant | K | n | " + " | ".join(columns) + " |", "|" + "---|" * (len(columns) + 3)]
    variants = list(dict.fromkeys(r.variant for r in records))
    for variant in variants:
        for size in sorted({r.size for r in records}):
            runs = select(records, variant, size)
            if not runs:
                continue
            cells = [_mean_std_cell(runs, m) for m in TABLE_METRICS]
            pair = (variant, reference)
            cells += [_effect_cell(records, pair, size, m) for m in ("usage", "psnr")]
            lines.append(f"| {variant} | {size} | {len(runs)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _mean_std_cell(runs: list[RunRecord], metric: str) -> str:
    values = np.array(metric_values(runs, metric))
    spread = values.std(ddof=1) if len(values) > 1 else float("nan")
    return f"{values.mean():.4g} +- {spread:.2g}"


def _effect_cell(records: list[RunRecord], pair: tuple[str, str], size: int, metric: str) -> str:
    variant, reference = pair
    if variant == reference:
        return "reference"
    runs, baseline = select(records, variant, size), select(records, reference, size)
    if [r.seed for r in runs] != [r.seed for r in baseline] or not runs:
        return "n/a"
    comparison = paired_comparison(metric_values(runs, metric), metric_values(baseline, metric))
    low, high = comparison.interval
    return f"{comparison.effect:+.3g} [{low:+.3g}, {high:+.3g}], d_z {comparison.standardized:+.2f}"
