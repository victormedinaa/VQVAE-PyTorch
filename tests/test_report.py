from pathlib import Path

import numpy as np
import pytest

from vqstudy.analysis import RunRecord, load_runs
from vqstudy.report import GRID_CURVES, study_table, usage_grid_figure, variant_order

ROOT = Path(__file__).parent.parent
STEPS = np.array([50.0, 100.0])


def run(variant: str, size: int, seed: int, scale: float) -> RunRecord:
    curves = {"step": STEPS} | {key: scale * np.array([1.0, 2.0]) for key in GRID_CURVES}
    return RunRecord(variant, size, seed, curves, {})


@pytest.fixture
def records() -> list[RunRecord]:
    return [
        run(variant, size, seed, scale)
        for variant, scale in (("b", 1.0), ("ref", 10.0))
        for size in (8, 16)
        for seed in (0, 1)
    ]


def test_variant_order_puts_the_reference_first(records: list[RunRecord]) -> None:
    assert variant_order(records, "ref") == ["ref", "b"]
    assert variant_order(records, "absent") == ["b", "ref"]


def test_grid_has_one_row_per_curve_and_size(records: list[RunRecord]) -> None:
    axes = usage_grid_figure(records, "ref").axes
    assert len(axes) == len(GRID_CURVES) * 2 * 2
    labels = [axis.get_ylabel() for axis in axes[::2]]
    assert labels == [f"K={size}\n{key}" for size in (8, 16) for key in GRID_CURVES]
    assert axes[0].get_title() == "ref"


def test_panels_in_a_row_share_the_y_axis(records: list[RunRecord]) -> None:
    axes = usage_grid_figure(records, "ref").axes
    for left, right in zip(axes[::2], axes[1::2], strict=True):
        assert left.get_ylim() == right.get_ylim()
        assert left.get_ylim()[1] >= 20.0


def test_study_table_compares_against_the_named_reference() -> None:
    test = {"psnr": 20.0, "ssim": 0.5, "mse": 0.01, "perplexity": 4.0, "dead_codes": 2.0}
    records = [
        RunRecord(variant, 8, seed, {}, test | {"usage": usage + seed})
        for variant, usage in (("b", 0.5), ("ref", 0.25))
        for seed in (0, 1, 2)
    ]
    table = study_table(records, "ref").splitlines()
    assert "| usage vs ref | psnr vs ref |" in table[0]
    assert table[2].startswith("| b | 8 | 3 |")
    assert "+0.25 [+0.25, +0.25]" in table[2]
    assert table[3].endswith("| reference | reference |")


def test_committed_study_table_regenerates_from_the_committed_runs() -> None:
    study = ROOT / "results" / "study_cpu"
    expected = (study / "study_table.md").read_text()
    assert study_table(load_runs(study)) + "\n" == expected
