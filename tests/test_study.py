import json
from pathlib import Path

import pytest
import yaml

from vqstudy.analysis import best_learning_rates, load_runs, paired_comparison
from vqstudy.report import plot_usage_grid, study_table
from vqstudy.study import StudyConfig, load_study, plan, run_study

ROOT = Path(__file__).parent.parent


def tiny_study(tmp_path: Path, seeds: list[int]) -> StudyConfig:
    raw = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text())
    raw["base"]["train"]["steps"] = 6
    raw["base"]["train"]["log_every"] = 3
    raw["seeds"] = seeds
    raw["output_dir"] = str(tmp_path)
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_study(path)


def test_plan_covers_the_grid_with_distinct_outputs(tmp_path: Path) -> None:
    runs = plan(tiny_study(tmp_path, [0, 1]))
    assert len(runs) == 10
    assert len({run.config.output_dir for run in runs}) == 10
    fsq = next(run for run in runs if run.name == "fsq_K64_s1")
    assert fsq.config.model.quantizer.fsq_levels == (4, 4, 4)
    assert fsq.config.train.seed == 1


def test_study_files_in_repo_validate() -> None:
    for name in ("study_cpu.yaml", "lr_sweep_cpu.yaml", "init_ablation_cpu.yaml", "smoke.yaml"):
        study = load_study(ROOT / "configs" / name)
        assert len(plan(study)) > 0


def test_study_cpu_is_the_documented_grid() -> None:
    study = load_study(ROOT / "configs" / "study_cpu.yaml")
    assert len(plan(study)) == 45
    assert study.codebook_sizes == (512, 1024, 8192)
    assert study.seeds == (0, 1, 2)
    assert set(study.fsq_levels) >= {512, 1024, 8192}


def test_duplicate_variant_names_are_rejected(tmp_path: Path) -> None:
    study = tiny_study(tmp_path, [0])
    with pytest.raises(ValueError, match="unique"):
        StudyConfig.model_validate(
            study.model_dump(mode="json") | {"variants": [{"name": "a", "quantizer": "vq"}] * 2}
        )


def test_resume_skips_finished_runs_and_summary_reads_them(tmp_path: Path) -> None:
    study = tiny_study(tmp_path, [0, 1])
    assert run_study(study) == 10
    stamp = (tmp_path / "vq_K64_s0" / "final.json").stat().st_mtime_ns
    assert run_study(study) == 0
    assert (tmp_path / "vq_K64_s0" / "final.json").stat().st_mtime_ns == stamp
    (tmp_path / "ema_K64_s1" / "final.json").unlink()
    assert run_study(study) == 1
    records = load_runs(tmp_path)
    assert len(records) == 10
    table = study_table(records)
    assert "| fsq | 64 | 2 |" in table
    assert "reference" in table
    figure = tmp_path / "usage.png"
    plot_usage_grid(records, figure)
    assert figure.is_file()


def test_paired_comparison_on_hand_computed_differences() -> None:
    result = paired_comparison([3.0, 5.0, 7.0], [1.0, 1.0, 1.0])
    assert result.effect == pytest.approx(4.0)
    assert result.standardized == pytest.approx(4.0 / 2.0)
    low, high = result.interval
    assert 2.0 <= low <= 4.0 <= high <= 6.0
    assert result.n == 3


def test_paired_comparison_rejects_unequal_samples() -> None:
    with pytest.raises(ValueError, match="equal length"):
        paired_comparison([1.0, 2.0], [1.0])


def test_learning_rate_selection_uses_validation_mse_only(tmp_path: Path) -> None:
    for name, rate, val, test in [("a", 0.001, 0.5, 0.1), ("b", 0.003, 0.2, 0.9)]:
        run = tmp_path / f"vq_lr{name}_K64_s0"
        run.mkdir()
        config = {"model": {"quantizer": {"name": "vq"}}, "train": {"learning_rate": rate}}
        (run / "resolved_config.yaml").write_text(yaml.safe_dump(config))
        (run / "final.json").write_text(json.dumps({"val": {"mse": val}, "test": {"mse": test}}))
    assert best_learning_rates(tmp_path) == {"vq": 0.003}
