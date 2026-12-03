from pathlib import Path

import pytest
import yaml

from vqstudy.cli import main
from vqstudy.config import load_config

ROOT = Path(__file__).parent.parent
SMOKE = ROOT / "configs" / "smoke.yaml"


def write_run_config(tmp_path: Path, **overrides: object) -> Path:
    raw = yaml.safe_load(SMOKE.read_text())["base"]
    raw["train"]["steps"] = 4
    raw["train"]["log_every"] = 2
    raw["output_dir"] = str(tmp_path / "out")
    raw.update(overrides)
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_smoke_prints_one_line_per_variant(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = yaml.safe_load(SMOKE.read_text())
    raw["base"]["train"]["steps"] = 3
    raw["output_dir"] = str(tmp_path / "smoke")
    path = tmp_path / "smoke.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert main(["smoke", "--config", str(path)]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if "perplexity=" in line]
    assert len(lines) == 5
    assert {line.split("_K")[0] for line in lines} == {"vq", "ema", "restart", "factorized", "fsq"}


@pytest.mark.parametrize("variant", ["ema", "fsq"])
def test_train_writes_the_run_artifacts(tmp_path: Path, variant: str) -> None:
    config = write_run_config(tmp_path)
    args = ["train", "--config", str(config), "--variant", variant, "--codebook-size", "64"]
    assert main(args) == 0
    out = tmp_path / "out"
    for name in ("resolved_config.yaml", "run_metadata.json", "metrics.csv", "final.json"):
        assert (out / name).is_file()
    resolved = load_config(out / "resolved_config.yaml")
    assert resolved.model.quantizer.name == variant
    assert (out / "metrics.csv").read_text().splitlines()[0].startswith("step,recon_mse")


def test_report_writes_health_table_and_plot(tmp_path: Path) -> None:
    config = write_run_config(tmp_path)
    assert main(["train", "--config", str(config)]) == 0
    figures = tmp_path / "figures"
    assert main(["report", "--run", str(tmp_path / "out"), "--out", str(figures)]) == 0
    assert (figures / "out_health.md").is_file()
    assert (figures / "out_usage.png").is_file()


def test_missing_cifar10_reports_a_clear_error(tmp_path: Path) -> None:
    config = write_run_config(
        tmp_path,
        data={"name": "cifar10", "root": str(tmp_path / "none"), "download": False},
        model={"in_channels": 3, "image_size": 32},
    )
    assert main(["train", "--config", str(config)]) == 1


def test_missing_fashion_mnist_reports_a_clear_error(tmp_path: Path) -> None:
    config = write_run_config(
        tmp_path, data={"name": "fashion_mnist", "root": str(tmp_path / "none")}
    )
    assert main(["train", "--config", str(config)]) == 1


def test_config_rejects_image_size_not_divisible_by_the_downsampling(tmp_path: Path) -> None:
    config_path = tmp_path / "bad.yaml"
    config_path.write_text(yaml.safe_dump({"model": {"image_size": 30}}))
    with pytest.raises(ValueError, match="divisible"):
        load_config(config_path)


def test_same_seed_gives_identical_metrics(tmp_path: Path) -> None:
    first = write_run_config(tmp_path, output_dir=str(tmp_path / "a"))
    assert main(["train", "--config", str(first)]) == 0
    second = write_run_config(tmp_path, output_dir=str(tmp_path / "b"))
    assert main(["train", "--config", str(second)]) == 0

    def losses(directory: Path) -> list[str]:
        lines = (directory / "metrics.csv").read_text().splitlines()[1:]
        return [",".join(line.split(",")[:6]) for line in lines]

    assert losses(tmp_path / "a") == losses(tmp_path / "b")
