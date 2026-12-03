from pathlib import Path

import pytest
import yaml

from vqstudy.cli import main
from vqstudy.config import load_config

SMOKE = Path(__file__).parent.parent / "configs" / "smoke.yaml"


def test_smoke_config_runs_end_to_end(tmp_path: Path) -> None:
    raw = yaml.safe_load(SMOKE.read_text())
    raw["output_dir"] = str(tmp_path / "out")
    raw["train"]["steps"] = 3
    config_path = tmp_path / "smoke.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    assert main(["smoke", "--config", str(config_path)]) == 0
    assert (tmp_path / "out" / "resolved_config.yaml").is_file()
    assert (tmp_path / "out" / "reconstructions.png").is_file()


def test_missing_cifar10_reports_a_clear_error(tmp_path: Path) -> None:
    raw = yaml.safe_load(SMOKE.read_text())
    raw["data"] = {"name": "cifar10", "root": str(tmp_path / "none"), "download": False}
    raw["model"] = {"in_channels": 3, "image_size": 32}
    raw["output_dir"] = str(tmp_path / "out")
    config_path = tmp_path / "cifar.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    assert main(["train", "--config", str(config_path)]) == 1


def test_config_rejects_image_size_not_divisible_by_four(tmp_path: Path) -> None:
    config_path = tmp_path / "bad.yaml"
    config_path.write_text(yaml.safe_dump({"model": {"image_size": 30}}))
    with pytest.raises(ValueError, match="divisible"):
        load_config(config_path)
