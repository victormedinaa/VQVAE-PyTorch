"""Command-line entry point: ``vqstudy smoke`` and ``vqstudy train``."""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from vqstudy.config import load_config
from vqstudy.trainer import train

DEFAULT_SMOKE_CONFIG = Path("configs/smoke.yaml")


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with its two subcommands."""
    parser = argparse.ArgumentParser(prog="vqstudy", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    smoke = commands.add_parser("smoke", help="train a few steps on random tensors")
    smoke.add_argument("--config", type=Path, default=DEFAULT_SMOKE_CONFIG, help="YAML run config")
    run = commands.add_parser("train", help="train from a YAML config")
    run.add_argument("--config", type=Path, required=True, help="YAML run config")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    try:
        result = train(load_config(args.config))
    except (FileNotFoundError, ValidationError) as error:
        logging.getLogger(__name__).error("%s", error)
        return 1
    logging.getLogger(__name__).info(
        "done train_mse=%.5f val_mse=%.5f", result.final_train_mse, result.val_mse
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
