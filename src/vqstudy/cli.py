"""Command-line entry point: smoke, train, study, report and download."""

import argparse
import logging
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from vqstudy.config import QUANTIZER_NAMES, RunConfig, load_config, with_quantizer
from vqstudy.fashion_mnist import ChecksumError, ensure_files
from vqstudy.report import write_run_report
from vqstudy.study import load_study, run_study
from vqstudy.trainer import RunResult, train

DEFAULT_SMOKE_CONFIG = Path("configs/smoke.yaml")
DEFAULT_FIGURES = Path("docs/figures")
EXPECTED_ERRORS = (FileNotFoundError, ValidationError, ChecksumError)

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with its subcommands."""
    parser = argparse.ArgumentParser(prog="vqstudy", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    smoke = commands.add_parser("smoke", help="train every quantiser for a few steps")
    smoke.add_argument("--config", type=Path, default=DEFAULT_SMOKE_CONFIG, help="study YAML")
    run = commands.add_parser("train", help="train one run from a YAML config")
    run.add_argument("--config", type=Path, required=True, help="run YAML")
    run.add_argument("--variant", choices=QUANTIZER_NAMES, help="override the quantiser")
    run.add_argument("--codebook-size", type=int, help="override the codebook size K")
    run.add_argument("--seed", type=int, help="override the seed")
    run.add_argument("--data-dir", type=Path, help="override the data root")
    run.add_argument("--output-dir", type=Path, help="override the output directory")
    study = commands.add_parser("study", help="run a resumable grid of runs")
    study.add_argument("--config", type=Path, required=True, help="study YAML")
    study.add_argument("--data-dir", type=Path, help="override the data root")
    report = commands.add_parser("report", help="write health table and figures for a run")
    report.add_argument("--run", type=Path, required=True, help="run output directory")
    report.add_argument("--out", type=Path, default=DEFAULT_FIGURES, help="figure directory")
    download = commands.add_parser("download", help="fetch Fashion-MNIST and verify checksums")
    download.add_argument("--data-dir", type=Path, default=Path("data"), help="data root")
    return parser


def apply_overrides(config: RunConfig, args: argparse.Namespace) -> RunConfig:
    """Apply the optional command-line overrides to a run config."""
    quantizer = config.model.quantizer
    if args.variant or args.codebook_size:
        config = with_quantizer(
            config,
            args.variant or quantizer.name,
            args.codebook_size or quantizer.num_embeddings,
            init=quantizer.init if (args.variant or quantizer.name) == "vq" else "uniform",
        )
    updates: dict[str, object] = {}
    if args.seed is not None:
        updates["train"] = config.train.model_copy(update={"seed": args.seed})
    if args.data_dir is not None:
        updates["data"] = config.data.model_copy(update={"root": args.data_dir})
    if args.output_dir is not None:
        updates["output_dir"] = args.output_dir
    return config.model_copy(update=updates)


def _log_result(result: RunResult) -> None:
    logger.info(
        "done train_mse=%.5f test_mse=%.5f test_psnr=%.2f test_perplexity=%.1f test_usage=%.3f",
        result.final_train_mse,
        result.test.mse,
        result.test.psnr,
        result.test.perplexity,
        result.test.usage,
    )


def _smoke_line(name: str, result: RunResult) -> None:
    print(
        f"{name:<20} train_mse={result.final_train_mse:.5f} "
        f"perplexity={result.test.perplexity:.2f} usage={result.test.usage:.3f}"
    )


def dispatch(args: argparse.Namespace) -> None:
    """Execute the parsed subcommand."""
    if args.command == "smoke":
        with tempfile.TemporaryDirectory() as scratch:
            study = load_study(args.config).model_copy(update={"output_dir": Path(scratch)})
            run_study(study, on_result=_smoke_line)
    elif args.command == "train":
        _log_result(train(apply_overrides(load_config(args.config), args)))
    elif args.command == "study":
        study = load_study(args.config)
        if args.data_dir is not None:
            data = study.base.data.model_copy(update={"root": args.data_dir})
            study = study.model_copy(update={"base": study.base.model_copy(update={"data": data})})
        run_study(study)
    elif args.command == "report":
        for path in write_run_report(args.run, args.out):
            logger.info("wrote %s", path)
    else:
        ensure_files(args.data_dir, download=True)
        logger.info("Fashion-MNIST verified under %s", args.data_dir)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    try:
        dispatch(args)
    except EXPECTED_ERRORS as error:
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
