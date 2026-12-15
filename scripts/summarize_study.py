"""Write the mean and std table with paired effects against a reference variant as Markdown."""

import argparse
import logging
from pathlib import Path

from vqstudy.analysis import load_runs
from vqstudy.report import REFERENCE_VARIANT, study_table

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=Path("results/study_cpu"))
    parser.add_argument("--out", type=Path, default=Path("results/study_cpu/study_table.md"))
    parser.add_argument(
        "--reference",
        default=REFERENCE_VARIANT,
        help="variant the paired columns compare against (default: %(default)s)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.out.write_text(study_table(load_runs(args.study_dir), args.reference) + "\n")
    logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
