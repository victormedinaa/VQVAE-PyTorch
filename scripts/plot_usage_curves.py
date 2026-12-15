"""Plot mean and min-max usage, perplexity and dead-code curves per variant and codebook size."""

import argparse
import logging
from pathlib import Path

from vqstudy.analysis import load_runs
from vqstudy.report import REFERENCE_VARIANT, plot_usage_grid

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=Path("results/study_cpu"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures/usage_curves.png"))
    parser.add_argument(
        "--reference",
        default=REFERENCE_VARIANT,
        help="variant drawn in the first column (default: %(default)s)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plot_usage_grid(load_runs(args.study_dir), args.out, args.reference)
    logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
