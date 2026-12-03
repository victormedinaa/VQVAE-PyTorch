"""Print the learning rate per quantiser with the lowest validation MSE in a sweep."""

import argparse
from pathlib import Path

import yaml

from vqstudy.analysis import best_learning_rates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-dir", type=Path, default=Path("results/lr_sweep_cpu"))
    args = parser.parse_args()
    print(yaml.safe_dump(best_learning_rates(args.sweep_dir)))


if __name__ == "__main__":
    main()
