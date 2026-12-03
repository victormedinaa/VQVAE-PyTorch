"""Write the committed 512-image Fashion-MNIST subset used by the offline demo."""

import argparse
from pathlib import Path

import numpy as np

from vqstudy.fashion_mnist import ensure_files, load_split

SAMPLE_SIZE = 512


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/sample/fashion_mnist_512.npz"))
    args = parser.parse_args()
    images, labels = load_split(ensure_files(args.data_dir, download=True), train=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out, images=images[:SAMPLE_SIZE].numpy(), labels=labels[:SAMPLE_SIZE].numpy()
    )


if __name__ == "__main__":
    main()
