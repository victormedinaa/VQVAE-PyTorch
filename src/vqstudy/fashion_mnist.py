"""Fashion-MNIST download with checksum verification and IDX parsing.

Files and MD5 sums are those published in the zalandoresearch/fashion-mnist README.
"""

import gzip
import hashlib
import logging
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

BASE_URL = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
MD5 = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
IMAGES_MAGIC = 2051
LABELS_MAGIC = 2049
HEADER_BYTES = 4
DOWNLOAD_TIMEOUT_SECONDS = 60
HASH_BLOCK_BYTES = 1 << 20


class ChecksumError(RuntimeError):
    """A downloaded or local file does not match the published MD5."""


def md5_of(path: Path) -> str:
    """Hex MD5 digest of a file."""
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        while block := handle.read(HASH_BLOCK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def fashion_mnist_dir(root: Path) -> Path:
    """Directory that holds the four archives under ``root``."""
    return root / "fashion-mnist"


def ensure_files(root: Path, download: bool) -> Path:
    """Return the archive directory, downloading missing files when allowed.

    Raises
    ------
    FileNotFoundError
        If a file is missing and ``download`` is false, or the download fails.
        The message names the URL for a manual download.
    ChecksumError
        If a file does not match its published MD5.
    """
    directory = fashion_mnist_dir(root)
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected in MD5.items():
        path = directory / name
        if not path.exists():
            fetch(name, path, download)
        if (actual := md5_of(path)) != expected:
            raise ChecksumError(f"{path}: md5 {actual} does not match published {expected}")
    return directory


def fetch(name: str, path: Path, download: bool) -> None:
    """Download one archive to ``path``."""
    url = BASE_URL + name
    if not download:
        raise FileNotFoundError(
            f"{path} is missing; run `vqstudy download` or fetch {url} into {path.parent}"
        )
    logger.info("downloading %s", url)
    try:
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            path.write_bytes(response.read())
    except (urllib.error.URLError, TimeoutError) as error:
        raise FileNotFoundError(
            f"could not download {url} ({error}); fetch it manually into {path.parent}"
        ) from error


def read_idx(path: Path, magic: int) -> np.ndarray:
    """Parse a gzipped IDX file into a uint8 array.

    Raises
    ------
    ValueError
        If the magic number does not match.
    """
    raw = gzip.decompress(path.read_bytes())
    if int.from_bytes(raw[:HEADER_BYTES], "big") != magic:
        raise ValueError(f"{path} is not an IDX file with magic {magic}")
    ndim = raw[3]
    shape = tuple(
        int.from_bytes(raw[HEADER_BYTES * (i + 1) : HEADER_BYTES * (i + 2)], "big")
        for i in range(ndim)
    )
    return np.frombuffer(raw, dtype=np.uint8, offset=HEADER_BYTES * (ndim + 1)).reshape(shape)


def load_split(directory: Path, train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(images, labels)`` as uint8 ``(N, 1, 28, 28)`` and int64 ``(N,)`` tensors."""
    prefix = "train" if train else "t10k"
    images = read_idx(directory / f"{prefix}-images-idx3-ubyte.gz", IMAGES_MAGIC)
    labels = read_idx(directory / f"{prefix}-labels-idx1-ubyte.gz", LABELS_MAGIC)
    return torch.from_numpy(images.copy()).unsqueeze(1), torch.from_numpy(labels.astype(np.int64))
