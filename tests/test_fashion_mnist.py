import gzip
import hashlib
from pathlib import Path

import numpy as np
import pytest

from vqstudy import fashion_mnist
from vqstudy.fashion_mnist import ChecksumError, ensure_files, md5_of, read_idx


def idx_bytes(array: np.ndarray, magic: int) -> bytes:
    header = magic.to_bytes(4, "big") + b"".join(s.to_bytes(4, "big") for s in array.shape)
    return gzip.compress(header + array.astype(np.uint8).tobytes())


def test_read_idx_round_trips_an_image_array(tmp_path: Path) -> None:
    images = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    path = tmp_path / "images.gz"
    path.write_bytes(idx_bytes(images, fashion_mnist.IMAGES_MAGIC))
    np.testing.assert_array_equal(read_idx(path, fashion_mnist.IMAGES_MAGIC), images)


def test_read_idx_rejects_a_wrong_magic_number(tmp_path: Path) -> None:
    path = tmp_path / "labels.gz"
    path.write_bytes(idx_bytes(np.zeros(3), fashion_mnist.LABELS_MAGIC))
    with pytest.raises(ValueError, match="magic"):
        read_idx(path, fashion_mnist.IMAGES_MAGIC)


def test_md5_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "blob"
    path.write_bytes(b"abc")
    assert md5_of(path) == hashlib.md5(b"abc", usedforsecurity=False).hexdigest()


def test_missing_files_without_download_name_the_url(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"fashion-mnist\.s3"):
        ensure_files(tmp_path, download=False)


def test_a_corrupt_file_fails_the_checksum(tmp_path: Path) -> None:
    directory = fashion_mnist.fashion_mnist_dir(tmp_path)
    directory.mkdir(parents=True)
    for name in fashion_mnist.MD5:
        (directory / name).write_bytes(b"corrupt")
    with pytest.raises(ChecksumError, match="does not match"):
        ensure_files(tmp_path, download=False)
