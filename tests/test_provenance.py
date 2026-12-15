import json
import subprocess
from pathlib import Path

import pytest

from vqstudy.provenance import UNKNOWN, write_provenance

GIT_IDENTITY = ("-c", "user.name=test", "-c", "user.email=test@example.com")


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *GIT_IDENTITY, *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    git(path, "init", "-q")
    (path / ".gitignore").write_text("ignored/\n")
    (path / "tracked.txt").write_text("a\n")
    git(path, "add", ".")
    git(path, "commit", "-q", "-m", "init")
    monkeypatch.chdir(path)
    return path


def record(tmp_path: Path) -> dict[str, object]:
    out = tmp_path / "run_metadata.json"
    write_provenance(out, seed=3)
    loaded: dict[str, object] = json.loads(out.read_text())
    return loaded


def test_clean_checkout(repo: Path, tmp_path: Path) -> None:
    (repo / "ignored").mkdir()
    (repo / "ignored" / "run.json").write_text("{}")
    meta = record(tmp_path)
    assert meta["tracked_files_clean"] is True
    assert meta["untracked_present"] is False
    assert meta["seed"] == 3
    assert len(str(meta["git_sha"])) == 40


def test_modified_tracked_file(repo: Path, tmp_path: Path) -> None:
    (repo / "tracked.txt").write_text("b\n")
    meta = record(tmp_path)
    assert meta["tracked_files_clean"] is False
    assert meta["untracked_present"] is False


def test_untracked_file_leaves_tracked_state_clean(repo: Path, tmp_path: Path) -> None:
    (repo / "new.txt").write_text("c\n")
    meta = record(tmp_path)
    assert meta["tracked_files_clean"] is True
    assert meta["untracked_present"] is True


def test_outside_a_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    outside = tmp_path / "plain"
    outside.mkdir()
    monkeypatch.chdir(outside)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    meta = record(tmp_path)
    assert meta["git_sha"] == UNKNOWN
    assert meta["tracked_files_clean"] is None
    assert meta["untracked_present"] is None
