"""Run provenance: git revision, working-tree state, seed and package versions."""

import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path

PACKAGES = ("vqstudy", "torch", "torchvision", "numpy", "pydantic")
UNKNOWN = "unknown"
UNTRACKED_PREFIX = "??"


def _git(*args: str) -> str | None:
    try:
        completed = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return completed.stdout


def git_sha() -> str:
    """Current commit hash, or ``unknown`` outside a git checkout."""
    output = _git("rev-parse", "HEAD")
    return UNKNOWN if output is None else output.strip()


def tracked_files_clean() -> bool | None:
    """Whether tracked files match ``HEAD``, or ``None`` outside a git checkout.

    Untracked files are ignored here, so a run directory being written does not
    count as a change; :func:`untracked_present` reports them separately.
    """
    output = _git("status", "--porcelain", "--untracked-files=no")
    return None if output is None else output.strip() == ""


def untracked_present() -> bool | None:
    """Whether untracked, non-ignored files exist, or ``None`` outside a git checkout."""
    output = _git("status", "--porcelain", "--untracked-files=normal")
    if output is None:
        return None
    return any(line.startswith(UNTRACKED_PREFIX) for line in output.splitlines())


def package_versions() -> dict[str, str]:
    """Installed versions of the packages that determine numerical results."""
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = UNKNOWN
    return versions


def write_provenance(path: Path, seed: int) -> None:
    """Write ``run_metadata.json`` with the revision, tree state, seed and versions.

    ``tracked_files_clean`` and ``untracked_present`` are ``null`` outside a git
    checkout.
    """
    record = {
        "git_sha": git_sha(),
        "tracked_files_clean": tracked_files_clean(),
        "untracked_present": untracked_present(),
        "seed": seed,
        "python": platform.python_version(),
        "packages": package_versions(),
    }
    path.write_text(json.dumps(record, indent=2))
