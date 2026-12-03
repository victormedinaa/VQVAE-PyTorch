"""Run provenance: git revision, seed and package versions."""

import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path

PACKAGES = ("vqstudy", "torch", "torchvision", "numpy", "pydantic")
UNKNOWN = "unknown"


def git_sha() -> str:
    """Current commit hash, or ``unknown`` outside a git checkout."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return UNKNOWN
    return completed.stdout.strip()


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
    """Write ``run_metadata.json`` with the revision, seed, Python and package versions."""
    record = {
        "git_sha": git_sha(),
        "seed": seed,
        "python": platform.python_version(),
        "packages": package_versions(),
    }
    path.write_text(json.dumps(record, indent=2))
