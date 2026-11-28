"""Where a run happened: versions, machine, device, git commit, seed, and load average."""

from __future__ import annotations

import os
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Literal

from jabara.bench import _cpu_model
from jabara_experiments.common.config import Frozen

REPO = Path(__file__).resolve().parents[3]
PACKAGES = ("jabara", "torch", "transformers", "safetensors", "numpy", "zstandard", "zipnn", "pydantic")
# Paths whose changes can change a number; `git_dirty` reports uncommitted changes under them.
SOURCE_PATHS = ("src", "scripts", "config", "pyproject.toml", "uv.lock")

Device = Literal["cpu", "mps", "cuda"]


class RunEnvironment(Frozen):
    """Recorded once, when a run starts. `device_name` is the GPU name for `cuda` and `None` otherwise (`mps` runs on
    the CPU's own GPU, named by `cpu_model`). `git_dirty` is true when files under `SOURCE_PATHS` differ from
    `git_commit`, untracked files included."""

    started_at: str
    python: str
    platform: str
    machine: str
    cpu_model: str | None
    cpu_count: int | None
    packages: dict[str, str]
    device: Device
    device_name: str | None
    git_commit: str
    git_dirty: bool
    seed: int | None
    load_average_1m: float | None


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def run_environment(device: Device, seed: int | None) -> RunEnvironment:
    """The environment of a run on `device` seeded with `seed` (`None` for a run that draws no random numbers)."""
    import torch

    return RunEnvironment(
        started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        python=platform.python_version(),
        platform=platform.platform(),
        machine=platform.machine(),
        cpu_model=_cpu_model(),
        cpu_count=os.cpu_count(),
        packages={name: version(name) for name in PACKAGES},
        device=device,
        device_name=torch.cuda.get_device_name(device) if device == "cuda" else None,
        git_commit=_git("rev-parse", "HEAD"),
        git_dirty=bool(_git("status", "--porcelain", "--", *SOURCE_PATHS)),
        seed=seed,
        load_average_1m=os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
    )
