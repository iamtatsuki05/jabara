"""Where a run happened: versions, machine, device, git commit, seed, and load average."""

from __future__ import annotations

import hashlib
import json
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
PACKAGES = ("jabara", "torch", "transformers", "tokenizers", "safetensors", "numpy", "zstandard", "zipnn", "pydantic")
# Paths whose changes can change a number; `git_dirty` reports uncommitted changes under them.
SOURCE_PATHS = ("src", "scripts", "config", "pyproject.toml", "uv.lock")

Device = Literal["cpu", "mps", "cuda"]


class RunEnvironment(Frozen):
    """Recorded once, when a run starts. `device_name` is the GPU name for `cuda` and `None` otherwise (`mps` runs on
    the CPU's own GPU, named by `cpu_model`). `torch_threads` is `torch.get_num_threads()`, the CPU thread count of
    torch's own kernels, which changes the order of floating-point sums. `git_dirty` is true when files under
    `SOURCE_PATHS` differ from `git_commit`, untracked files included. `code_sha256` is `code_fingerprint()`.

    Every field except `VOLATILE` can change a number a run writes, so `identity()` (all other fields) is part of
    the run key."""

    started_at: str
    python: str
    platform: str
    machine: str
    cpu_model: str | None
    cpu_count: int | None
    packages: dict[str, str]
    device: Device
    device_name: str | None
    torch_threads: int
    git_commit: str
    git_dirty: bool
    code_sha256: str
    seed: int | None
    load_average_1m: float | None

    def identity(self) -> str:
        """The fields that can change a number, as canonical JSON."""
        return self.model_dump_json(exclude=set(VOLATILE))


# When the run started, the machine's load, and which commit holds the code: they describe a run without changing
# what it computes (`code_sha256` covers the code itself).
VOLATILE = ("started_at", "load_average_1m", "git_commit", "git_dirty")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def code_fingerprint() -> str:
    """SHA-256 over the Python sources under `src/` (paths and contents) and the versions of `PACKAGES`: what a
    number can depend on besides its config and inputs, committed or not."""
    h = hashlib.sha256()
    for path in sorted((REPO / "src").rglob("*.py")):
        h.update(f"{path.relative_to(REPO)}\0".encode())
        h.update(path.read_bytes())
    h.update(json.dumps({name: version(name) for name in PACKAGES}, sort_keys=True).encode())
    return h.hexdigest()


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
        torch_threads=torch.get_num_threads(),
        git_commit=_git("rev-parse", "HEAD"),
        git_dirty=bool(_git("status", "--porcelain", "--", *SOURCE_PATHS)),
        code_sha256=code_fingerprint(),
        seed=seed,
        load_average_1m=os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
    )
