"""Where a run happened: versions, machine, device, git commit, seed, and load average."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import distributions, version
from pathlib import Path
from typing import Literal

import jabara
from jabara.bench import _cpu_model
from jabara_experiments.common.config import Frozen

REPO = Path(__file__).resolve().parents[3]  # the root that holds src/jabara_experiments
PACKAGES = (
    "jabara",
    "torch",
    "transformers",
    "accelerate",
    "lightning",
    "tokenizers",
    "safetensors",
    "numpy",
    "zstandard",
    "zipnn",
    "pydantic",
)
# Paths whose changes can change a number; `git_dirty` reports uncommitted changes under them.
SOURCE_PATHS = ("src", "scripts", "config", "pyproject.toml", "uv.lock")

Device = Literal["cpu", "mps", "cuda"]


class RunEnvironment(Frozen):
    """Recorded once, when a run starts. `packages` holds the versions of `PACKAGES` and of every installed
    `nvidia-*` distribution (the CUDA libraries torch loads on Linux). `device_name` and `cuda_driver` are the GPU
    name and the driver version `nvidia-smi` reports for `cuda`, and `None` otherwise (`mps` runs on the CPU's own
    GPU, named by `cpu_model`). `torch_threads` is `torch.get_num_threads()`, the CPU thread count of torch's own
    kernels, which changes the order of floating-point sums. The PyTorch switches that decide whether a CUDA run can
    repeat its numbers, as they stood when the run started: `deterministic_algorithms`
    (`torch.are_deterministic_algorithms_enabled()`), `cudnn_benchmark`, `cudnn_deterministic`,
    `cublas_workspace_config` (the `CUBLAS_WORKSPACE_CONFIG` environment variable), and `float32_matmul_precision`
    (`"highest"` keeps FP32 matmuls off TF32). `git_dirty` is true when files under `SOURCE_PATHS` differ from
    `git_commit`, untracked files included. `code_sha256` is `code_fingerprint()`.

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
    cuda_driver: str | None
    torch_threads: int
    deterministic_algorithms: bool
    cudnn_benchmark: bool
    cudnn_deterministic: bool
    cublas_workspace_config: str | None
    float32_matmul_precision: str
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


def git(*args: str) -> subprocess.CompletedProcess[bytes]:
    """`git *args` run in the repository. It does not raise when git fails: the caller reads `returncode`."""
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, check=False)


def _git(*args: str) -> str:
    done = git(*args)
    if done.returncode != 0:
        raise RuntimeError(
            f"{REPO}: `git {' '.join(args)}` failed ({done.stderr.decode(errors='replace').strip()}). A stage records the git commit "
            "of the code it ran and refuses to run without one, so run it from a git checkout of the repository at "
            "one commit, not from a copy or an archive of the files"
        )
    return done.stdout.decode().strip()


def _require_recorded_repository() -> None:
    """Refuse to start unless this code is the working tree of the repository whose commit a run records.

    `git rev-parse HEAD` answers for whichever repository encloses `REPO`, so a copy of the tree inside another
    repository (a home directory under git, a vendored directory) would record that repository's commit and a clean
    flag for code it does not hold. The report would refuse such a result, but only after the run's time is spent."""
    toplevel = Path(_git("rev-parse", "--show-toplevel")).resolve()
    paths = (Path(__file__).resolve(), Path(jabara.__file__).resolve())
    required = (
        f"{REPO}: the experiment code must be the working tree of the git repository whose commit is recorded: the "
        f"top level `git rev-parse --show-toplevel` reports must be {REPO}, the root that holds src/jabara_experiments "
        "and src/jabara, and both packages must be tracked at that commit. Run the stage from a git checkout (or a "
        "git worktree) of the repository, not from a copy of the files placed inside another repository"
    )
    if toplevel != REPO or not all(toplevel in p.parents for p in paths):
        raise RuntimeError(f"{required}. `git rev-parse --show-toplevel` reports {toplevel}")
    for path in paths:
        if git("cat-file", "-e", f"HEAD:{path.relative_to(toplevel).as_posix()}").returncode != 0:
            raise RuntimeError(
                f"{required}. {path.relative_to(toplevel)} is not tracked at that commit (it is untracked or ignored)"
            )


def _cuda_driver() -> str:
    # One driver serves every GPU of a machine, so the first line is the driver of the GPU the run uses.
    cmd = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines()[0].strip()


def package_versions() -> dict[str, str]:
    """Versions of `PACKAGES` and of every installed `nvidia-*` distribution."""
    nvidia = {d.metadata["Name"]: d.version for d in distributions() if d.metadata["Name"].startswith("nvidia-")}
    return {**{name: version(name) for name in PACKAGES}, **dict(sorted(nvidia.items()))}


def code_fingerprint() -> str:
    """SHA-256 over the Python sources under `src/` (paths and contents) and `package_versions()`: what a number can
    depend on besides its config and inputs, committed or not."""
    h = hashlib.sha256()
    for path in sorted((REPO / "src").rglob("*.py")):
        h.update(f"{path.relative_to(REPO)}\0".encode())
        h.update(path.read_bytes())
    h.update(json.dumps(package_versions(), sort_keys=True).encode())
    return h.hexdigest()


def run_environment(device: Device, seed: int | None) -> RunEnvironment:
    """The environment of a run on `device` seeded with `seed` (`None` for a run that draws no random numbers)."""
    import torch

    _require_recorded_repository()
    return RunEnvironment(
        started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        python=platform.python_version(),
        platform=platform.platform(),
        machine=platform.machine(),
        cpu_model=_cpu_model(),
        cpu_count=os.cpu_count(),
        packages=package_versions(),
        device=device,
        device_name=torch.cuda.get_device_name(device) if device == "cuda" else None,
        cuda_driver=_cuda_driver() if device == "cuda" else None,
        torch_threads=torch.get_num_threads(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        git_commit=_git("rev-parse", "HEAD"),
        git_dirty=bool(_git("status", "--porcelain", "--", *SOURCE_PATHS)),
        code_sha256=code_fingerprint(),
        seed=seed,
        load_average_1m=os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
    )
