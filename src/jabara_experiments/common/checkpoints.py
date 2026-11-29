"""What the training stages share: the checkpoint layout, the steps that save one, the pinned download, and the CUDA
determinism switches.

A checkpoint is a directory `step-NNNNNN/` holding `model.safetensors` (safetensors keeps one name of tensors that
share storage, such as tied embeddings) and `optimizer.pt` (`torch.save` of a dict of optimizer `state_dict`s, keyed
by optimizer name).
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

from jabara_experiments.common.config import Frozen
from jabara_experiments.common.environment import RunEnvironment
from jabara_experiments.common.results import sha256_file

if TYPE_CHECKING:
    import torch

MODEL_FILE = "model.safetensors"
OPTIMIZER_FILE = "optimizer.pt"


class CheckpointFile(Frozen):
    name: str
    bytes: int
    sha256: str


class Checkpoint(Frozen):
    step: int
    files: list[CheckpointFile]


def checkpoint_dir(out_dir: Path, step: int) -> Path:
    return out_dir / f"step-{step:06d}"


def save_steps(steps: int, saves: int) -> list[int]:
    """The steps after which a run of `steps` steps saves its `saves` checkpoints. Raises `ValueError` unless `saves`
    divides `steps`: every delta then pairs checkpoints the same number of steps apart."""
    if steps % saves:
        raise ValueError(f"steps ({steps}) must be a multiple of saves ({saves})")
    return [steps * i // saves for i in range(1, saves + 1)]


def check_checkpoint_steps(checkpoints: list[Checkpoint], steps: list[int]) -> None:
    """Raise `ValueError` unless `checkpoints` are those of the save steps `steps`, in order."""
    if [c.step for c in checkpoints] != steps:
        raise ValueError(f"checkpoints at {[c.step for c in checkpoints]}, config saves at {steps}")


def checkpoint_files(out_dir: Path, checkpoints: list[Checkpoint]) -> dict[Path, str]:
    """Every file of `checkpoints` under `out_dir`, with the SHA-256 recorded for it."""
    return {checkpoint_dir(out_dir, c.step) / f.name: f.sha256 for c in checkpoints for f in c.files}


def save_checkpoint(model: torch.nn.Module, opts: dict[str, torch.optim.Optimizer], out: Path) -> list[CheckpointFile]:
    import torch
    from safetensors.torch import save_model

    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{MODEL_FILE}.tmp"
    save_model(model, str(tmp))
    tmp.replace(out / MODEL_FILE)
    tmp = out / f"{OPTIMIZER_FILE}.tmp"
    torch.save({name: opt.state_dict() for name, opt in opts.items()}, tmp)
    tmp.replace(out / OPTIMIZER_FILE)
    return [
        CheckpointFile(name=f, bytes=(out / f).stat().st_size, sha256=sha256_file(out / f))
        for f in (MODEL_FILE, OPTIMIZER_FILE)
    ]


def fetch_pinned(url: str, path: Path, sha256: str) -> None:
    """Download `url` to `path`. The download is written beside `path` and gets its name only when its SHA-256 is
    `sha256`; otherwise it is deleted and `ValueError` raised."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".download")
    urllib.request.urlretrieve(url, tmp)
    found = sha256_file(tmp)
    if found != sha256:
        tmp.unlink()
        raise ValueError(f"{tmp}: SHA-256 {found} differs from the pinned {sha256}")
    tmp.replace(path)


def deterministic_cuda() -> None:
    """The switches PyTorch's reproducibility notes name for CUDA, set before the first CUDA kernel runs."""
    import torch

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")


def expected_bit_reproducible(environment: RunEnvironment) -> bool:
    """Whether two runs of one config in `environment` are expected to write identical losses and checkpoint files.
    cpu: yes, and the tests check it. mps: no, two runs diverge within a few steps. cuda: yes when every switch
    `deterministic_cuda` sets was on, on the same GPU model, driver, and library versions, as PyTorch's
    reproducibility notes describe; this is not yet verified on the cluster."""
    if environment.device != "cuda":
        return environment.device == "cpu"
    return (
        environment.deterministic_algorithms
        and environment.cudnn_deterministic
        and not environment.cudnn_benchmark
        and environment.cublas_workspace_config == ":4096:8"
        and environment.float32_matmul_precision == "highest"
    )
