"""Train torchvision's `resnet18` with SGD and momentum in FP32 and save weights and optimizer state at evenly spaced
steps, in the layout `jabara_experiments.llm.compare` reads.

Each checkpoint is a directory `step-NNNNNN/` holding `model.safetensors` and `optimizer.pt`, written by the same
`_save` as the language-model stage: the whole `state_dict` of the model (parameters, BatchNorm running statistics,
and `num_batches_tracked`), and `torch.save` of `{"sgd": optimizer.state_dict()}`. The compare stage names their
roles: every tensor of `model.safetensors` is `weight`, and `OptimizerSchema` gives each momentum buffer the role
`momentum`.
Batches come from a generator seeded by `(seed, step)`, so a step's batch does not depend on the steps before it.
There are no data-loader workers and no augmentation: the images of a batch are a fixed function of the data, the
seed, and the step.
"""

from __future__ import annotations

import hashlib
import logging
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

import numpy as np
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt, model_validator

from jabara_experiments.common.config import Frozen
from jabara_experiments.common.environment import Device, run_environment
from jabara_experiments.common.results import RunResult, finished, run_key, sha256_file, write_result
from jabara_experiments.llm.train import (
    RESULT_FILE,
    Checkpoint,
    _deterministic_cuda,
    _save,
    checkpoint_dir,
    expected_bit_reproducible,
)

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

CLASSES = 10
IMAGE_SIZE = 32
CIFAR10_FILE = "cifar-10-python.tar.gz"
# The per-channel mean and standard deviation of the CIFAR-10 training images that most CIFAR code uses. They are
# constants, not recomputed from the data, so a synthetic run normalises the same way.
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


class Cifar10(Frozen):
    kind: Literal["cifar10"]
    url: str = Field(description="Where the archive is downloaded from when it is missing under root.")
    sha256: str = Field(
        pattern="^[0-9a-f]{64}$", description=f"SHA-256 that `{CIFAR10_FILE}` must have; checked before any use."
    )
    root: Path = Field(description=f"Directory that holds `{CIFAR10_FILE}` and the batches extracted from it.")


class Synthetic(Frozen):
    kind: Literal["synthetic"]
    images: PositiveInt = Field(description="Images drawn uniformly at random from the seed, with random labels.")


class VisionTrainConfig(Frozen):
    data: Annotated[Cifar10 | Synthetic, Field(discriminator="kind")] = Field(
        description="`cifar10`: the 50000 training images of CIFAR-10. `synthetic`: random 32 by 32 images, for the "
        "smoke run."
    )
    optimizer: Literal["sgd"] = Field(description="torch.optim.SGD with momentum on every parameter.")
    steps: PositiveInt = Field(description="Optimizer steps.")
    saves: PositiveInt = Field(description="Checkpoints, saved every steps / saves steps; must divide steps.")
    device: Device = Field(description="Device that runs the training.")
    seed: int = Field(description="Seed of the weight initialisation, of the synthetic images, and of the batches.")
    batch_size: PositiveInt = Field(description="Images per step, drawn without repeats from the data.")
    lr: PositiveFloat = Field(description="Learning rate of the first lr_step_size steps.")
    momentum: NonNegativeFloat = Field(description="SGD momentum.")
    weight_decay: NonNegativeFloat = Field(description="L2 weight decay of every parameter, BatchNorm's included.")
    lr_step_size: PositiveInt = Field(description="The learning rate is multiplied by lr_gamma every this many steps.")
    lr_gamma: PositiveFloat = Field(description="Factor of the step learning-rate schedule.")
    out_dir: Path = Field(description="Directory of the checkpoints and train.json.")

    @model_validator(mode="after")
    def _consistent(self) -> VisionTrainConfig:
        # Every delta then pairs checkpoints the same number of steps apart.
        if self.steps % self.saves:
            raise ValueError(f"steps ({self.steps}) must be a multiple of saves ({self.saves})")
        if isinstance(self.data, Synthetic) and self.batch_size > self.data.images:
            raise ValueError(f"batch_size ({self.batch_size}) exceeds the {self.data.images} synthetic images")
        return self

    @property
    def save_steps(self) -> list[int]:
        return [self.steps * i // self.saves for i in range(1, self.saves + 1)]


class DataRecord(Frozen):
    """`archive_sha256` is that of the CIFAR-10 archive (`None` for synthetic images). `data_sha256` is the SHA-256 of
    the image bytes (N, 32, 32, 3, uint8) followed by the label bytes (N, int64, little-endian) the run trained on."""

    kind: Literal["cifar10", "synthetic"]
    images: int
    archive_sha256: str | None
    data_sha256: str


class VisionTrainResult(RunResult):
    """`loss[i]` is the mean cross-entropy of the batch of step `i + 1`, before that step's update, and
    `learning_rate[i]` the learning rate that step used. `parameters` counts parameter elements.
    `cudnn_conv_fp32_precision` is the setting `torch.backends.cudnn.conv.fp32_precision` had during the run (`None`
    off CUDA, where it has no effect). `expected_bit_reproducible` is
    `jabara_experiments.llm.train.expected_bit_reproducible(environment)`."""

    config: VisionTrainConfig
    expected_bit_reproducible: bool
    torchvision_version: str
    cudnn_conv_fp32_precision: Literal["ieee"] | None
    data: DataRecord
    parameters: int
    loss: list[float]
    learning_rate: list[float]
    checkpoints: list[Checkpoint]

    def covered_files(self) -> dict[Path, str]:
        return {
            checkpoint_dir(self.config.out_dir, c.step) / f.name: f.sha256 for c in self.checkpoints for f in c.files
        }

    @model_validator(mode="after")
    def _complete(self) -> VisionTrainResult:
        if len(self.loss) != self.config.steps or len(self.learning_rate) != self.config.steps:
            raise ValueError(
                f"{len(self.loss)} losses and {len(self.learning_rate)} learning rates for {self.config.steps} steps"
            )
        if [c.step for c in self.checkpoints] != self.config.save_steps:
            raise ValueError(
                f"checkpoints at {[c.step for c in self.checkpoints]}, config saves at {self.config.save_steps}"
            )
        return self


def _check_sha256(path: Path, expected: str) -> str:
    sha256 = sha256_file(path)
    if sha256 != expected:
        raise ValueError(f"{path}: SHA-256 {sha256} differs from the pinned {expected}")
    return sha256


def _load_cifar10(src: Cifar10) -> tuple[np.ndarray, np.ndarray, str]:
    """The training images and labels, and the SHA-256 of the archive. The archive is downloaded when missing and its
    SHA-256 is checked before torchvision opens it (torchvision alone checks an MD5)."""
    from torchvision.datasets import CIFAR10

    archive = src.root / CIFAR10_FILE
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        tmp = archive.with_name(archive.name + ".download")
        urllib.request.urlretrieve(src.url, tmp)
        try:
            _check_sha256(tmp, src.sha256)  # a download that fails the check never gets the archive's name
        except ValueError:
            tmp.unlink()
            raise
        tmp.replace(archive)
    sha256 = _check_sha256(archive, src.sha256)
    data = CIFAR10(root=str(src.root), train=True, download=True)  # finds the archive; extracts it if need be
    return np.asarray(data.data), np.asarray(data.targets, dtype="<i8"), sha256


def _load_data(cfg: VisionTrainConfig) -> tuple[np.ndarray, np.ndarray, DataRecord]:
    if isinstance(cfg.data, Cifar10):
        images, labels, archive_sha256 = _load_cifar10(cfg.data)
    else:
        # Stream [seed, 0]: the batches use [seed, step] with step from 1, so no batch repeats these draws.
        rng = np.random.default_rng([cfg.seed, 0])
        images = rng.integers(0, 256, size=(cfg.data.images, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        labels = rng.integers(0, CLASSES, size=cfg.data.images).astype("<i8")
        archive_sha256 = None
    if images.dtype != np.uint8 or images.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, 3) or len(images) != len(labels):
        raise ValueError(
            f"expected uint8 images of shape (N, 32, 32, 3) and N labels, got {images.dtype} {images.shape}"
        )
    if cfg.batch_size > len(images):
        raise ValueError(f"batch_size ({cfg.batch_size}) exceeds the {len(images)} images")
    digest = hashlib.sha256(np.ascontiguousarray(images).tobytes() + labels.tobytes()).hexdigest()
    return (
        images,
        labels,
        DataRecord(kind=cfg.data.kind, images=len(images), archive_sha256=archive_sha256, data_sha256=digest),
    )


def _batch(
    images: np.ndarray, labels: np.ndarray, cfg: VisionTrainConfig, step: int
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    chosen = np.random.default_rng([cfg.seed, step]).choice(len(images), size=cfg.batch_size, replace=False)
    x = torch.from_numpy(images[chosen]).permute(0, 3, 1, 2).float().div(255)
    mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (x - mean) / std, torch.from_numpy(labels[chosen])


def build_model() -> torch.nn.Module:
    """torchvision's `resnet18` with a 10-way head, drawn from the global torch generator, with one change: its
    `AdaptiveAvgPool2d((1, 1))` is an `AvgPool2d(1)`. On 32 by 32 inputs, layer 4 outputs a 1 by 1 map, so both are the
    identity and the `state_dict` is the same; PyTorch refuses the backward pass of `AdaptiveAvgPool2d` on CUDA when
    deterministic algorithms are on."""
    import torch
    from torchvision.models import resnet18

    model = resnet18(weights=None, num_classes=CLASSES)
    model.avgpool = torch.nn.AvgPool2d(kernel_size=1)
    return model


def _cudnn_fp32() -> Literal["ieee"]:
    """Convolutions run in true FP32. `set_float32_matmul_precision("highest")` does not cover them: cuDNN's default
    for FP32 convolutions is TF32 on Ampere GPUs such as the RTX 3090."""
    import torch

    torch.backends.cudnn.conv.fp32_precision = "ieee"
    return "ieee"


def run_vision_train(cfg: VisionTrainConfig) -> VisionTrainResult:
    """Train as `cfg` says and write `train.json` in `cfg.out_dir`. Skipped when that file records the same run key
    (config, environment identity, torchvision version) and the checkpoint files it lists still have their recorded
    SHA-256; otherwise the old `train.json` is deleted before training starts. On `cuda` it first turns on the
    determinism switches of the language-model stage and FP32 convolutions; both stay on for the rest of the
    process."""
    import torch
    import torchvision

    precision = None
    if cfg.device == "cuda":
        _deterministic_cuda()
        precision = _cudnn_fp32()
    path = cfg.out_dir / RESULT_FILE
    environment = run_environment(cfg.device, cfg.seed)
    key = run_key(cfg, environment, f"torchvision {torchvision.__version__}")
    done = finished(path, VisionTrainResult, key)
    if done is not None:
        return done
    images, labels, data = _load_data(cfg)
    torch.manual_seed(cfg.seed)
    model = build_model().to(cfg.device).train()
    dtypes = {t.dtype for t in model.state_dict().values() if t.is_floating_point()}
    if dtypes != {torch.float32}:
        raise RuntimeError(f"expected FP32 floating-point state, got {sorted(map(str, dtypes))}")
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    schedule = torch.optim.lr_scheduler.StepLR(opt, step_size=cfg.lr_step_size, gamma=cfg.lr_gamma)
    losses: list[float] = []
    rates: list[float] = []
    checkpoints: list[Checkpoint] = []
    for step in range(1, cfg.steps + 1):
        x, y = _batch(images, labels, cfg, step)
        loss = torch.nn.functional.cross_entropy(model(x.to(cfg.device)), y.to(cfg.device))
        loss.backward()
        rates.append(opt.param_groups[0]["lr"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        schedule.step()
        losses.append(float(loss.item()))
        if step == 1 or step % 10 == 0:
            logger.info("sgd step %d loss %.4f lr %g", step, losses[-1], rates[-1])
        if step in cfg.save_steps:
            files = _save(model, {"sgd": opt}, checkpoint_dir(cfg.out_dir, step))
            checkpoints.append(Checkpoint(step=step, files=files))
    result = VisionTrainResult(
        run_key=key,
        environment=environment,
        config=cfg,
        expected_bit_reproducible=expected_bit_reproducible(environment),
        torchvision_version=torchvision.__version__,
        cudnn_conv_fp32_precision=precision,
        data=data,
        parameters=sum(p.numel() for p in model.parameters()),
        loss=losses,
        learning_rate=rates,
        checkpoints=checkpoints,
    )
    write_result(path, result)
    return result
