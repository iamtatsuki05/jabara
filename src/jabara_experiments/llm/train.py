"""Fine-tune a causal LM in FP32 and save model weights and optimizer state at evenly spaced steps.

Each checkpoint is a directory `step-NNNNNN/` holding `model.safetensors` (safetensors keeps one name of tensors that
share storage, such as tied embeddings) and `optimizer.pt` (`torch.save` of a dict of optimizer `state_dict`s, keyed
by optimizer name).
Batches come from a generator seeded by `(seed, step)`, so a step's batch does not depend on the steps before it.
"""

from __future__ import annotations

import hashlib
import logging
import os
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt, model_validator

from jabara.formats.safetensors import read_safetensors
from jabara_experiments.common.config import Frozen
from jabara_experiments.common.environment import Device, RunEnvironment, run_environment
from jabara_experiments.common.results import RunResult, finished, run_key, sha256_file, write_result

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

MODEL_FILE = "model.safetensors"
OPTIMIZER_FILE = "optimizer.pt"
RESULT_FILE = "train.json"


class TrainConfig(Frozen):
    model: str = Field(description="Hugging Face Hub id, or local directory, of a causal LM and its tokenizer.")
    revision: str | None = Field(description="Hub commit of the model and tokenizer; null for a local directory.")
    random_init: dict[str, int] | None = Field(
        description="null: start from the model's pretrained weights. An object: start from random weights drawn "
        "with `seed`, with these fields of the model's config replaced (for example a smaller `hidden_size`); every "
        "key must be a field of that config, and the other fields, `head_dim` included, keep their value. {} keeps "
        "the architecture."
    )
    optimizer: Literal["adamw", "muon"] = Field(
        description="`adamw`: AdamW on every parameter. `muon`: torch.optim.Muon on the 2-D hidden matrices and "
        "AdamW on the embeddings, the output head, and the 1-D parameters."
    )
    steps: PositiveInt = Field(description="Optimizer steps.")
    saves: PositiveInt = Field(description="Checkpoints, saved every steps / saves steps; must divide steps.")
    device: Device = Field(description="Device that runs the training.")
    seed: int = Field(description="Seed of torch, of a random init, and of the batch generator.")
    dataset_url: str = Field(description="Where the training text is downloaded from when dataset_path is missing.")
    dataset_sha256: str = Field(pattern="^[0-9a-f]{64}$", description="SHA-256 the training text must have.")
    dataset_path: Path = Field(description="Local copy of the training text.")
    seq_len: PositiveInt = Field(description="Tokens per sequence.")
    batch_size: PositiveInt = Field(description="Sequences per step.")
    lr: PositiveFloat = Field(description="Learning rate of every optimizer, constant, no warm-up.")
    weight_decay: NonNegativeFloat = Field(description="Decoupled weight decay of every optimizer.")
    clip_norm: PositiveFloat = Field(description="Gradient norm clipping threshold.")
    out_dir: Path = Field(description="Directory of the checkpoints and train.json.")

    @model_validator(mode="after")
    def _saves_divide_steps(self) -> TrainConfig:
        # Every delta then pairs checkpoints the same number of steps apart.
        if self.steps % self.saves:
            raise ValueError(f"steps ({self.steps}) must be a multiple of saves ({self.saves})")
        return self

    @property
    def save_steps(self) -> list[int]:
        return [self.steps * i // self.saves for i in range(1, self.saves + 1)]


def checkpoint_dir(out_dir: Path, step: int) -> Path:
    return out_dir / f"step-{step:06d}"


class DatasetRecord(Frozen):
    url: str
    sha256: str
    bytes: int
    tokens: int


class CheckpointFile(Frozen):
    name: str
    bytes: int
    sha256: str


class Checkpoint(Frozen):
    step: int
    files: list[CheckpointFile]


class TrainResult(RunResult):
    """`loss[i]` is the mean token loss of the batch of step `i + 1`, before that step's update. `unsaved_names` are
    the `state_dict` names absent from `model.safetensors`: names that share storage with a saved tensor.
    `optimizer_parameters` counts the parameter tensors of each optimizer. `expected_bit_reproducible` is
    `expected_bit_reproducible(environment)`."""

    config: TrainConfig
    expected_bit_reproducible: bool
    dataset: DatasetRecord
    parameters: int
    unsaved_names: list[str]
    optimizer_parameters: dict[str, int]
    loss: list[float]
    checkpoints: list[Checkpoint]

    def covered_files(self) -> dict[Path, str]:
        return {
            checkpoint_dir(self.config.out_dir, c.step) / f.name: f.sha256 for c in self.checkpoints for f in c.files
        }

    @model_validator(mode="after")
    def _complete(self) -> TrainResult:
        if len(self.loss) != self.config.steps:
            raise ValueError(f"{len(self.loss)} losses for {self.config.steps} steps")
        if [c.step for c in self.checkpoints] != self.config.save_steps:
            raise ValueError(
                f"checkpoints at {[c.step for c in self.checkpoints]}, config saves at {self.config.save_steps}"
            )
        return self


def _load_text(cfg: TrainConfig) -> bytes:
    path = cfg.dataset_path
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".download")
        urllib.request.urlretrieve(cfg.dataset_url, tmp)
        if sha256_file(tmp) != cfg.dataset_sha256:  # a download that fails the check never gets the dataset's name
            tmp.unlink()
            raise ValueError(f"{tmp}: SHA-256 differs from dataset_sha256 {cfg.dataset_sha256}")
        tmp.replace(path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != cfg.dataset_sha256:
        raise ValueError(f"{path}: SHA-256 differs from dataset_sha256 {cfg.dataset_sha256}")
    return raw


def _tokens(cfg: TrainConfig) -> tuple[torch.Tensor, DatasetRecord]:
    import torch
    from transformers import AutoTokenizer

    raw = _load_text(cfg)
    ids = AutoTokenizer.from_pretrained(cfg.model, revision=cfg.revision)(raw.decode("utf-8"))["input_ids"]
    if len(ids) <= cfg.seq_len:
        raise ValueError(f"{cfg.dataset_path}: {len(ids)} tokens, need more than seq_len ({cfg.seq_len})")
    record = DatasetRecord(url=cfg.dataset_url, sha256=cfg.dataset_sha256, bytes=len(raw), tokens=len(ids))
    return torch.tensor(ids, dtype=torch.long), record


def _batch(tokens: torch.Tensor, cfg: TrainConfig, step: int) -> torch.Tensor:
    import torch

    starts = np.random.default_rng([cfg.seed, step]).integers(0, len(tokens) - cfg.seq_len, size=cfg.batch_size)
    return torch.stack([tokens[s : s + cfg.seq_len] for s in starts])


def build_optimizers(model: torch.nn.Module, cfg: TrainConfig) -> dict[str, torch.optim.Optimizer]:
    import torch

    params = list(model.parameters())  # a tied output head is the embedding's parameter, listed once
    if cfg.optimizer == "adamw":
        return {"adamw": torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)}
    embeddings = {id(model.get_input_embeddings().weight), id(model.get_output_embeddings().weight)}
    hidden = [p for p in params if p.ndim == 2 and id(p) not in embeddings]
    rest = [p for p in params if p.ndim != 2 or id(p) in embeddings]
    return {
        "muon": torch.optim.Muon(hidden, lr=cfg.lr, weight_decay=cfg.weight_decay, adjust_lr_fn="match_rms_adamw"),
        "adamw": torch.optim.AdamW(rest, lr=cfg.lr, weight_decay=cfg.weight_decay),
    }


def _saved_names(out_dir: Path, step: int) -> set[str]:
    return {r.meta.name for r in read_safetensors(checkpoint_dir(out_dir, step) / MODEL_FILE)[1]}


def _save(model: torch.nn.Module, opts: dict[str, torch.optim.Optimizer], out: Path) -> list[CheckpointFile]:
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


def _deterministic_cuda() -> None:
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
    `_deterministic_cuda` sets was on, on the same GPU model, driver, and library versions, as PyTorch's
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


def _init_model(cfg: TrainConfig) -> torch.nn.Module:
    """The model in FP32: pretrained, or drawn at random from the seeded torch generator as `cfg.random_init` says."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    if cfg.random_init is None:
        return AutoModelForCausalLM.from_pretrained(cfg.model, revision=cfg.revision, dtype=torch.float32)
    pretrained = AutoConfig.from_pretrained(cfg.model, revision=cfg.revision)
    fields = pretrained.to_dict()
    unknown = sorted(set(cfg.random_init) - set(fields))
    if unknown:
        raise ValueError(f"random_init: {unknown} are not fields of the config of {cfg.model}")
    config = type(pretrained).from_dict({**fields, **cfg.random_init})
    return AutoModelForCausalLM.from_config(config, dtype=torch.float32)


def model_fingerprint(cfg: TrainConfig) -> str:
    """What pins the model and tokenizer files: the Hub `revision`, or for a local directory the SHA-256 over the
    paths and contents of its files."""
    if cfg.revision is not None:
        return cfg.revision
    root = Path(cfg.model)
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(f"{path.relative_to(root)}\0{sha256_file(path)}\0".encode())
    return h.hexdigest()


def run_train(cfg: TrainConfig) -> TrainResult:
    """Train as `cfg` says and write `train.json` in `cfg.out_dir`. Skipped when that file records the same run key
    (config, environment identity, and model files) and the checkpoint files it lists still have their recorded
    SHA-256; otherwise the old `train.json` is deleted before training starts. On `cuda` it first turns on the
    determinism switches (`_deterministic_cuda`), which stay on for the rest of the process."""
    import torch

    if cfg.device == "cuda":
        _deterministic_cuda()
    path = cfg.out_dir / RESULT_FILE
    environment = run_environment(cfg.device, cfg.seed)
    key = run_key(cfg, environment, model_fingerprint(cfg))
    done = finished(path, TrainResult, key)
    if done is not None:
        return done
    tokens, dataset = _tokens(cfg)
    torch.manual_seed(cfg.seed)
    model = _init_model(cfg).to(cfg.device).train()
    dtypes = {p.dtype for p in model.parameters()}
    if dtypes != {torch.float32}:
        raise RuntimeError(f"expected FP32 parameters, got {sorted(map(str, dtypes))}")
    opts = build_optimizers(model, cfg)
    losses: list[float] = []
    checkpoints: list[Checkpoint] = []
    for step in range(1, cfg.steps + 1):
        batch = _batch(tokens, cfg, step).to(cfg.device)
        loss = model(input_ids=batch, labels=batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
        for opt in opts.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        losses.append(float(loss.item()))
        if step == 1 or step % 10 == 0:
            logger.info("%s step %d loss %.4f", cfg.optimizer, step, losses[-1])
        if step in cfg.save_steps:
            files = _save(model, opts, checkpoint_dir(cfg.out_dir, step))
            checkpoints.append(Checkpoint(step=step, files=files))
    params = list(model.parameters())
    result = TrainResult(
        run_key=key,
        environment=environment,
        config=cfg,
        expected_bit_reproducible=expected_bit_reproducible(environment),
        dataset=dataset,
        parameters=sum(p.numel() for p in params),
        unsaved_names=sorted(set(model.state_dict()) - _saved_names(cfg.out_dir, cfg.save_steps[0])),
        optimizer_parameters={n: sum(len(g["params"]) for g in o.param_groups) for n, o in opts.items()},
        loss=losses,
        checkpoints=checkpoints,
    )
    write_result(path, result)
    return result
