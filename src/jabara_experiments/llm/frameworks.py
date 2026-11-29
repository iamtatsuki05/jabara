"""The training stage's run (`train.py`) inside the Hugging Face `Trainer` and inside PyTorch Lightning.

Both train the model `train._init_model` builds, with the optimizers `train.build_optimizers` builds, on the batch
`train._batch` draws for each step, and clip the gradient norm at `clip_norm` before each update, as `run_train`
does. The `Trainer` reads the batches in step order from `PinnedBatches` with its sequential sampler, and on resume
skips the batches of the steps it has trained; the Lightning module draws the batch of step `global_step + 1` itself.
Either way step `s` trains on `train._batch(tokens, cfg, s)`, resumed or not, which `BatchLog` records.
"""

from __future__ import annotations

import gc
import hashlib
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast, overload

import lightning as L
import torch
from transformers import Trainer, TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from jabara.torch import tensor_records
from jabara.types import as_memoryview
from jabara_experiments.llm.train import TrainConfig, _batch, _init_model, build_optimizers


class Optimizers(torch.optim.Optimizer):
    """The optimizers of `build_optimizers` as the one `torch.optim.Optimizer` each framework takes. `param_groups`
    are the inner optimizers' own groups, so a scheduler sets their learning rate. `state_dict()` is
    `{name: optimizer.state_dict()}`, the layout of the training stage's `optimizer.pt`."""

    def __init__(self, optimizers: dict[str, torch.optim.Optimizer]) -> None:
        super().__init__([p for o in optimizers.values() for g in o.param_groups for p in g["params"]], {})
        self.optimizers = optimizers
        self.param_groups = [g for o in optimizers.values() for g in o.param_groups]

    @overload
    def step(self, closure: None = None) -> None: ...
    @overload
    def step(self, closure: Callable[[], float]) -> float: ...
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for opt in self.optimizers.values():
            opt.step()
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:  # noqa: FBT001, FBT002 - torch.optim.Optimizer's signature
        for opt in self.optimizers.values():
            opt.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict[str, Any]:
        return {name: opt.state_dict() for name, opt in self.optimizers.items()}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if set(state_dict) != set(self.optimizers):
            raise ValueError(f"optimizer state for {sorted(state_dict)}, expected {sorted(self.optimizers)}")
        for name, opt in self.optimizers.items():
            opt.load_state_dict(state_dict[name])


def batch_sha256(ids: torch.Tensor) -> str:
    return hashlib.sha256(ids.detach().to("cpu", torch.long).contiguous().numpy().tobytes()).hexdigest()


def pinned_batch_sha256(tokens: torch.Tensor, cfg: TrainConfig, steps: int) -> list[str]:
    """`batch_sha256` of the batch the training stage trains step `s` on, for steps 1 to `steps`."""
    return [batch_sha256(_batch(tokens, cfg, s)) for s in range(1, steps + 1)]


def state_sha256(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> str:
    """SHA-256 over the name, dtype, shape, and bytes of every tensor of the model's and the optimizer's
    `state_dict()`, in `jabara.torch.tensor_records` order: equal exactly when both states are equal bit for bit."""
    h = hashlib.sha256()
    for r in tensor_records({"model": model.state_dict(), "optimizer": optimizer.state_dict()}):
        h.update(f"{r.meta.name}\0{r.meta.dtype}\0{r.meta.shape}\0".encode())
        h.update(as_memoryview(r.data))
    return h.hexdigest()


def tensor_sha256(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> dict[str, str]:
    """Per tensor of the model's and the optimizer's `state_dict()`, by its `jabara.torch.tensor_records` name
    (`model/...`, `optimizer/...`): the SHA-256 of its dtype, shape, and bytes."""
    out = {}
    for r in tensor_records({"model": model.state_dict(), "optimizer": optimizer.state_dict()}):
        h = hashlib.sha256(f"{r.meta.dtype}\0{r.meta.shape}\0".encode())
        h.update(as_memoryview(r.data))
        out[r.meta.name] = h.hexdigest()
    return out


class BatchLog:
    """Records `batch_sha256` of the `input_ids` of every forward call of `model` while training."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.sha256: list[str] = []
        model.register_forward_pre_hook(self._record, with_kwargs=True)

    def _record(self, module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if module.training:
            self.sha256.append(batch_sha256(kwargs["input_ids"]))


@contextmanager
def archive_reads() -> Iterator[list[Path]]:
    """Every archive the Jabara loaders read while the block runs, in call order: each archive `jabara.hf` restores
    for a `Trainer` and each checkpoint `JabaraCheckpointIO` loads. A load of the original files adds nothing."""
    import jabara.hf
    import jabara.lightning

    paths: list[Path] = []
    # Patched where the adapters look them up, as module globals; that is a seam, not an export of either module.
    hf, lightning = vars(jabara.hf), vars(jabara.lightning)
    hf_restore: Callable[..., Path] = hf["decompress_file"]
    lightning_load: Callable[..., object] = lightning["load_state"]

    def restore(path: str | os.PathLike[str], **kwargs: object) -> Path:
        paths.append(Path(path))
        return hf_restore(path, **kwargs)

    def load(path: str | os.PathLike[str], **kwargs: object) -> object:
        paths.append(Path(path))
        return lightning_load(path, **kwargs)

    hf["decompress_file"], lightning["load_state"] = restore, load
    try:
        yield paths
    finally:
        hf["decompress_file"], lightning["load_state"] = hf_restore, lightning_load


def free_memory() -> None:
    """Collect the trainers no longer referenced (a `Trainer` holds reference cycles) and return their device memory,
    so the next run starts from the same free memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def new_model(cfg: TrainConfig) -> torch.nn.Module:
    """The model `run_train` starts from, on `cfg.device`."""
    torch.manual_seed(cfg.seed)
    return _init_model(cfg).to(cfg.device).train()


class PinnedBatches(torch.utils.data.Dataset[dict[str, torch.Tensor]]):
    """The rows of the batches of steps 1 to `steps`, in step order: read sequentially `batch_size` rows at a time,
    batch `s` is the batch of step `s`."""

    def __init__(self, tokens: torch.Tensor, cfg: TrainConfig, steps: int) -> None:
        self.rows = torch.cat([_batch(tokens, cfg, s) for s in range(1, steps + 1)])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {"input_ids": self.rows[i], "labels": self.rows[i]}


def cpu_copy(state: object) -> object:
    """A copy of a nested state with every tensor copied to the CPU."""
    if isinstance(state, torch.Tensor):
        return state.detach().to("cpu", copy=True)
    if isinstance(state, dict):
        return {k: cpu_copy(v) for k, v in state.items()}
    if isinstance(state, (list, tuple)):
        return type(state)(cpu_copy(v) for v in state)
    return state


class Loaded:
    """The model and optimizer state when training began, after a resume has loaded its checkpoint: `sha256` is
    `state_sha256` of both, `tensors` their `tensor_sha256`, and `optimizer` a CPU copy of the optimizer's
    `state_dict()`."""

    sha256: str | None = None
    tensors: dict[str, str] | None = None
    optimizer: object = None

    def record(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None:
        self.sha256 = state_sha256(model, optimizer)
        self.tensors = tensor_sha256(model, optimizer)
        self.optimizer = cpu_copy(optimizer.state_dict())


class _OnTrainBegin(TrainerCallback):
    def __init__(self, loaded: Loaded) -> None:
        self.loaded = loaded

    def on_train_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: object
    ) -> None:
        # The Trainer passes its model and optimizer to every callback event.
        self.loaded.record(
            cast("torch.nn.Module", kwargs["model"]), cast("torch.optim.Optimizer", kwargs["optimizer"])
        )


class HFRun:
    """A `Trainer` that trains `cfg`'s model to step `steps` with logging at every step and no saves of its own."""

    def __init__(self, cfg: TrainConfig, tokens: torch.Tensor, steps: int, out_dir: Path) -> None:
        args = TrainingArguments(
            output_dir=str(out_dir),
            max_steps=steps,
            per_device_train_batch_size=cfg.batch_size,
            gradient_accumulation_steps=1,
            max_grad_norm=cfg.clip_norm,
            learning_rate=cfg.lr,
            lr_scheduler_type="constant",
            warmup_steps=0,
            save_strategy="no",
            logging_steps=1,
            # The default logs a NaN or infinite step loss as the mean of the earlier ones, 0.0 right after a log.
            logging_nan_inf_filter=False,
            report_to="none",
            seed=cfg.seed,
            use_cpu=cfg.device == "cpu",
            train_sampling_strategy="sequential",
            dataloader_num_workers=0,
            disable_tqdm=True,
        )
        model = new_model(cfg)
        self.batches = BatchLog(model)
        self.loaded = Loaded()
        self.trainer = Trainer(
            model=model,
            args=args,
            train_dataset=PinnedBatches(tokens, cfg, steps),
            optimizers=(Optimizers(build_optimizers(model, cfg)), None),
            callbacks=[_OnTrainBegin(self.loaded)],
        )
        if self.trainer.args.device.type != cfg.device:
            raise RuntimeError(f"the Trainer chose {self.trainer.args.device}, the config says {cfg.device}")

    def loss(self, after: int = 0) -> list[float]:
        """The loss the `Trainer` logged for each step after `after`, in step order, NaN and infinity included. With
        one step per log and one process, the logged value is the step's loss divided by 1, until a step's loss is
        not finite: the `Trainer`'s running sum then stays NaN, so every later step logs NaN. A resumed `Trainer`'s
        history also holds the steps before its checkpoint, from `trainer_state.json`."""
        logged = [h for h in self.trainer.state.log_history if "loss" in h and h["step"] > after]
        return [float(h["loss"]) for h in sorted(logged, key=lambda h: h["step"])]

    def state_sha256(self) -> str:
        assert self.trainer.model is not None
        assert self.trainer.optimizer is not None
        return state_sha256(self.trainer.model, self.trainer.optimizer)

    def tensor_sha256(self) -> dict[str, str]:
        assert self.trainer.model is not None
        assert self.trainer.optimizer is not None
        return tensor_sha256(self.trainer.model, self.trainer.optimizer)


class LightningRun(L.LightningModule):
    """The training stage's step as a `LightningModule`. `loss` holds the loss of each step it trained."""

    def __init__(self, cfg: TrainConfig, tokens: torch.Tensor) -> None:
        super().__init__()
        self.net = new_model(cfg)
        self.cfg = cfg
        self.tokens = tokens
        self.loss: list[float] = []
        self.batches = BatchLog(self.net)
        self.loaded = Loaded()

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        # global_step counts the optimizer steps already taken, restored ones included.
        ids = _batch(self.tokens, self.cfg, self.global_step + 1).to(self.device)
        loss: torch.Tensor = self.net(input_ids=ids, labels=ids).loss
        self.loss.append(float(loss.item()))
        return loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return Optimizers(build_optimizers(self.net, self.cfg))

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        # run_train's call. Lightning's own clipping walks the optimizer's groups, Muon's first, and a norm summed in
        # another order can differ in the last bit.
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.clip_norm)

    def on_train_start(self) -> None:
        self.loaded.record(self.net, self.trainer.optimizers[0])

    def state_sha256(self) -> str:
        return state_sha256(self.net, self.trainer.optimizers[0])

    def tensor_sha256(self) -> dict[str, str]:
        return tensor_sha256(self.net, self.trainer.optimizers[0])


def lightning_trainer(cfg: TrainConfig, steps: int, plugins: list[Any] | None = None) -> L.Trainer:
    """A Lightning `Trainer` for `LightningRun` that trains to step `steps` and saves nothing of its own."""
    return L.Trainer(
        accelerator=cfg.device,
        devices=1,
        max_steps=steps,
        plugins=plugins,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )


def lightning_batches(steps: int) -> torch.utils.data.DataLoader[int]:
    """Paces the steps only: `LightningRun.training_step` draws its batch from the step number."""
    # A list is a map-style dataset to the DataLoader: it needs only __getitem__ and __len__.
    return torch.utils.data.DataLoader(cast("torch.utils.data.Dataset[int]", list(range(steps))), batch_size=1)
