"""Compress the checkpoints of one Hugging Face `Trainer` instance. See DESIGN.md, "Adapters".

This adapter relies on private `Trainer` methods that transformers does not keep stable: `_save_checkpoint`,
`_load_from_checkpoint`, `_load_optimizer_and_scheduler`, and `_load_best_model`, and on the checkpoint file
names `model*.safetensors`, `pytorch_model*.bin`, and `optimizer.pt`. The tests cover transformers 5.20.2 (Python 3.10) and 5.24.1;
`pyproject.toml` allows `>=5.10`, so other releases are untested. A transformers release that renames one of
these methods or changes its signature breaks `attach`.

An interrupted save (an `Exception`, `KeyboardInterrupt`, or `SystemExit` raised after the Trainer has written
the checkpoint) leaves every `*.safetensors` file and `optimizer.pt` as its original, as its original beside a
verified archive, or as that archive alone, with no temporary file:

- Interrupted while the archives are written: the archives this save wrote are removed and every original is
  there, so the plain Trainer loads the checkpoint. An older save's archive beside an original may stay.
- Interrupted once all are written, while the originals are deleted: some files exist only as archives, and
  the checkpoint needs Jabara.

A resume with Jabara attached reads each state as the Trainer saved it, using an original where there is one,
and leaves the directory as it found it, even when the resume itself is interrupted (DESIGN.md lists what a
hard crash leaves). It never deletes an original beside its archive, so such an original stays until the
Trainer saves that step again, which leaves the checkpoint compressed, or deletes it as an old checkpoint.

With more than one process (distributed data-parallel training), only the process that the Trainer lets save
compresses, restores, rotates, and deletes; every process loads between two barriers, so no process deletes a file
that another still reads. With one process the barriers do nothing (DESIGN.md, "jabara.hf").
"""

from __future__ import annotations

__all__ = [
    "attach",
    "check_arguments",
    "detach",
]

import os
import shutil
import warnings
from collections.abc import Callable, Collection, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from jabara._bases import Scan, full_base, run_checkpoint_dirs
from jabara._pool import _check_threads
from jabara.assign import Assigner
from jabara.errors import ChecksumError, DamagedBaseWarning, JabaraError
from jabara.files import (
    SUFFIX,
    compress_dir,
    decompress_file,
    open_bases,
)

if TYPE_CHECKING:
    import torch
    from transformers import Trainer, TrainingArguments

# The weights files the Trainer's loaders read, of those `compress_dir` takes.
_WEIGHTS = (f"*.safetensors{SUFFIX}", f"pytorch_model*.bin{SUFFIX}")
_OPTIMIZER = (f"optimizer.pt{SUFFIX}",)
_ABSENT = object()


@dataclass(frozen=True)
class _Attachment:
    previous: dict[str, object]
    wrappers: dict[str, Callable[..., None]]


@contextmanager
def _keep_mtime(directory: str) -> Iterator[None]:
    # The Trainer rotates checkpoints by directory mtime; touching an old checkpoint would make it look newest.
    st = Path(directory).stat()
    try:
        yield
    finally:
        os.utime(directory, ns=(st.st_atime_ns, st.st_mtime_ns))


@contextmanager
def _restored(directory: str | None, patterns: tuple[str, ...], threads: int | None) -> Iterator[None]:
    if directory is None or not os.path.isdir(directory):
        yield
        return
    restored: list[Path] = []
    scan = Scan()
    with _keep_mtime(directory):
        try:
            for archive in sorted(a for pattern in patterns for a in Path(directory).glob(pattern)):
                original = archive.with_suffix("")
                # An original next to its archive wins: the archive was made from it or is older. Not deleted, since
                # the two cases look alike (DESIGN.md, "jabara.hf", interrupted saves).
                if not original.exists():
                    # Registered before the restore starts: an interrupt after its rename must still remove it.
                    restored.append(original)
                    decompress_file(archive, keep=True, threads=threads, base=scan.bases(archive))
            yield
        finally:
            # Remove every restored file even if one removal fails, so none is left to be mistaken for a crash leftover.
            errors: list[OSError] = []
            for path in restored:
                try:
                    path.unlink(missing_ok=True)
                except OSError as e:
                    errors.append(e)
            if errors:
                raise errors[0]


@contextmanager
def _restored_for_every_process(
    trainer: Trainer, directory: str | None, patterns: tuple[str, ...], threads: int | None
) -> Iterator[None]:
    """`_restored` for every process of a run: only the process that saves (the owner) restores and deletes; every
    process loads between two barriers, so none deletes a file another still reads (DESIGN.md, "jabara.hf"). With
    one process both barriers return at once."""
    owner = trainer.args.should_save
    with ExitStack() as restored:
        failure: BaseException | None = None
        if owner:
            try:
                restored.enter_context(_restored(directory, patterns, threads))
            except BaseException as e:  # noqa: BLE001 - re-raised below, after the barrier the other processes wait at
                failure = e
        trainer.accelerator.wait_for_everyone()
        if failure is not None:
            raise failure
        if not owner:
            _check_restored(directory, patterns)
        try:
            yield
        finally:
            trainer.accelerator.wait_for_everyone()


def _check_restored(directory: str | None, patterns: tuple[str, ...]) -> None:
    """Raise `JabaraError` if an archive the loader needs has no original beside it: the owner failed to restore it,
    and the Trainer would fail on a missing model or, for `optimizer.pt`, go on without the optimizer state."""
    if directory is None or not os.path.isdir(directory):
        return
    missing = sorted(a.name for p in patterns for a in Path(directory).glob(p) if not a.with_suffix("").exists())
    if missing:
        raise JabaraError(
            f"{directory}: process 0, which restores checkpoints for every process, did not restore "
            f"{', '.join(missing)}; its own error says why"
        )


def _step(directory: Path) -> int:
    return int(directory.name.split("-")[1])


def _damage(base: Path) -> str | None:
    """Why a chunk of an archive of the checkpoint `base` does not decode, in one line; None when every one does."""
    try:
        with open_bases(base) as archives:
            for archive in archives:
                archive.verify()
    except ChecksumError as e:
        return " ".join(str(e).split())
    return None


def _first_base(run_dir: str, directory: Path, damaged: Collection[Path] = ()) -> Path | None:
    """The oldest earlier checkpoint that is a usable base; None when there is none, and the new one is then written
    in full and becomes the base of the later ones. A checkpoint directory that is a symbolic link is none: a resume
    would not find a base there."""
    return next(
        (
            d
            for d in sorted(run_checkpoint_dirs(run_dir), key=_step)
            if _step(d) < _step(directory) and d not in damaged and full_base(d)
        ),
        None,
    )


def _rotate(run_dir: str, limit: int | None, newest: Path, best: str | None) -> None:
    """The Trainer's rotation, except that a checkpoint that a kept one needs as its base is kept too, and counts
    toward `limit`, a damaged one included. Like the Trainer, it keeps the newest and the best checkpoint, and keeps
    at least that many. A checkpoint directory that is a symbolic link is neither counted nor deleted, and a
    checkpoint is deleted only by the guard of `decompress` (`Scan.dependants`): when every delta archive written
    against one of its archives, in a kept checkpoint or anywhere else the guard looks, would read in its place a
    copy that is shown to restore. A delta in a checkpoint this rotation has deleted already is gone with it."""
    if limit is None or limit <= 0:
        return
    dirs = sorted(run_checkpoint_dirs(run_dir), key=lambda d: (d.stat().st_mtime_ns, _step(d)))
    scan = Scan()
    spelled = {Path(os.path.abspath(d)): d for d in dirs}
    needs = {d: {spelled[n] for n in scan.needs(d) if n in spelled} for d in dirs}
    protected: set[Path] = set()
    best_dir = next((d for d in dirs if best and d.resolve() == Path(best).resolve()), None)
    pending = [d for d in (newest, best_dir) if d in dirs]
    while pending:
        d = pending.pop()
        if d not in protected:
            protected.add(d)
            pending += needs[d]
    remaining, look = list(dirs), list(dirs)
    while look:
        held: list[Path] = []
        before = len(remaining)
        for d in look:
            if len(remaining) <= max(limit, len(protected)):
                return
            if d in protected or any(d in needs[o] for o in remaining if o != d):
                continue
            gone = Path(os.path.abspath(d))
            if any(not y.is_relative_to(gone) for y in scan.dependants(scan.archives(d))):
                held.append(d)
                continue
            shutil.rmtree(d, ignore_errors=True)
            remaining.remove(d)
        # A checkpoint held for a delta in a checkpoint that this rotation deleted after it is looked at again.
        look = held if len(remaining) < before else []


def check_arguments(args: TrainingArguments, *, threads: int | None = None) -> None:
    """Raise `ValueError` for the settings `attach` refuses that `TrainingArguments` and `threads` already show.

    Call it before building the `Trainer`: `Trainer(...)` creates the Hub repository for `push_to_hub` before
    `attach` can refuse the `hub_strategy`. `attach` repeats these checks, and also refuses DeepSpeed, FSDP, and
    tensor, context, or sequence parallelism, which only the built `Trainer` reports.
    """
    from transformers.trainer_utils import HubStrategy
    from transformers.training_args import ParallelMode

    _check_threads(threads)
    if args.push_to_hub and args.hub_strategy in (HubStrategy.CHECKPOINT, HubStrategy.ALL_CHECKPOINTS):
        raise ValueError(
            f"hub_strategy={HubStrategy(args.hub_strategy).value!r} uploads checkpoint folders in the background, "
            "which would race with compression; use 'every_save' or 'end'"
        )
    if args.world_size > 1 and args.parallel_mode != ParallelMode.DISTRIBUTED:
        raise ValueError(
            "jabara.hf supports more than one process only in distributed data-parallel training (torchrun or "
            f"accelerate launch), not with parallel_mode={args.parallel_mode.value!r}"
        )
    if args.world_size > 1 and args.save_on_each_node:
        raise ValueError(
            "jabara.hf does not support save_on_each_node with more than one process: on a file system that the "
            "nodes share, two processes would compress the same checkpoint"
        )


def _check_delta(delta: str | None, args: TrainingArguments) -> None:
    if delta not in (None, "first"):
        raise ValueError(f"delta must be None or 'first', not {delta!r}")
    if delta is not None and args.save_total_limit == 1:
        # At the end of training the Trainer deletes every checkpoint but the best when the limit is 1: the base too.
        raise ValueError("delta checkpoints need save_total_limit other than 1: the Trainer would delete their base")


def attach(
    trainer: Trainer,
    *,
    threads: int | None = None,
    assign: Assigner | None = None,
    allow_lossy: bool = False,
    delta: Literal["first"] | None = None,
) -> None:
    """Compress every checkpoint `trainer` saves, and restore it for resume and `load_best_model_at_end`.

    Compression runs synchronously at the end of each save. Attaching again replaces the earlier settings. Raises
    `ValueError`, before changing anything, for `threads` below 1, a Hub upload strategy that uploads checkpoint
    folders, more than one process outside distributed data-parallel training, `save_on_each_node` with more than one
    process, tensor, context, or sequence parallelism, DeepSpeed, or FSDP.

    With `delta="first"` each checkpoint but the first is saved as a delta against the oldest earlier checkpoint that
    is fully compressed with full archives, and `save_total_limit` rotation keeps that base. Refused with
    `save_total_limit=1`, and for any other value.
    """
    from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

    check_arguments(trainer.args, threads=threads)
    _check_delta(delta, trainer.args)
    # The flags Trainer.__init__ derives from the accelerator's plugins (and, for XLA, from args.fsdp_config).
    # The adapter handles the top level of a checkpoint directory only. DeepSpeed's state is in a global_step* folder
    # (deepspeed_load_checkpoint looks for one). FSDP saves its optimizer state as optimizer.bin or as a
    # torch.distributed.checkpoint folder, and _OPTIMIZER restores neither. compress_dir takes optimizer.bin, so the
    # Trainer would then skip the optimizer state without an error.
    if trainer.is_deepspeed_enabled:
        raise ValueError(
            "jabara.hf does not support DeepSpeed: it keeps the model and optimizer state in a global_step* folder "
            "inside the checkpoint, which the adapter neither compresses nor restores"
        )
    if trainer.is_fsdp_enabled:
        raise ValueError(
            "jabara.hf does not support FSDP: it saves the optimizer state as optimizer.bin or in a "
            "torch.distributed.checkpoint folder, which the adapter does not restore"
        )
    if trainer.is_fsdp_xla_enabled:
        raise ValueError("jabara.hf does not support FSDP on XLA")
    # The processes must hold the same model, so that the owner's files hold every process's state. get_tp_size()
    # reads model._tp_size, which tensor parallelism sets. A model that from_pretrained split with a DistributedConfig
    # carries it as config.distributed_config (5.10.1: distribute_model; 5.18, 5.20, 5.24: from_pretrained), which a model
    # built otherwise lacks; 5.24 also sets the Trainer's flag.
    split_at_load = getattr(trainer, "is_distributed_loading_by_transformers", False)
    split_at_load = (
        split_at_load or getattr(getattr(trainer.model, "config", None), "distributed_config", None) is not None
    )
    if trainer.get_tp_size() * trainer.get_cp_size() * trainer.get_sp_size() > 1 or split_at_load:
        raise ValueError(
            "jabara.hf does not support a model split over its processes (tensor, context, or sequence parallelism, "
            "or a distributed_config): only one process compresses and restores"
        )
    detach(trainer)
    save_checkpoint = trainer._save_checkpoint  # noqa: SLF001 - the hooks this adapter wraps (module docstring)
    load_from_checkpoint = trainer._load_from_checkpoint  # noqa: SLF001 - the hooks this adapter wraps (module docstring)
    load_optimizer_and_scheduler = trainer._load_optimizer_and_scheduler  # noqa: SLF001 - the hooks this adapter wraps (module docstring)
    load_best_model = trainer._load_best_model  # noqa: SLF001 - the hooks this adapter wraps (module docstring)
    damaged: set[Path] = set()  # bases of this run found damaged, named once and not written against again

    def _save_checkpoint(model: torch.nn.Module, trial: object) -> None:
        run_dir = trainer._get_output_dir(trial=trial)  # noqa: SLF001 - where Trainer._save_checkpoint saves
        limit = trainer.args.save_total_limit
        if delta is not None:
            _check_delta(delta, trainer.args)
            # The Trainer rotates inside its save, before the new checkpoint is compressed, and would delete a base.
            trainer.args.save_total_limit = None
        try:
            save_checkpoint(model, trial)
        finally:
            if delta is not None:
                trainer.args.save_total_limit = limit
        if not trainer.args.should_save:
            return  # the owner alone compresses and rotates; the others wait for it at the next collective
        # Joined as Trainer._save_checkpoint joins it, so the path is spelled as the Trainer spelled it.
        directory = os.path.join(run_dir, f"{PREFIX_CHECKPOINT_DIR}-{trainer.state.global_step}")  # noqa: PTH118 - see above
        with _keep_mtime(directory):
            base = _first_base(run_dir, Path(directory), damaged) if delta is not None else None
            why = None
            try:
                compress_dir(directory, threads=threads, assign=assign, allow_lossy=allow_lossy, base=base)
            except ChecksumError:
                # compress_dir left the originals as they were. Only a base whose own chunks fail is passed over.
                if base is None or (why := _damage(base)) is None:
                    raise
            if base is not None and why is not None:
                # Outside the except block: its traceback holds the failed attempt's map of each original, and
                # Windows would refuse to delete a mapped original after the full save.
                compress_dir(directory, threads=threads, assign=assign, allow_lossy=allow_lossy)
                # Only once that is written: if it fails, its error propagates and the next save tries again.
                damaged.add(base)
                warnings.warn(
                    DamagedBaseWarning(
                        f"{directory}: written in full, not as a delta, because its base {base} is damaged: {why}. "
                        f"{base} and the checkpoints written as deltas against it cannot be restored from their "
                        "archives; the later checkpoints do not depend on it"
                    ),
                    stacklevel=2,
                )
        if delta is not None:
            _rotate(run_dir, limit, Path(directory), trainer.state.best_model_checkpoint)

    def _load_from_checkpoint(resume_from_checkpoint: str, model: torch.nn.Module | None = None) -> None:
        with _restored_for_every_process(trainer, resume_from_checkpoint, _WEIGHTS, threads):
            load_from_checkpoint(resume_from_checkpoint, model)

    def _load_optimizer_and_scheduler(checkpoint: str | None) -> None:
        with _restored_for_every_process(trainer, checkpoint, _OPTIMIZER, threads):
            load_optimizer_and_scheduler(checkpoint)

    def _load_best_model() -> None:
        with _restored_for_every_process(trainer, trainer.state.best_model_checkpoint, _WEIGHTS, threads):
            load_best_model()

    wrappers: dict[str, Callable[..., None]] = {
        "_save_checkpoint": _save_checkpoint,
        "_load_from_checkpoint": _load_from_checkpoint,
        "_load_optimizer_and_scheduler": _load_optimizer_and_scheduler,
        "_load_best_model": _load_best_model,
    }
    previous = {name: trainer.__dict__.get(name, _ABSENT) for name in wrappers}
    trainer.__dict__.update(wrappers)
    trainer.__dict__["_jabara"] = _Attachment(previous, wrappers)


def detach(trainer: Trainer) -> None:
    """Undo `attach`. Checkpoints already compressed stay compressed and need Jabara to resume."""
    attachment = trainer.__dict__.get("_jabara")
    if attachment is None:
        return
    for name, wrapper in attachment.wrappers.items():
        if trainer.__dict__.get(name) is not wrapper:
            raise RuntimeError(f"Trainer.{name} was replaced after jabara.hf.attach; detaching would drop that change")
    for name, value in attachment.previous.items():
        if value is _ABSENT:
            del trainer.__dict__[name]
        else:
            trainer.__dict__[name] = value
    del trainer.__dict__["_jabara"]
