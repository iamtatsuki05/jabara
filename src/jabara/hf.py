"""Compress the checkpoints of one Hugging Face `Trainer` instance. See DESIGN.md, "Adapters".

This adapter relies on private `Trainer` methods that transformers does not keep stable: `_save_checkpoint`,
`_load_from_checkpoint`, `_load_optimizer_and_scheduler`, and `_load_best_model`, and on the checkpoint file
names `model*.safetensors`, `pytorch_model*.bin`, and `optimizer.pt`. The tests cover transformers 5.20.2 (Python 3.10) and 5.24.1;
`pyproject.toml` allows `>=5.0`, so other releases are untested. A transformers release that renames one of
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
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from jabara.assign import Assigner
from jabara.container import _check_threads
from jabara.files import SUFFIX, compress_dir, decompress_file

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
    with _keep_mtime(directory):
        try:
            for archive in sorted(a for pattern in patterns for a in Path(directory).glob(pattern)):
                original = archive.with_suffix("")
                # An original next to its archive wins: the archive was made from it or is older. Not deleted, since
                # the two cases look alike (DESIGN.md, "jabara.hf", interrupted saves).
                if not original.exists():
                    # Registered before the restore starts: an interrupt after its rename must still remove it.
                    restored.append(original)
                    decompress_file(archive, keep=True, threads=threads)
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


def check_arguments(args: TrainingArguments, *, threads: int | None = None) -> None:
    """Raise `ValueError` for the settings `attach` refuses that `TrainingArguments` and `threads` already show.

    Call it before building the `Trainer`: `Trainer(...)` creates the Hub repository for `push_to_hub` before
    `attach` can refuse the `hub_strategy`. `attach` repeats these checks, and also refuses DeepSpeed and FSDP, which
    only the built `Trainer` reports.
    """
    from transformers.trainer_utils import HubStrategy

    _check_threads(threads)
    if args.push_to_hub and args.hub_strategy in (HubStrategy.CHECKPOINT, HubStrategy.ALL_CHECKPOINTS):
        raise ValueError(
            f"hub_strategy={HubStrategy(args.hub_strategy).value!r} uploads checkpoint folders in the background, "
            "which would race with compression; use 'every_save' or 'end'"
        )
    if args.world_size > 1:
        raise ValueError("jabara.hf supports single-process training only")


def attach(
    trainer: Trainer, *, threads: int | None = None, assign: Assigner | None = None, allow_lossy: bool = False
) -> None:
    """Compress every checkpoint `trainer` saves, and restore it for resume and `load_best_model_at_end`.

    Compression runs synchronously at the end of each save. Attaching again replaces the earlier settings. Raises
    `ValueError`, before changing anything, for `threads` below 1, a Hub upload strategy that uploads checkpoint
    folders, more than one process, DeepSpeed, or FSDP.
    """
    from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

    check_arguments(trainer.args, threads=threads)
    # The flags Trainer.__init__ derives from the accelerator's plugins (and, for XLA, from args.fsdp_config).
    # Both engines save sharded state in their own layouts and load it through their own code, past the loaders
    # wrapped below, so a resume would meet archives nothing restores.
    if trainer.is_deepspeed_enabled:
        raise ValueError("jabara.hf does not support DeepSpeed: it saves and loads sharded checkpoints itself")
    if trainer.is_fsdp_enabled or trainer.is_fsdp_xla_enabled:
        raise ValueError("jabara.hf does not support FSDP: it saves and loads sharded checkpoints itself")
    detach(trainer)
    save_checkpoint = trainer._save_checkpoint  # noqa: SLF001 - the hooks this adapter wraps (module docstring)
    load_from_checkpoint = trainer._load_from_checkpoint  # noqa: SLF001 - the hooks this adapter wraps (module docstring)
    load_optimizer_and_scheduler = trainer._load_optimizer_and_scheduler  # noqa: SLF001 - the hooks this adapter wraps (module docstring)
    load_best_model = trainer._load_best_model  # noqa: SLF001 - the hooks this adapter wraps (module docstring)

    def _save_checkpoint(model: torch.nn.Module, trial: object) -> None:
        save_checkpoint(model, trial)
        run_dir = trainer._get_output_dir(trial=trial)  # noqa: SLF001 - where Trainer._save_checkpoint saves
        # Joined as Trainer._save_checkpoint joins it, so the path is spelled as the Trainer spelled it.
        directory = os.path.join(run_dir, f"{PREFIX_CHECKPOINT_DIR}-{trainer.state.global_step}")  # noqa: PTH118 - see above
        with _keep_mtime(directory):
            compress_dir(directory, threads=threads, assign=assign, allow_lossy=allow_lossy)

    def _load_from_checkpoint(resume_from_checkpoint: str, model: torch.nn.Module | None = None) -> None:
        with _restored(resume_from_checkpoint, _WEIGHTS, threads):
            load_from_checkpoint(resume_from_checkpoint, model)

    def _load_optimizer_and_scheduler(checkpoint: str | None) -> None:
        with _restored(checkpoint, _OPTIMIZER, threads):
            load_optimizer_and_scheduler(checkpoint)

    def _load_best_model() -> None:
        with _restored(trainer.state.best_model_checkpoint, _WEIGHTS, threads):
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
