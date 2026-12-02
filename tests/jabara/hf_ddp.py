"""Two-process distributed data-parallel run of a `Trainer` with `jabara.hf`, for `test_hf_ddp.py`.

Usage: python -m torch.distributed.run --nproc_per_node 2 ... hf_ddp.py OUT [options]

Each process prints JSON lines: `{"rank", "at", "t"}` as it passes each stage (seconds since it started), `{"rank",
"error"}` when training raises, and at the end `{"rank", "step", "params"}` with a digest of its parameters. The
options inject the faults and the schedules that the tests need.
"""

from __future__ import annotations

import faulthandler
import json
import os
import sys
import time

START = time.monotonic()
RANK = int(os.environ["RANK"])


def emit(**event: object) -> None:
    sys.stdout.write(json.dumps({"rank": RANK, **event}) + "\n")
    sys.stdout.flush()


def stage(name: str) -> None:
    emit(at=name, t=round(time.monotonic() - START, 1))


# Armed before the heavy imports, so that a process still importing shows that too.
for argument in sys.argv:
    if argument.startswith("--stacks-after="):
        faulthandler.dump_traceback_later(float(argument.split("=", 1)[1]), exit=False)
stage("start")

import argparse  # noqa: E402 - after the stack dump is armed
import hashlib  # noqa: E402
import signal  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments  # noqa: E402

import jabara.hf  # noqa: E402
from jabara.files import SUFFIX  # noqa: E402

LOADERS = ("_load_from_checkpoint", "_load_optimizer_and_scheduler", "_load_best_model")
stage("imported")


def restored_originals(directory: Path) -> list[Path]:
    return [p.with_suffix("") for p in directory.glob(f"*{SUFFIX}") if p.with_suffix("").exists()]


def wait(until: Any, seconds: float) -> None:  # noqa: ANN401 - a predicate
    deadline = time.monotonic() + seconds
    while not until() and time.monotonic() < deadline:
        time.sleep(0.05)


def checkpoint_of(trainer: Trainer, args: tuple[Any, ...]) -> Path:
    return Path(args[0] if args else str(trainer.state.best_model_checkpoint))


def enter_late(trainer: Trainer, options: argparse.Namespace) -> None:
    """On the late process, enter each of the adapter's loader wrappers only once the owner has restored the files
    (or `late_seconds` pass), and say so with a marker file that the owner's loader waits for: without the barriers,
    this process then finds the files and loses them before it opens them."""
    for name in LOADERS:
        wrapper = getattr(trainer, name)

        def entered(*args: Any, _wrapper: Any = wrapper, _name: str = name) -> None:  # noqa: ANN401 - the loaders' arguments
            directory = checkpoint_of(trainer, args)
            wait(lambda: bool(restored_originals(directory)), options.late_seconds)
            (options.out / f"entered{_name}").touch()
            _wrapper(*args)

        trainer.__dict__[name] = entered


def wrap_loaders(trainer: Trainer, options: argparse.Namespace) -> None:
    """Replace the Trainer's own loaders, which the adapter's wrappers call, so a fault lands between the barriers."""
    for name in LOADERS:
        original = getattr(trainer, name)

        def loader(*args: Any, _original: Any = original, _name: str = name) -> None:  # noqa: ANN401 - the loaders' arguments
            stage(_name)
            if options.late_rank not in (-1, RANK):
                wait((options.out / f"entered{_name}").exists, options.late_seconds)
            if options.late_rank == RANK:
                # Late to open the files: wait until no restored original is left, or `late_seconds` pass. With the
                # barriers the owner cannot delete before this process has loaded, so the wait runs out; without
                # them the owner deletes first, and this process then finds nothing to load.
                directory = checkpoint_of(trainer, args)
                wait(lambda: not restored_originals(directory), options.late_seconds)
            if options.fail_rank == RANK and _name == "_load_optimizer_and_scheduler":
                raise RuntimeError("injected loader failure")
            if options.exit_rank == RANK and _name == "_load_optimizer_and_scheduler":
                os._exit(3)
            _original(*args)

        trainer.__dict__[name] = loader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--resume")
    parser.add_argument("--jabara", choices=["on", "off"], default="on")
    parser.add_argument("--delta", action="store_true")
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--late-rank", type=int, default=-1)
    parser.add_argument("--late-seconds", type=float, default=0)
    parser.add_argument("--fail-rank", type=int, default=-1)
    parser.add_argument("--exit-rank", type=int, default=-1)
    parser.add_argument("--no-barriers", action="store_true", help="make the adapter's barriers no-ops")
    parser.add_argument("--ignore-sigterm", action="store_true", help="so each process prints its own error")
    parser.add_argument("--stacks-after", type=float, default=0, help="print every thread's stack after this long")
    options = parser.parse_args()
    if options.ignore_sigterm:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)

    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=64, n_positions=16, n_embd=32, n_layer=2, n_head=2, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0
    )
    model = GPT2LMHeadModel(config)
    g = torch.Generator().manual_seed(1)
    data = [{"input_ids": ids, "labels": ids} for ids in torch.randint(0, 64, (32, 16), generator=g)]
    args = TrainingArguments(
        output_dir=str(options.out),
        max_steps=6,
        save_strategy="steps",
        save_steps=2,
        eval_strategy="steps",
        eval_steps=2,
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        save_total_limit=options.limit,
        logging_strategy="no",
        per_device_train_batch_size=4,
        learning_rate=1e-2,
        seed=0,
        report_to=[],
        use_cpu=True,
        disable_tqdm=True,
        ddp_backend="gloo",
    )
    stage("arguments")
    trainer = Trainer(model=model, args=args, train_dataset=data, eval_dataset=data[:8])
    wrap_loaders(trainer, options)
    if options.jabara == "on":
        jabara.hf.attach(trainer, delta="first" if options.delta else None)
        if options.late_rank == RANK:
            enter_late(trainer, options)
    if options.no_barriers:
        trainer.accelerator.wait_for_everyone = lambda: None
    stage("train")
    try:
        trainer.train(resume_from_checkpoint=options.resume)
    except Exception as e:
        emit(error=f"{type(e).__name__}: {e}")
        raise
    stage("trained")
    assert trainer.model is not None
    digest = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in trainer.model.parameters()))
    emit(step=trainer.state.global_step, params=digest.hexdigest())


if __name__ == "__main__":
    main()
