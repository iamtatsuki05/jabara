from __future__ import annotations

import filecmp
import os
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file
from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments
from transformers.trainer_utils import HubStrategy
from transformers.training_args import ParallelMode

import jabara._durable
import jabara.hf
from jabara.assign import CodecChoice, UniformAssigner
from jabara.container import ArchiveInfo
from jabara.errors import ChecksumError, LossyNotAllowedError
from jabara.files import SUFFIX, compress_dir, compress_file, decompress_dir, decompress_file
from jabara.hf import attach, check_arguments, detach
from tests.jabara.statecmp import assert_same_state

MAX_STEPS = 8
ORIGINALS = ("model.safetensors", "optimizer.pt")
INTERRUPTS = [RuntimeError, KeyboardInterrupt, SystemExit]


@dataclass
class Run:
    trainer: Trainer
    out: Path

    def checkpoints(self) -> list[str]:
        return sorted(p.name for p in self.out.glob("checkpoint-*"))

    def losses(self) -> list[tuple[float, float]]:
        return [(e["step"], e["loss"]) for e in self.trainer.state.log_history if "loss" in e]


class ShardedGPT2(GPT2LMHeadModel):
    """Saves its weights in files of at most 40 kB, as `save_pretrained` splits the weights of a large model."""

    def save_pretrained(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401 - forwarded to save_pretrained
        super().save_pretrained(*args, **{**kwargs, "max_shard_size": "40KB"})


def make_trainer(
    out: Path,
    *,
    jabara: bool,
    max_steps: int = MAX_STEPS,
    model_class: type[GPT2LMHeadModel] = GPT2LMHeadModel,
    **kwargs: Any,  # noqa: ANN401 - handed to TrainingArguments, which types each of its fields
) -> Trainer:
    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=64, n_positions=16, n_embd=32, n_layer=2, n_head=2, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0
    )
    model = model_class(config)
    g = torch.Generator().manual_seed(1)
    data = [{"input_ids": ids, "labels": ids} for ids in torch.randint(0, 64, (32, 16), generator=g)]
    args = TrainingArguments(
        output_dir=str(out),
        max_steps=max_steps,
        save_strategy="steps",
        save_steps=2,
        logging_steps=1,
        per_device_train_batch_size=4,
        learning_rate=1e-2,
        seed=0,
        report_to=[],
        use_cpu=True,
        disable_tqdm=True,
        **kwargs,
    )
    trainer = Trainer(model=model, args=args, train_dataset=data, eval_dataset=data[:8])
    if jabara:
        attach(trainer)
    return trainer


def train(out: Path, *, jabara: bool, resume: Path | None = None, **kwargs: Any) -> Run:  # noqa: ANN401 - handed to TrainingArguments, which types each of its fields
    trainer = make_trainer(out, jabara=jabara, **kwargs)
    trainer.train(resume_from_checkpoint=None if resume is None else str(resume))
    return Run(trainer, out)


def resume_copy(checkpoint: Path, out: Path, **kwargs: Any) -> Run:  # noqa: ANN401 - handed to TrainingArguments, which types each of its fields
    shutil.copytree(checkpoint, out / checkpoint.name)
    return train(out, jabara=True, resume=out / checkpoint.name, **kwargs)


def assert_same_training(a: Run, b: Run) -> None:
    assert a.trainer.model is not None
    assert b.trainer.model is not None
    assert a.trainer.optimizer is not None
    assert b.trainer.optimizer is not None
    assert_same_state(a.trainer.model.state_dict(), b.trainer.model.state_dict())
    assert_same_state(a.trainer.optimizer.state_dict(), b.trainer.optimizer.state_dict())
    assert a.losses() == b.losses()


def assert_compressed(checkpoint: Path, archives: tuple[str, ...] = ORIGINALS) -> None:
    names = {p.name for p in checkpoint.iterdir()}
    assert {f"{a}.jbr" for a in archives} <= names
    assert not names & set(ORIGINALS)


def du(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> Run:
    return train(tmp_path_factory.mktemp("plain"), jabara=False)


@pytest.fixture(scope="module")
def compressed(tmp_path_factory: pytest.TempPathFactory) -> Run:
    return train(tmp_path_factory.mktemp("jabara"), jabara=True)


def test_checkpoints_are_compressed_and_smaller(plain: Run, compressed: Run) -> None:
    assert compressed.checkpoints() == plain.checkpoints() == [f"checkpoint-{s}" for s in (2, 4, 6, 8)]
    for name in compressed.checkpoints():
        assert_compressed(compressed.out / name)
        assert du(compressed.out / name) < du(plain.out / name)
    assert_same_training(compressed, plain)


def test_resume_from_middle_matches_uninterrupted_run(plain: Run, compressed: Run, tmp_path: Path) -> None:
    resumed = resume_copy(compressed.out / "checkpoint-4", tmp_path)
    assert_same_training(resumed, plain)
    for name in ("checkpoint-4", "checkpoint-6", "checkpoint-8"):
        assert_compressed(tmp_path / name)


def test_rotation_keeps_the_newest_checkpoints(tmp_path: Path) -> None:
    run = train(tmp_path, jabara=True, save_total_limit=2)
    assert run.checkpoints() == ["checkpoint-6", "checkpoint-8"]


def test_resume_does_not_make_the_resumed_checkpoint_look_newest(compressed: Run, tmp_path: Path) -> None:
    base = time.time() - 1000
    for step in (2, 4, 6):
        shutil.copytree(compressed.out / f"checkpoint-{step}", tmp_path / f"checkpoint-{step}")
        os.utime(tmp_path / f"checkpoint-{step}", (base + 10 * step, base + 10 * step))
    run = train(tmp_path, jabara=True, resume=tmp_path / "checkpoint-2", max_steps=4, save_total_limit=2)
    assert run.checkpoints() == ["checkpoint-4", "checkpoint-6"]


def test_load_best_model_at_end(tmp_path: Path) -> None:
    best: dict[str, Any] = {
        "eval_strategy": "steps",
        "eval_steps": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "loss",
        "greater_is_better": True,
        "save_total_limit": 1,
    }
    expected = train(tmp_path / "plain", jabara=False, **best)
    run = train(tmp_path / "jabara", jabara=True, **best)
    assert run.trainer.state.best_model_checkpoint is not None
    assert Path(run.trainer.state.best_model_checkpoint).name == "checkpoint-2"
    assert run.checkpoints() == expected.checkpoints() == ["checkpoint-2"]
    assert_compressed(run.out / "checkpoint-2")
    assert run.trainer.model is not None
    assert expected.trainer.model is not None
    assert_same_state(run.trainer.model.state_dict(), expected.trainer.model.state_dict())


def test_resume_from_pytorch_model_bin_restores_it(plain: Run, compressed: Run, tmp_path: Path) -> None:
    # A checkpoint with its weights in pytorch_model.bin, which the Trainer still loads on resume.
    checkpoint = tmp_path / "copy" / "checkpoint-4"
    shutil.copytree(compressed.out / "checkpoint-4", checkpoint)
    weights = decompress_file(checkpoint / "model.safetensors.jbr")
    torch.save(load_file(weights), checkpoint / "pytorch_model.bin")
    weights.unlink()
    compress_dir(checkpoint)
    assert {"pytorch_model.bin.jbr", "optimizer.pt.jbr"} <= {p.name for p in checkpoint.iterdir()}
    resumed = train(tmp_path / "copy", jabara=True, resume=checkpoint)
    assert_same_training(resumed, plain)
    assert not (checkpoint / "pytorch_model.bin").exists()


def test_sharded_checkpoints_are_compressed_shard_by_shard_and_resume(tmp_path: Path) -> None:
    plain = train(tmp_path / "plain", jabara=False, model_class=ShardedGPT2)
    run = train(tmp_path / "jabara", jabara=True, model_class=ShardedGPT2)
    for name in run.checkpoints():
        shards = sorted(p.name for p in (plain.out / name).glob("model-*-of-*.safetensors"))
        assert len(shards) >= 2
        names = {p.name for p in (run.out / name).iterdir()}
        assert {f"{s}.jbr" for s in shards} | {"optimizer.pt.jbr"} <= names
        assert not names & {*shards, "optimizer.pt"}
        index = "model.safetensors.index.json"
        assert filecmp.cmp(run.out / name / index, plain.out / name / index, shallow=False)
    assert_same_training(run, plain)
    resumed = resume_copy(run.out / "checkpoint-4", tmp_path / "resumed", model_class=ShardedGPT2)
    assert_same_training(resumed, plain)


def test_load_best_model_at_end_from_a_sharded_checkpoint(tmp_path: Path) -> None:
    best: dict[str, Any] = {
        "eval_strategy": "steps",
        "eval_steps": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "loss",
        "greater_is_better": True,
        "save_total_limit": 1,
        "model_class": ShardedGPT2,
    }
    expected = train(tmp_path / "plain", jabara=False, **best)
    run = train(tmp_path / "jabara", jabara=True, **best)
    assert run.checkpoints() == expected.checkpoints() == ["checkpoint-2"]
    assert not list((run.out / "checkpoint-2").glob("*.safetensors"))
    assert run.trainer.model is not None
    assert expected.trainer.model is not None
    assert_same_state(run.trainer.model.state_dict(), expected.trainer.model.state_dict())


def test_save_only_model(tmp_path: Path) -> None:
    expected_dir = train(tmp_path / "plain", jabara=False, save_only_model=True).out / "checkpoint-4"
    expected = train(tmp_path / "plain", jabara=False, resume=expected_dir, save_only_model=True)
    run = train(tmp_path / "jabara", jabara=True, save_only_model=True)
    for name in run.checkpoints():
        assert_compressed(run.out / name, archives=("model.safetensors",))
        assert not (run.out / name / "optimizer.pt.jbr").exists()
    resumed = resume_copy(run.out / "checkpoint-4", tmp_path / "resumed", save_only_model=True)
    assert_same_training(resumed, expected)


def test_corrupted_archive_fails_resume(compressed: Run, tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint-4"
    shutil.copytree(compressed.out / "checkpoint-4", checkpoint)
    archive = checkpoint / "optimizer.pt.jbr"
    data = bytearray(archive.read_bytes())
    data[len(data) // 3] ^= 0xFF
    archive.write_bytes(bytes(data))
    with pytest.raises(ChecksumError):
        train(tmp_path, jabara=True, resume=checkpoint)
    assert_compressed(checkpoint)


def stray(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if p.name.endswith(".tmp") or p.name in ORIGINALS)


def test_lossy_codec_needs_allow_lossy(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path, jabara=False, max_steps=2)
    attach(trainer, assign=UniformAssigner(CodecChoice(codec_id="quant8-linear/1")))
    with pytest.raises(LossyNotAllowedError):
        trainer.train()
    # The Trainer's own save finished before compression failed: the checkpoint is whole, uncompressed, and has
    # no archive or temporary file left behind.
    names = {p.name for p in (tmp_path / "checkpoint-2").iterdir()}
    assert set(ORIGINALS) <= names
    assert not any(n.endswith((SUFFIX, ".tmp")) for n in names)


def test_interrupt_between_archives_leaves_the_checkpoint_uncompressed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Path] = []
    real: Callable[..., ArchiveInfo] = compress_file

    def interrupted(path: Path, **kwargs: object) -> ArchiveInfo:
        calls.append(path)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(path, **kwargs)

    monkeypatch.setattr("jabara.files.compress_file", interrupted)
    trainer = make_trainer(tmp_path, jabara=True, max_steps=2)
    with pytest.raises(KeyboardInterrupt):
        trainer.train()
    assert len(calls) == 2
    assert sorted(p.name for p in (tmp_path / "checkpoint-2").glob("*.jbr")) == []
    assert not list((tmp_path / "checkpoint-2").glob("*.tmp"))
    assert set(ORIGINALS) <= {p.name for p in (tmp_path / "checkpoint-2").iterdir()}


def test_the_trainers_own_save_failing_is_not_masked_or_compressed(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path, jabara=False, max_steps=2)

    def failing_save(model: torch.nn.Module, trial: object) -> None:
        raise OSError("disk full")

    trainer.__dict__["_save_checkpoint"] = failing_save
    attach(trainer)
    with pytest.raises(OSError, match="disk full"):
        trainer.train()
    assert not list(tmp_path.rglob("*.jbr"))


def test_saving_over_a_stale_archive_replaces_it(compressed: Run, tmp_path: Path) -> None:
    shutil.copytree(compressed.out / "checkpoint-2", tmp_path / "checkpoint-2")
    (tmp_path / "checkpoint-2" / "model.safetensors.jbr").write_bytes(b"stale")
    reference = train(tmp_path / "reference", jabara=False, max_steps=2)
    train(tmp_path, jabara=True, max_steps=2)
    restored = tmp_path / "restored"
    shutil.copytree(tmp_path / "checkpoint-2", restored)
    decompress_dir(restored)
    ref = reference.out / "checkpoint-2"
    assert filecmp.cmp(restored / "model.safetensors", ref / "model.safetensors", shallow=False)
    assert_same_state(
        torch.load(restored / "optimizer.pt", weights_only=True), torch.load(ref / "optimizer.pt", weights_only=True)
    )


def assert_same_file(path: Path, reference: Path) -> None:
    if path.suffix == ".safetensors":
        assert filecmp.cmp(path, reference, shallow=False)
    else:
        assert_same_state(torch.load(path, weights_only=True), torch.load(reference, weights_only=True))


def assert_holds_the_checkpoint(checkpoint: Path, reference: Path, scratch: Path) -> None:
    """Every checkpoint file is in `checkpoint` as itself, as a verified archive, or both, and each copy equals
    the file in `reference`; no temporary file is left."""
    assert not list(checkpoint.glob("*.tmp"))
    for name in ORIGINALS:
        original, archive = checkpoint / name, checkpoint / f"{name}{SUFFIX}"
        assert original.exists() or archive.exists()
        if original.exists():
            assert_same_file(original, reference / name)
        if archive.exists():
            scratch.mkdir(exist_ok=True)
            shutil.copy(archive, scratch / archive.name)
            assert_same_file(decompress_file(scratch / archive.name), reference / name)


@pytest.mark.parametrize("interrupt", INTERRUPTS)
@pytest.mark.parametrize(
    ("name", "when"),
    [("model.safetensors", "before"), ("optimizer.pt", "before"), ("optimizer.pt", "after")],
    ids=["before-model", "before-optimizer", "after-optimizer"],
)
def test_save_interrupted_at_each_deletion_leaves_a_checkpoint_that_resume_and_a_later_save_handle(
    plain: Run, tmp_path: Path, name: str, when: str, interrupt: type
) -> None:
    out = tmp_path / "out"
    real_unlink = Path.unlink

    def interrupted(self: Path, missing_ok: bool = False) -> None:
        # compress_dir deletes the originals in name order, once every archive is written and verified.
        if self.name == name and when == "before":
            raise interrupt
        real_unlink(self, missing_ok=missing_ok)
        if self.name == name:
            raise interrupt

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Path, "unlink", interrupted)
        with pytest.raises(interrupt):
            train(out, jabara=True)
    checkpoint = out / "checkpoint-2"
    reference = plain.out / "checkpoint-2"
    assert_holds_the_checkpoint(checkpoint, reference, tmp_path / "scratch")

    resumed = resume_copy(checkpoint, tmp_path / "resumed")
    assert_same_training(resumed, plain)
    assert_holds_the_checkpoint(tmp_path / "resumed" / "checkpoint-2", reference, tmp_path / "scratch-resumed")

    # The Trainer saving the same step again over the directory leaves it compressed.
    again = train(out, jabara=True)
    assert again.checkpoints() == plain.checkpoints()
    assert_compressed(checkpoint)
    assert_holds_the_checkpoint(checkpoint, reference, tmp_path / "scratch-again")
    assert_same_training(again, plain)


@pytest.mark.parametrize("left", [("model.safetensors",), ("optimizer.pt",), ORIGINALS])
def test_resume_uses_originals_a_crash_left_beside_their_archives(
    compressed: Run, plain: Run, tmp_path: Path, left: tuple[str, ...]
) -> None:
    checkpoint = tmp_path / "in" / "checkpoint-4"
    shutil.copytree(compressed.out / "checkpoint-4", checkpoint)
    for name in left:
        shutil.copy(plain.out / "checkpoint-4" / name, checkpoint / name)
    resumed = train(tmp_path / "in", jabara=True, resume=checkpoint)
    assert_same_training(resumed, plain)
    assert all(filecmp.cmp(checkpoint / n, plain.out / "checkpoint-4" / n, shallow=False) for n in left)
    assert {f"{n}.jbr" for n in ORIGINALS} <= {p.name for p in checkpoint.iterdir()}


def test_loader_failure_after_restore_removes_the_restored_files(compressed: Run, tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint-4"
    shutil.copytree(compressed.out / "checkpoint-4", checkpoint)
    before = {p.name: p.read_bytes() for p in checkpoint.glob("*.jbr")}
    mtime = checkpoint.stat().st_mtime_ns
    trainer = make_trainer(tmp_path, jabara=False)

    def failing_load(*args: object, **kwargs: object) -> None:
        assert (checkpoint / "model.safetensors").exists()
        raise RuntimeError("loader failed")

    trainer.__dict__["_load_from_checkpoint"] = failing_load
    attach(trainer)
    with pytest.raises(RuntimeError, match="loader failed"):
        trainer.train(resume_from_checkpoint=str(checkpoint))
    assert stray(checkpoint) == []
    assert {p.name: p.read_bytes() for p in checkpoint.glob("*.jbr")} == before
    assert checkpoint.stat().st_mtime_ns == mtime


def test_resume_failing_halfway_through_the_weights_removes_what_it_restored(compressed: Run, tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint-4"
    shutil.copytree(compressed.out / "checkpoint-4", checkpoint)
    # "zzz" sorts after "model", so model.safetensors is rebuilt before this archive fails.
    shutil.copy(checkpoint / "model.safetensors.jbr", checkpoint / "zzz.safetensors.jbr")
    data = bytearray((checkpoint / "zzz.safetensors.jbr").read_bytes())
    data[len(data) // 3] ^= 0xFF
    (checkpoint / "zzz.safetensors.jbr").write_bytes(bytes(data))
    mtime = checkpoint.stat().st_mtime_ns
    with pytest.raises(ChecksumError):
        train(tmp_path, jabara=True, resume=checkpoint)
    assert stray(checkpoint) == []
    assert checkpoint.stat().st_mtime_ns == mtime


@pytest.mark.parametrize("interrupt", INTERRUPTS)
@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize("nth", [1, 2], ids=["model", "optimizer"])
def test_resume_interrupted_around_the_rename_of_a_restored_file_leaves_the_checkpoint_as_it_was(
    compressed: Run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nth: int, when: str, interrupt: type
) -> None:
    # Resume restores model.safetensors and then optimizer.pt, each renamed into place by _durable.replace.
    checkpoint = tmp_path / "checkpoint-4"
    shutil.copytree(compressed.out / "checkpoint-4", checkpoint)
    before = {p.name: p.read_bytes() for p in checkpoint.iterdir()}
    mtime = checkpoint.stat().st_mtime_ns
    real_replace = jabara._durable.replace
    calls: list[str] = []

    def interrupted(tmp: str, final: str) -> None:
        calls.append(final)
        if len(calls) == nth and when == "before":
            raise interrupt
        real_replace(tmp, final)
        if len(calls) == nth:
            raise interrupt

    monkeypatch.setattr(jabara._durable, "replace", interrupted)
    with pytest.raises(interrupt):
        train(tmp_path, jabara=True, resume=checkpoint)
    assert Path(calls[-1]).name == ORIGINALS[nth - 1]
    assert {p.name: p.read_bytes() for p in checkpoint.iterdir()} == before
    assert checkpoint.stat().st_mtime_ns == mtime


def test_every_restored_file_is_removed_even_if_one_removal_fails(compressed: Run, tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint-4"
    shutil.copytree(compressed.out / "checkpoint-4", checkpoint)
    shutil.copy(checkpoint / "model.safetensors.jbr", checkpoint / "aaa.safetensors.jbr")
    real_unlink = Path.unlink
    seen: list[Path] = []

    def flaky_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name.endswith(".safetensors") and not seen:
            seen.append(self)
            raise PermissionError("busy")
        real_unlink(self, missing_ok=missing_ok)

    trainer = make_trainer(tmp_path, jabara=False)
    trainer.__dict__["_load_from_checkpoint"] = lambda *a, **k: None
    attach(trainer)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Path, "unlink", flaky_unlink)
        with pytest.raises(PermissionError):
            trainer._load_from_checkpoint(str(checkpoint))
    assert [p.name for p in checkpoint.glob("*.safetensors")] == [seen[0].name]


def test_reattach_and_detach_leave_a_plain_trainer(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path, jabara=True, max_steps=2)
    attach(trainer)
    detach(trainer)
    trainer.train()
    assert {"model.safetensors", "optimizer.pt"} <= {p.name for p in (tmp_path / "checkpoint-2").iterdir()}
    assert not list(tmp_path.rglob("*.jbr"))


def test_attaching_again_replaces_the_settings_and_compresses_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[object] = []
    real: Callable[..., list[ArchiveInfo]] = jabara.files.compress_dir

    def counting(path: Path, **kwargs: object) -> list[ArchiveInfo]:
        calls.append(kwargs["allow_lossy"])
        return real(path, **kwargs)

    monkeypatch.setattr(jabara.hf, "compress_dir", counting)
    trainer = make_trainer(tmp_path, jabara=False, max_steps=2)
    attach(trainer, assign=UniformAssigner(CodecChoice(codec_id="quant8-linear/1")))
    attach(trainer)
    trainer.train()
    assert calls == [False]
    assert_compressed(tmp_path / "checkpoint-2")


def test_detach_restores_a_method_that_was_on_the_instance_and_ignores_a_plain_trainer(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path, jabara=False)
    detach(trainer)
    own = trainer.__dict__["_save_checkpoint"] = lambda model, trial: None
    attach(trainer)
    assert trainer.__dict__["_save_checkpoint"] is not own
    detach(trainer)
    assert trainer.__dict__["_save_checkpoint"] is own
    assert "_jabara" not in trainer.__dict__


def test_detach_refuses_when_a_method_was_replaced_after_attach(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path, jabara=True)
    other = trainer.__dict__["_load_best_model"] = lambda: None
    with pytest.raises(RuntimeError, match="_load_best_model"):
        detach(trainer)
    assert trainer.__dict__["_load_best_model"] is other
    assert "_jabara" in trainer.__dict__


def test_other_trainer_instances_are_untouched(tmp_path: Path) -> None:
    make_trainer(tmp_path / "attached", jabara=True)
    run = train(tmp_path / "other", jabara=False, max_steps=2)
    assert {"model.safetensors", "optimizer.pt"} <= {p.name for p in (run.out / "checkpoint-2").iterdir()}


@pytest.mark.parametrize(
    ("flag", "reason"),
    [
        ("is_deepspeed_enabled", r"^jabara.hf does not support DeepSpeed: .*neither compresses nor restores$"),
        (
            "is_fsdp_enabled",
            r"^jabara.hf does not support FSDP: .*optimizer\.bin.*which the adapter does not restore$",
        ),
    ],
)
def test_deepspeed_and_fsdp_are_refused_before_anything_changes(tmp_path: Path, flag: str, reason: str) -> None:
    # Trainer.__init__ sets these from the accelerator's plugins; neither engine runs on a CPU test machine.
    trainer = make_trainer(tmp_path, jabara=False)
    setattr(trainer, flag, True)
    with pytest.raises(ValueError, match=reason):
        attach(trainer)
    assert "_jabara" not in trainer.__dict__
    assert "_save_checkpoint" not in trainer.__dict__


def test_xla_fsdp_is_refused(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path, jabara=False, fsdp=True, fsdp_config={"xla": True})
    assert trainer.is_fsdp_xla_enabled
    with pytest.raises(ValueError, match=r"^jabara.hf does not support FSDP on XLA$"):
        attach(trainer)


def _refuse_threads(trainer: Trainer) -> dict[str, Any]:
    return {"threads": 0}


def _refuse_hub_strategy(trainer: Trainer) -> dict[str, Any]:
    trainer.args.push_to_hub = True
    trainer.args.hub_strategy = HubStrategy.CHECKPOINT
    return {}


def _refuse_delta_limit(trainer: Trainer) -> dict[str, Any]:
    trainer.args.save_total_limit = 1
    return {"delta": "first"}


def _refuse_flag(flag: str) -> Callable[[Trainer], dict[str, Any]]:
    def refuse(trainer: Trainer) -> dict[str, Any]:
        setattr(trainer, flag, True)  # Trainer.__init__ sets these; neither engine runs on a CPU test machine
        return {}

    return refuse


@pytest.mark.parametrize(
    "refuse",
    [
        _refuse_threads,
        _refuse_hub_strategy,
        _refuse_delta_limit,
        _refuse_flag("is_deepspeed_enabled"),
        _refuse_flag("is_fsdp_enabled"),
        _refuse_flag("is_fsdp_xla_enabled"),
    ],
    ids=["threads", "hub_strategy", "delta-limit", "deepspeed", "fsdp", "fsdp-xla"],
)
def test_a_refused_attach_leaves_the_earlier_attachment_working(
    tmp_path: Path, refuse: Callable[[Trainer], dict[str, Any]]
) -> None:
    # "Raises ValueError, before changing anything": also on a Trainer that already has Jabara attached.
    trainer = make_trainer(tmp_path, jabara=True, max_steps=2)
    wrappers = {name: trainer.__dict__[name] for name in ("_save_checkpoint", "_load_from_checkpoint")}
    attachment = trainer.__dict__["_jabara"]
    arguments = refuse(trainer)
    with pytest.raises(ValueError):  # noqa: PT011 - each refusal has its own test of the message
        attach(trainer, **arguments)
    assert trainer.__dict__["_jabara"] is attachment
    assert all(trainer.__dict__[name] is wrapper for name, wrapper in wrappers.items())
    for flag in ("is_deepspeed_enabled", "is_fsdp_enabled", "is_fsdp_xla_enabled"):
        setattr(trainer, flag, False)
    trainer.args.push_to_hub = False
    trainer.args.save_total_limit = None
    trainer.train()
    assert_compressed(tmp_path / "checkpoint-2")


@pytest.mark.parametrize("strategy", ["checkpoint", "all_checkpoints"])
def test_hub_strategies_that_upload_checkpoint_folders_are_refused(tmp_path: Path, strategy: str) -> None:
    trainer = make_trainer(tmp_path, jabara=False)
    trainer.args.push_to_hub = True
    trainer.args.hub_strategy = HubStrategy(strategy)
    with pytest.raises(ValueError, match="hub_strategy"):
        attach(trainer)
    assert "_jabara" not in trainer.__dict__
    assert "_save_checkpoint" not in trainer.__dict__


@pytest.mark.parametrize("threads", [0, -1])
def test_threads_below_one_are_refused_before_anything_changes(tmp_path: Path, threads: int) -> None:
    trainer = make_trainer(tmp_path, jabara=False)
    with pytest.raises(ValueError, match="threads"):
        attach(trainer, threads=threads)
    assert "_jabara" not in trainer.__dict__
    assert "_save_checkpoint" not in trainer.__dict__


def test_check_arguments_refuses_from_the_arguments_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = make_trainer(tmp_path, jabara=False).args
    check_arguments(args, threads=1)
    with pytest.raises(ValueError, match="threads"):
        check_arguments(args, threads=0)
    args.push_to_hub = True
    args.hub_strategy = HubStrategy.CHECKPOINT
    with pytest.raises(ValueError, match="hub_strategy"):
        check_arguments(args)
    args.hub_strategy = HubStrategy.END
    check_arguments(args)
    monkeypatch.setattr(type(args), "world_size", property(lambda self: 2))
    with pytest.raises(ValueError, match="only in distributed data-parallel training"):
        check_arguments(args)


@pytest.mark.parametrize("strategy", ["every_save", "end"])
def test_hub_strategies_that_do_not_upload_checkpoint_folders_are_accepted(tmp_path: Path, strategy: str) -> None:
    trainer = make_trainer(tmp_path, jabara=False)
    trainer.args.push_to_hub = True
    trainer.args.hub_strategy = HubStrategy(strategy)
    attach(trainer)
    assert "_jabara" in trainer.__dict__


@pytest.mark.parametrize(
    ("mode", "save_on_each_node", "refusal"),
    [
        (ParallelMode.DISTRIBUTED, False, None),
        (ParallelMode.DISTRIBUTED, True, "save_on_each_node"),
        (ParallelMode.TPU, False, "parallel_mode='tpu'"),
        (ParallelMode.SAGEMAKER_DATA_PARALLEL, False, "parallel_mode='sagemaker_data_parallel'"),
        (ParallelMode.NOT_DISTRIBUTED, False, "parallel_mode='not_distributed'"),
    ],
)
def test_more_than_one_process_is_accepted_only_in_distributed_data_parallel_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: ParallelMode, save_on_each_node: bool, refusal: str | None
) -> None:
    # A stand-in for a launch with two processes: test_hf_ddp.py runs the real one.
    trainer = make_trainer(tmp_path, jabara=False, save_on_each_node=save_on_each_node)
    monkeypatch.setattr(type(trainer.args), "world_size", property(lambda self: 2))
    monkeypatch.setattr(type(trainer.args), "parallel_mode", property(lambda self: mode))
    if refusal is None:
        attach(trainer)
        assert "_jabara" in trainer.__dict__
        return
    with pytest.raises(ValueError, match=re.escape(refusal)):
        attach(trainer)
    assert "_jabara" not in trainer.__dict__
    assert "_save_checkpoint" not in trainer.__dict__


def test_one_process_with_several_gpus_is_accepted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # nn.DataParallel: one process drives every GPU, so nothing is shared between processes.
    args = make_trainer(tmp_path, jabara=False).args
    monkeypatch.setattr(type(args), "n_gpu", property(lambda self: 2))
    assert args.parallel_mode == ParallelMode.NOT_DISTRIBUTED
    assert args.world_size == 1
    check_arguments(args)


@pytest.mark.parametrize(
    "sharding", ["get_tp_size", "get_cp_size", "get_sp_size", "is_distributed_loading_by_transformers"]
)
def test_a_model_split_over_processes_is_refused(tmp_path: Path, sharding: str) -> None:
    trainer = make_trainer(tmp_path, jabara=False)
    setattr(trainer, sharding, True if sharding.startswith("is_") else (lambda: 2))
    with pytest.raises(ValueError, match="tensor, context, or sequence parallelism"):
        attach(trainer)
    assert "_jabara" not in trainer.__dict__


def test_a_model_that_transformers_split_at_load_is_refused(tmp_path: Path) -> None:
    # from_pretrained(distributed_config=...) leaves the DistributedConfig on the model's config, in every supported
    # transformers; an FSDP-only split leaves get_tp_size() at 1 and, before 5.24, sets no flag on the Trainer.
    from transformers.distributed.configuration_utils import DistributedConfig

    trainer = make_trainer(tmp_path, jabara=False)
    config: Any = trainer.model.config  # type: ignore[union-attr]
    assert getattr(config, "distributed_config", None) is None  # an ordinary model is not refused
    config.distributed_config = DistributedConfig()
    with pytest.raises(ValueError, match="split over its processes"):
        attach(trainer)
    assert "_jabara" not in trainer.__dict__


def test_one_process_never_reaches_torch_distributed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The barriers of the loaders are no-ops with one process: save, resume, and load_best_model_at_end run as before.
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("torch.distributed was called")

    for name in ("barrier", "all_reduce", "broadcast", "monitored_barrier"):
        monkeypatch.setattr(torch.distributed, name, refuse)
    best: dict[str, Any] = {
        "eval_strategy": "steps",
        "eval_steps": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "loss",
    }
    run = train(tmp_path / "run", jabara=True, max_steps=4, **best)
    assert_compressed(run.out / "checkpoint-4")
    resumed = resume_copy(run.out / "checkpoint-2", tmp_path / "resumed", max_steps=4, **best)
    assert run.trainer.model is not None
    assert resumed.trainer.model is not None
    assert_same_state(run.trainer.model.state_dict(), resumed.trainer.model.state_dict())
