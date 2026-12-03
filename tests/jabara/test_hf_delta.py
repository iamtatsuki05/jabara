"""`jabara.hf.attach(trainer, delta="first")`: checkpoints saved as deltas, rotation, resume, and interrupted saves."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from jabara import hf
from jabara._bases import Scan
from jabara.container import Archive
from jabara.files import SUFFIX, checkpoint_dirs, compress_dir
from jabara.hf import attach
from tests.jabara.statecmp import assert_same_state
from tests.jabara.test_files import LINKS, link, write_safetensors_file
from tests.jabara.test_hf import ORIGINALS, Run, assert_same_training, make_trainer, resume_copy, train

BEST: dict[str, Any] = {
    "eval_strategy": "steps",
    "eval_steps": 2,
    "load_best_model_at_end": True,
    "metric_for_best_model": "loss",
    "greater_is_better": True,
}


def delta_trainer(out: Path, **kwargs: Any) -> Any:  # noqa: ANN401 - TrainingArguments fields
    trainer = make_trainer(out, jabara=False, **kwargs)
    attach(trainer, delta="first")
    return trainer


def delta_train(out: Path, **kwargs: Any) -> Run:  # noqa: ANN401 - TrainingArguments fields
    trainer = delta_trainer(out, **kwargs)
    trainer.train()
    return Run(trainer, out)


def refs(directory: Path) -> list[int]:
    out = []
    for a in sorted(directory.glob(f"*{SUFFIX}")):
        with Archive.open(a) as opened:
            out += [r.index_crc for r in opened.index.base_refs()]
    return out


def assert_no_orphans(out: Path) -> None:
    scan = Scan()
    for d in checkpoint_dirs(out):
        for a in scan.archives(d):
            scan.chain(a)  # raises for a base that is missing or damaged


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> Run:
    return train(tmp_path_factory.mktemp("plain"), jabara=False)


def test_later_checkpoints_are_deltas_against_the_first_and_resume_matches(plain: Run, tmp_path: Path) -> None:
    run = delta_train(tmp_path / "run")
    assert run.checkpoints() == [f"checkpoint-{s}" for s in (2, 4, 6, 8)]
    assert not refs(run.out / "checkpoint-2")
    assert all(refs(run.out / f"checkpoint-{s}") for s in (4, 6, 8))
    assert_no_orphans(run.out)
    assert_same_training(run, plain)
    resumed_out = tmp_path / "resumed"
    resumed = resume_copy(run.out / "checkpoint-2", resumed_out)  # the base is not beside it: resume of a full one
    assert_same_training(resumed, plain)


def test_resume_from_a_delta_checkpoint_matches_the_uninterrupted_run(plain: Run, tmp_path: Path) -> None:
    run = delta_train(tmp_path / "run")
    out = tmp_path / "resumed"
    for name in ("checkpoint-2", "checkpoint-6"):
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(run.out / name, out / name)
    trainer = delta_trainer(out)
    trainer.train(resume_from_checkpoint=str(out / "checkpoint-6"))
    assert_same_training(Run(trainer, out), plain)
    assert not any((out / "checkpoint-6").glob(ORIGINALS[0]))


def test_rotation_keeps_the_base_and_never_leaves_an_orphan(tmp_path: Path) -> None:
    run = delta_train(tmp_path, save_total_limit=2)
    assert run.checkpoints() == ["checkpoint-2", "checkpoint-8"]
    assert_no_orphans(run.out)
    assert refs(run.out / "checkpoint-8")


def test_rotation_keeps_the_best_checkpoint_and_its_base(tmp_path: Path) -> None:
    run = delta_train(tmp_path, save_total_limit=3, **BEST)
    names = run.checkpoints()
    assert "checkpoint-2" in names
    assert run.trainer.state.best_model_checkpoint is not None
    assert Path(run.trainer.state.best_model_checkpoint).name in names
    assert_no_orphans(run.out)


def test_load_best_model_at_end_from_a_delta_checkpoint(tmp_path: Path) -> None:
    expected = train(tmp_path / "plain", jabara=False, **BEST)
    run = delta_train(tmp_path / "delta", save_total_limit=4, **BEST)
    best = run.trainer.state.best_model_checkpoint
    assert best is not None
    assert (Path(best) / f"model.safetensors{SUFFIX}").exists()
    assert run.trainer.model is not None
    assert expected.trainer.model is not None
    assert_same_state(run.trainer.model.state_dict(), expected.trainer.model.state_dict())


def test_save_total_limit_one_is_refused(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path, jabara=False, save_total_limit=1)
    with pytest.raises(ValueError, match="save_total_limit"):
        attach(trainer, delta="first")
    assert "_jabara" not in trainer.__dict__


def test_an_unknown_mode_is_refused(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path, jabara=False)
    with pytest.raises(ValueError, match="'first'"):
        attach(trainer, delta="previous")  # type: ignore[arg-type]


def test_the_save_limit_is_restored_after_a_failed_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = make_trainer(tmp_path, jabara=False, max_steps=2, save_total_limit=3)
    attach(trainer, delta="first")
    monkeypatch.setattr("jabara.hf.compress_dir", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        trainer.train()
    assert trainer.args.save_total_limit == 3
    assert {p.name for p in (tmp_path / "checkpoint-2").iterdir()} >= set(ORIGINALS)


def test_an_interrupted_save_of_the_first_checkpoint_makes_the_next_one_the_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = compress_dir
    calls = []

    def flaky(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - forwarded
        calls.append(1)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(hf, "compress_dir", flaky)
    trainer = delta_trainer(tmp_path, max_steps=2)
    with pytest.raises(KeyboardInterrupt):
        trainer.train()
    assert not list((tmp_path / "checkpoint-2").glob(f"*{SUFFIX}"))
    trainer = delta_trainer(tmp_path, max_steps=6)
    trainer.train(resume_from_checkpoint=str(tmp_path / "checkpoint-2"))
    assert not refs(tmp_path / "checkpoint-4")  # checkpoint-2 holds originals only: no base, so this one is full
    assert refs(tmp_path / "checkpoint-6")
    assert_no_orphans(tmp_path)


def test_a_missing_base_fails_the_resume_and_names_it(tmp_path: Path) -> None:
    run = delta_train(tmp_path / "run")
    out = tmp_path / "lonely"
    shutil.copytree(run.out / "checkpoint-6", out / "checkpoint-6")
    trainer = delta_trainer(out)
    with pytest.raises(Exception, match=r"is missing or changed"):
        trainer.train(resume_from_checkpoint=str(out / "checkpoint-6"))
    assert not list((out / "checkpoint-6").glob("model.safetensors"))


def test_a_damaged_archive_in_an_old_checkpoint_does_not_stop_later_saves(tmp_path: Path) -> None:
    trainer = delta_trainer(tmp_path, max_steps=2)
    trainer.train()
    damaged = tmp_path / "checkpoint-2" / f"model.safetensors{SUFFIX}"
    damaged.write_bytes(damaged.read_bytes()[:20])
    trainer.state.global_step = 4
    trainer._save_checkpoint(trainer.model, None)
    assert (tmp_path / "checkpoint-4" / f"model.safetensors{SUFFIX}").exists()
    assert not refs(tmp_path / "checkpoint-4")  # the damaged checkpoint is no base: this one is written in full


@pytest.mark.parametrize("kind", LINKS)
def test_a_checkpoint_with_a_linked_file_and_no_archive_of_it_is_no_base(tmp_path: Path, kind: str) -> None:
    (first := tmp_path / "checkpoint-2").mkdir()
    write_safetensors_file(first / "model.safetensors")
    compress_dir(first)
    write_safetensors_file(blob := tmp_path / "blob")
    link(blob, first / "other.safetensors", kind)
    (tmp_path / "checkpoint-4").mkdir()
    assert hf._first_base(str(tmp_path), tmp_path / "checkpoint-4") is None  # the choice attach makes


@pytest.mark.parametrize("kind", LINKS)
def test_resume_restores_a_checkpoint_whose_archive_is_linked(tmp_path: Path, kind: str) -> None:
    (d := tmp_path / "checkpoint-2").mkdir()
    write_safetensors_file(d / "model.safetensors")
    compress_dir(d)
    (tmp_path / "blobs").mkdir()
    (d / "model.safetensors.jbr").rename(blob := tmp_path / "blobs" / "model.safetensors.jbr")
    link(blob, d / "model.safetensors.jbr", kind)
    with hf._restored(str(d), ("*.safetensors.jbr",), None):  # the restore jabara.hf does on resume
        assert sorted(p.name for p in d.iterdir()) == ["model.safetensors", "model.safetensors.jbr"]
    assert sorted(p.name for p in d.iterdir()) == ["model.safetensors.jbr"]
