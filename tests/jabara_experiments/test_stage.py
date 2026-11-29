"""The life cycle `run_stage` gives every stage, on a stage that records its config and hashes one input file."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from jabara_experiments.common import environment, stage
from jabara_experiments.common.config import Frozen
from jabara_experiments.common.environment import RunEnvironment, run_environment
from jabara_experiments.common.results import RunResult, StaleResultError, read_result, sha256_file
from jabara_experiments.common.stage import Stage, check_environment_unchanged, read_input, run_stage


class Config(Frozen):
    value: int
    watched: Path


class Result(RunResult):
    config: Config
    watched_sha256: str

    def covered_files(self) -> dict[Path, str]:
        return {self.config.watched: self.watched_sha256}


def failures(result: Result) -> list[str]:
    return [f"value {result.config.value} is negative"] if result.config.value < 0 else []


STAGE = Stage("fake", Result, failures)


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    watched = tmp_path / "input.txt"
    watched.write_text("input")
    return Config(value=1, watched=watched)


@pytest.fixture
def out(tmp_path: Path) -> Path:
    path = tmp_path / "out"
    path.mkdir()
    return path


def run(cfg: Config, out: Path, found: list[list[str]], during: Callable[[], object] = lambda: None) -> Result:
    """Run the stage in `out`. Each call of its `compute` appends the files it found in `out` to `found`, hashes the
    input, and calls `during` before it returns the result."""

    def compute(environment: RunEnvironment, key: str) -> Result:
        found.append(sorted(p.name for p in out.iterdir()))
        sha256 = sha256_file(cfg.watched)
        during()
        return Result(run_key=key, environment=environment, config=cfg, watched_sha256=sha256)

    return run_stage(STAGE, cfg, out, "cpu", None, [], compute)


def interrupted() -> None:
    raise KeyboardInterrupt


def test_the_same_run_is_computed_once(cfg: Config, out: Path) -> None:
    found: list[list[str]] = []
    first = run(cfg, out, found)
    assert run(cfg, out, found) == first
    assert found == [[]]
    assert read_result(out / "fake.json", Result) == first


def test_a_changed_key_deletes_the_old_result_before_computing(cfg: Config, out: Path) -> None:
    found: list[list[str]] = []
    run(cfg, out, found)
    with pytest.raises(KeyboardInterrupt):
        run(cfg.model_copy(update={"value": 2}), out, found, during=interrupted)
    assert found == [[], []]
    assert not list(out.iterdir())


def test_a_failure_writes_only_the_failure_file_and_names_the_stage(cfg: Config, out: Path) -> None:
    found: list[list[str]] = []
    run(cfg, out, found)
    negative = cfg.model_copy(update={"value": -1})
    with pytest.raises(RuntimeError, match="fake failed:\nvalue -1 is negative"):
        run(negative, out, found)
    assert [p.name for p in out.iterdir()] == ["fake.failed.json"]
    assert read_result(out / "fake.failed.json", Result).config == negative
    run(cfg, out, found)
    assert [p.name for p in out.iterdir()] == ["fake.json"]
    assert found == [[], [], []]


def test_an_input_that_changes_during_the_run_is_refused_and_nothing_is_written(cfg: Config, out: Path) -> None:
    with pytest.raises(StaleResultError, match="inputs changed during the run"):
        run(cfg, out, [], during=lambda: cfg.watched.write_text("changed"))
    assert not list(out.iterdir())


def test_read_input_returns_the_result_and_the_hash_of_its_file(cfg: Config, out: Path) -> None:
    result = run(cfg, out, [])
    assert read_input(out / "fake.json", Result) == (result, sha256_file(out / "fake.json"))
    cfg.watched.write_text("changed")
    with pytest.raises(StaleResultError, match="SHA-256 differs"):
        read_input(out / "fake.json", Result)


def test_an_environment_that_changed_during_the_run_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    before = run_environment("cpu", None)
    check_environment_unchanged(before)
    monkeypatch.setattr(environment, "_cpu_model", lambda: "another CPU")
    with pytest.raises(RuntimeError, match="the environment changed during the run"):
        check_environment_unchanged(before)


def test_on_cuda_the_determinism_switches_are_set_before_the_environment_is_recorded(
    cfg: Config, out: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    cpu = run_environment("cpu", None)

    def recorded(device: str, seed: int | None) -> RunEnvironment:
        calls.append(f"environment {device} {seed}")
        return cpu

    monkeypatch.setattr(stage, "deterministic_cuda", lambda: calls.append("switches"))
    monkeypatch.setattr(stage, "run_environment", recorded)

    def compute(environment: RunEnvironment, key: str) -> Result:
        calls.append("compute")
        return Result(run_key=key, environment=environment, config=cfg, watched_sha256=sha256_file(cfg.watched))

    run_stage(STAGE, cfg, out, "cuda", 3, [], compute)
    assert calls == ["switches", "environment cuda 3", "compute"]


def test_a_failed_git_command_is_reported_even_when_its_message_is_not_utf8(monkeypatch: pytest.MonkeyPatch) -> None:
    failed = subprocess.CompletedProcess(["git"], 128, stdout=b"", stderr=b"fatal: \xff not a repository")
    monkeypatch.setattr(environment, "git", lambda *args: failed)
    with pytest.raises(RuntimeError, match="fatal: \ufffd not a repository"):
        environment._git("rev-parse", "HEAD")
