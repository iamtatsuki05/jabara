from __future__ import annotations

import statistics
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from jabara_experiments.common.results import StaleResultError, read_result
from jabara_experiments.llm import overhead
from jabara_experiments.llm.overhead import OverheadConfig, OverheadResult, PageCache, failures, run_overhead
from jabara_experiments.llm.train import TrainConfig, TrainResult, run_train

from .conftest import Restores, make_train_config

LINUX = sys.platform == "linux"
MODES: list[PageCache] = ["warm", "cold"] if LINUX else ["warm"]


def overhead_config(trained: TrainResult, out_dir: Path, **overrides: object) -> OverheadConfig:
    fields: dict[str, Any] = {
        "train_result": trained.config.out_dir / "train.json",
        "out_dir": out_dir,
        "work_dir": out_dir.with_name(f"{out_dir.name}-work"),
        "train_steps": 2,
        "saves": 2,
        "loads": 2,
        "threads": 2,
        "page_cache": MODES,
    }
    return OverheadConfig.model_validate({**fields, **overrides})


@pytest.fixture(scope="module", params=["adamw", "muon"])
def measured(
    request: pytest.FixtureRequest, tiny_model: Path, text_file: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[OverheadResult, list[Path]]:
    out = tmp_path_factory.mktemp(f"overhead-{request.param}")
    trained = run_train(make_train_config(tiny_model, text_file, out / "train", optimizer=request.param))
    with pytest.MonkeyPatch.context() as m:
        restores = Restores(m)
        return run_overhead(overhead_config(trained, out / "overhead")), restores.paths


def test_samples_alternate_and_every_load_restores_the_saved_state(
    measured: tuple[OverheadResult, list[Path]],
) -> None:
    result, restored = measured
    assert read_result(result.config.out_dir / "overhead.json", OverheadResult) == result
    assert failures(result) == []
    arms = ["plain", "jabara", "jabara", "plain"]
    assert [(s.order, s.arm) for s in result.saves] == list(enumerate(arms))
    assert [(s.page_cache, s.arm) for s in result.loads] == [(mode, arm) for mode in MODES for arm in arms]
    assert all(s.loaded_state_sha256 == result.saved_state_sha256 for s in result.loads)
    # Each jabara load, the untimed warm-up included, restored the jabara checkpoint's two archives; no plain load
    # touched an archive.
    jabara = result.config.work_dir / "hf" / "checkpoints" / "jabara"
    loads = 1 + 2 * len(MODES)
    assert restored == [jabara / f for _ in range(loads) for f in ("model.safetensors.jbr", "optimizer.pt.jbr")]
    for s in result.saves:
        names = set(s.files)
        if s.arm == "plain":
            assert {"model.safetensors", "optimizer.pt", "trainer_state.json"} <= names
            assert not any(n.endswith(".jbr") for n in names)
        else:
            assert {"model.safetensors.jbr", "optimizer.pt.jbr", "trainer_state.json"} <= names
            assert not {"model.safetensors", "optimizer.pt"} & names
        assert 0 < s.blocking_seconds < s.durable_seconds
    assert {s.page_cache: s.resident_fraction for s in result.loads if s.page_cache == "warm"} == {"warm": 1.0}
    if LINUX:
        cold = [s.resident_fraction for s in result.loads if s.page_cache == "cold"]
        assert cold
        assert all(f == 0.0 for f in cold)
    # The checkpoints, and the storage recorded, are those of work_dir; overhead.json stays in out_dir.
    assert result.storage.path == result.config.work_dir.resolve() != result.config.out_dir.resolve()
    assert result.storage.filesystem
    assert result.storage.mount_point
    assert result.storage.device
    assert not (result.config.out_dir / "hf").exists()


def test_overhead_numbers_match_a_recomputation_from_the_files(measured: tuple[OverheadResult, list[Path]]) -> None:
    """The raw tensor size with safetensors and torch.load, the file sizes with stat, and the summaries with the
    statistics module, not with the overhead stage's helpers."""
    from safetensors.torch import load_file

    result, _ = measured
    plain = result.config.work_dir / "hf" / "checkpoints" / "plain"
    weights = load_file(plain / "model.safetensors")
    state = torch.load(plain / "optimizer.pt", weights_only=True)
    tensors = [*weights.values()]
    stack: list[Any] = [state]
    while stack:
        x = stack.pop()
        if isinstance(x, torch.Tensor):
            tensors.append(x)
        elif isinstance(x, dict):
            stack += x.values()
        elif isinstance(x, (list, tuple)):
            stack += x
    assert result.raw_tensor_bytes == sum(t.numel() * t.element_size() for t in tensors)
    for arm in ("plain", "jabara"):
        kept = result.config.work_dir / "hf" / "checkpoints" / arm
        last = [s for s in result.saves if s.arm == arm][-1]
        assert last.files == {p.name: p.stat().st_size for p in kept.iterdir()}
        for summary, seconds in (
            (result.save_blocking_seconds[arm], [s.blocking_seconds for s in result.saves if s.arm == arm]),
            (result.save_durable_seconds[arm], [s.durable_seconds for s in result.saves if s.arm == arm]),
        ):
            assert (summary.samples, summary.mean, summary.stdev) == (
                seconds,
                sum(seconds) / len(seconds),
                statistics.stdev(seconds),
            )
        for mode in MODES:
            loads = [s for s in result.loads if s.arm == arm and s.page_cache == mode]
            assert result.load_seconds[mode][arm].samples == [s.model_seconds + s.optimizer_seconds for s in loads]


def test_failures_finds_a_jabara_save_without_archives_and_swapped_arms(
    measured: tuple[OverheadResult, list[Path]],
) -> None:
    result, _ = measured
    plain, jabara = result.saves[0], result.saves[1]
    assert failures(result.model_copy(update={"saves": [plain, jabara.model_copy(update={"files": plain.files})]}))
    swapped = [s.model_copy(update={"arm": "jabara" if s.arm == "plain" else "plain"}) for s in result.saves]
    assert len(failures(result.model_copy(update={"saves": swapped}))) == len(result.saves)
    other = result.loads[0].model_copy(update={"loaded_state_sha256": "0" * 64})
    assert failures(result.model_copy(update={"loads": [other]})) == ["load 0 plain: loaded another state"]
    # One page in a thousand still cached is not cold.
    cached = result.loads[0].model_copy(update={"page_cache": "cold", "resident_fraction": 0.001})
    (message,) = failures(result.model_copy(update={"loads": [cached]}))
    assert message.startswith("load 0 plain: cold, but 0.001 of its pages were still cached")


def test_overhead_skips_the_same_run_and_reruns_a_changed_one(train_config: TrainConfig, tmp_path: Path) -> None:
    trained = run_train(train_config)
    cfg = overhead_config(trained, tmp_path / "overhead", page_cache=["warm"])
    result_file = cfg.out_dir / "overhead.json"
    first = run_overhead(cfg)
    stamp = result_file.stat().st_mtime_ns
    assert run_overhead(cfg) == first
    assert result_file.stat().st_mtime_ns == stamp
    run_train(train_config.model_copy(update={"lr": 2e-3}))
    with pytest.raises(StaleResultError, match="SHA-256 differs"):
        read_result(result_file, OverheadResult)
    again = run_overhead(cfg)
    assert again.run_key != first.run_key
    assert again.saved_state_sha256 != first.saved_state_sha256


def test_an_interrupted_overhead_run_leaves_no_older_result(
    train_config: TrainConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trained = run_train(train_config)
    cfg = overhead_config(trained, tmp_path, page_cache=["warm"])
    run_overhead(cfg)

    def interrupted(*args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(overhead, "measure_loads", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_overhead(cfg.model_copy(update={"threads": 1}))
    assert not (tmp_path / "overhead.json").exists()


def test_the_seconds_cover_compression_restore_and_the_final_fsync(
    train_config: TrainConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `attach`'s compression and restore and every fsync slowed by a known delay: every jabara sample includes
    the compression or restore delay (the timers sit outside `attach`, not between it and the `Trainer`), and each
    save's `durable_seconds` exceeds its `blocking_seconds` by at least one fsync, in both arms."""
    import os
    import time

    import jabara.hf

    delay = 0.3
    compress: Callable[..., object] = vars(jabara.hf)["compress_dir"]
    restore: Callable[..., object] = vars(jabara.hf)["decompress_file"]
    fsync = os.fsync

    def slow_fsync(fd: int) -> None:
        time.sleep(delay)
        fsync(fd)

    def slow_compress(*args: object, **kwargs: object) -> object:
        time.sleep(delay)
        return compress(*args, **kwargs)

    def slow_restore(*args: object, **kwargs: object) -> object:
        time.sleep(delay)
        return restore(*args, **kwargs)

    monkeypatch.setattr(jabara.hf, "compress_dir", slow_compress)
    monkeypatch.setattr(jabara.hf, "decompress_file", slow_restore)
    trained = run_train(train_config)
    monkeypatch.setattr(os, "fsync", slow_fsync)
    result = run_overhead(overhead_config(trained, tmp_path, page_cache=["warm"]))
    assert all(s.blocking_seconds >= delay for s in result.saves if s.arm == "jabara")
    assert {s.arm for s in result.saves} == {"plain", "jabara"}
    assert all(s.durable_seconds >= s.blocking_seconds + delay for s in result.saves)
    assert all(s.model_seconds >= delay and s.optimizer_seconds >= delay for s in result.loads if s.arm == "jabara")


@pytest.mark.parametrize("filesystem", ["nfs4", "lustre", "fuse.sshfs"])
def test_a_cold_page_cache_is_refused_on_a_network_file_system(
    train_config: TrainConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filesystem: str
) -> None:
    """mincore sees only this node's page cache, not the server's, so eviction cannot be verified there."""
    trained = run_train(train_config)
    where = overhead.storage(tmp_path)
    monkeypatch.setattr(overhead, "storage", lambda path: where.model_copy(update={"filesystem": filesystem}))
    with pytest.raises(ValueError, match=f"on {filesystem} .*node-local storage"):
        run_overhead(overhead_config(trained, tmp_path / "overhead", page_cache=["warm", "cold"]))
    assert not (tmp_path / "overhead-work" / "hf").exists()


@pytest.mark.skipif(LINUX, reason="posix_fadvise exists on Linux")
def test_a_cold_page_cache_is_refused_where_it_cannot_be_set(train_config: TrainConfig, tmp_path: Path) -> None:
    trained = run_train(train_config)
    with pytest.raises(ValueError, match="needs Linux"):
        run_overhead(overhead_config(trained, tmp_path, page_cache=["cold"]))
