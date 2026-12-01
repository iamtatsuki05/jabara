from __future__ import annotations

import gc
import io
import itertools
import json
import math
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import torch

from jabara.assign import Assigner
from jabara.bench import BenchEnvironment, BenchReport, candidates_for
from jabara.bench import compare as bench_compare
from jabara.files import load_records
from jabara.types import TensorMeta, TensorRecord
from jabara_experiments.common import environment
from jabara_experiments.common.checkpoints import (
    MODEL_FILE,
    OPTIMIZER_FILE,
    checkpoint_dir,
    expected_bit_reproducible,
)
from jabara_experiments.common.environment import RunEnvironment
from jabara_experiments.common.results import StaleResultError, read_result, sha256_file
from jabara_experiments.llm import compare, isolation
from jabara_experiments.llm.compare import (
    QUANTIZERS,
    CastSection,
    CheckpointComparison,
    CompareConfig,
    CompareResult,
    Section,
    checkpoint_records,
    failures,
    run_compare,
    tar_zstd,
)
from jabara_experiments.llm.isolation import TIMINGS, compare_isolated, merge, write_records
from jabara_experiments.llm.train import TrainConfig, TrainResult, build_optimizers, run_train

from .conftest import REPO, baseline_stream, build_once, make_train_config, only_builtin_codecs, shared_temp

LOSSLESS = ["bytegroup-zstd/1", "raw/1", "zipnn/1", "zstd/1"]
DELTAS = ["xor-delta/1", "sub-delta/1"]


@pytest.fixture(scope="session", params=["adamw", "muon"])
def trained(
    request: pytest.FixtureRequest, tiny_model: Path, text_file: Path, tmp_path_factory: pytest.TempPathFactory
) -> TrainResult:
    """One training run per optimizer, built once per session and shared by the pytest-xdist workers (see
    `build_once`). Tests must not change its files; every worker's `read_result` checks their SHA-256."""
    out = shared_temp(tmp_path_factory) / f"llm-train-{request.param}"
    build_once(out, lambda: run_train(make_train_config(tiny_model, text_file, out, optimizer=request.param)))
    return read_result(out / "train.json", TrainResult)


@pytest.fixture(scope="session")
def compared(trained: TrainResult, zstd_cli: str, tmp_path_factory: pytest.TempPathFactory) -> CompareResult:
    """The compare stage on `trained` with one timed pass, built and shared like `trained`, for the tests that only
    read its result. Tests that change its inputs, interrupt it, or check when it runs again run their own."""
    out = shared_temp(tmp_path_factory) / f"llm-compare-{trained.config.optimizer}"

    def build() -> None:
        with pytest.MonkeyPatch.context() as m:
            only_builtin_codecs(m)
            run_compare(compare_config(trained, out, zstd_cli, repeats=1))

    build_once(out, build)
    return read_result(out / "compare.json", CompareResult)


def compare_config(trained: TrainResult, out_dir: Path, zstd: str, repeats: int = 2) -> CompareConfig:
    return CompareConfig(
        train_result=trained.config.out_dir / "train.json", out_dir=out_dir, threads=2, repeats=repeats, zstd=zstd
    )


@pytest.fixture
def empty_comparisons(monkeypatch: pytest.MonkeyPatch, builtin_codecs: None) -> None:
    """`compare_checkpoint` gives an empty comparison of the right step, for the tests of when the compare stage runs
    and what its run key covers. What it measures is tested on `compared` and by
    `test_compare_rows_are_exact_and_totals_add_up`; the life cycle shared by every stage, by test_stage.py."""

    def empty(train: TrainResult, index: int, cfg: CompareConfig) -> CheckpointComparison:
        return CheckpointComparison(
            step=train.checkpoints[index].step,
            dtypes={},
            sections=[],
            archive_checks=[],
            bf16_cast=CastSection(totals=[]),
            tar_zstd=[],
        )

    monkeypatch.setattr(compare, "compare_checkpoint", empty)


def test_train_writes_a_complete_result(trained: TrainResult) -> None:
    cfg = trained.config
    assert read_result(cfg.out_dir / "train.json", TrainResult) == trained
    assert len(trained.loss) == 6
    assert all(math.isfinite(x) for x in trained.loss)
    assert [c.step for c in trained.checkpoints] == [2, 4, 6]
    assert trained.environment.device == "cpu"
    assert trained.expected_bit_reproducible
    assert len(trained.unsaved_names) == 1
    assert trained.unsaved_names[0] in {"model.embed_tokens.weight", "lm_head.weight"}
    expected = {"adamw": {"adamw"}, "muon": {"muon", "adamw"}}[cfg.optimizer]
    assert set(trained.optimizer_parameters) == expected
    for c in trained.checkpoints:
        for f in c.files:
            assert sha256_file(checkpoint_dir(cfg.out_dir, c.step) / f.name) == f.sha256


def test_checkpoints_reload_into_the_model_and_optimizers(trained: TrainResult) -> None:
    from safetensors.torch import load_file, load_model
    from transformers import AutoModelForCausalLM

    cfg = trained.config
    for c in trained.checkpoints:
        src = checkpoint_dir(cfg.out_dir, c.step)
        model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=torch.float32)
        missing, unexpected = load_model(model, src / MODEL_FILE)
        assert not missing
        assert not unexpected
        saved = load_file(src / MODEL_FILE)
        state = model.state_dict()
        assert all(torch.equal(state[name], tensor) for name, tensor in saved.items())
        opts = build_optimizers(model, cfg)
        file_state = torch.load(src / OPTIMIZER_FILE, weights_only=True)
        assert set(file_state) == set(opts)
        for name, opt in opts.items():
            opt.load_state_dict(file_state[name])
            reloaded = opt.state_dict()["state"]
            assert reloaded.keys() == file_state[name]["state"].keys()
            for i, per_param in reloaded.items():
                assert all(torch.equal(v, file_state[name]["state"][i][k]) for k, v in per_param.items())


def test_training_on_cpu_is_reproducible(trained: TrainResult, tmp_path: Path) -> None:
    again = run_train(trained.config.model_copy(update={"out_dir": tmp_path}))
    assert again.loss == trained.loss
    assert [f.sha256 for c in again.checkpoints for f in c.files] == [
        f.sha256 for c in trained.checkpoints for f in c.files
    ]


def test_train_skips_the_same_run_and_reruns_a_changed_one(
    train_config: TrainConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = run_train(train_config)
    result_file = train_config.out_dir / "train.json"
    stamp = result_file.stat().st_mtime_ns
    assert run_train(train_config) == first
    assert result_file.stat().st_mtime_ns == stamp
    changed = run_train(train_config.model_copy(update={"lr": 2e-3}))
    assert changed.run_key != first.run_key
    assert changed.loss != first.loss
    assert read_result(result_file, TrainResult) == changed
    monkeypatch.setattr("jabara_experiments.common.environment.code_fingerprint", lambda: "edited code")
    edited = run_train(train_config.model_copy(update={"lr": 2e-3}))
    assert edited.run_key != changed.run_key
    assert result_file.stat().st_mtime_ns != stamp


def test_train_reruns_when_a_checkpoint_changed(train_config: TrainConfig) -> None:
    run_train(train_config)
    target = checkpoint_dir(train_config.out_dir, 4) / OPTIMIZER_FILE
    original = target.read_bytes()
    target.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    run_train(train_config)
    assert target.read_bytes() == original


def test_a_download_that_fails_the_pinned_hash_never_gets_the_dataset_name(
    train_config: TrainConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    downloads: list[str] = []

    def fetch(url: str, path: Path) -> None:
        downloads.append(url)
        Path(path).write_bytes(b"not the text")

    monkeypatch.setattr("urllib.request.urlretrieve", fetch)
    cfg = train_config.model_copy(update={"dataset_path": tmp_path / "raw" / "text.txt"})
    with pytest.raises(ValueError, match="SHA-256"):
        run_train(cfg)
    assert downloads == [cfg.dataset_url]
    assert not list(cfg.dataset_path.parent.iterdir())


def test_compare_rows_are_exact_and_totals_add_up(
    trained: TrainResult, zstd_cli: str, builtin_codecs: None, tmp_path: Path
) -> None:
    result = run_compare(compare_config(trained, tmp_path, zstd_cli))
    assert read_result(tmp_path / "compare.json", CompareResult) == result
    assert result.isolation.candidates_per_process == 1
    assert result.isolation.allocator == isolation.allocator()
    # The parameter-only errors exist for vision runs: a language-model comparison has no such key in its JSON.
    assert all(
        "weight_parameters" not in c for c in json.loads((tmp_path / "compare.json").read_text())["checkpoints"]
    )
    assert all(c.weight_parameters is None for c in result.checkpoints)
    assert result.train == trained
    assert not failures(result.checkpoints[0])
    sections = [[s.name for s in c.sections] for c in result.checkpoints]
    assert sections == [
        ["lossless", "quant8"],
        ["lossless", "quant8", "delta_prev"],
        ["lossless", "quant8", "delta_prev", "delta_first"],
    ]
    assert [s.base_step for s in result.checkpoints[2].sections] == [None, None, 4, 2]
    roles = {"weight", "adam_m", "adam_v", "step"} | (
        {"muon_momentum"} if trained.config.optimizer == "muon" else set()
    )
    expected = {
        "lossless": (roles, LOSSLESS),
        "quant8": (roles, list(QUANTIZERS)),
        "delta_prev": (roles, DELTAS),
        "delta_first": (roles, DELTAS),
    }
    for ckpt in result.checkpoints:
        for section in ckpt.sections:
            rows = section.report.rows
            assert ({r.role for r in rows}, [t.candidate for t in section.totals]) == expected[section.name]
            assert all(r.bit_exact for r in rows if r.lossless)
            assert all(r.fallback_tensors == 0 and len(r.encode_seconds_all) == 2 for r in rows)
            if section.name == "quant8":
                assert all(not r.lossless and r.max_abs_err is not None for r in rows)
            for total in section.totals:
                mine = [r for r in rows if r.candidate == total.candidate]
                assert total.raw_bytes == sum(r.raw_bytes for r in mine)
                assert total.stored_bytes == sum(r.stored_bytes for r in mine)
                assert total.bit_exact == all(r.bit_exact for r in mine)
                # NUMBERS-NEEDED.md: MB/s is sum(raw_bytes) / sum(best-of-repeats seconds) / 1e6.
                encode = sum(min(r.encode_seconds_all) for r in mine)
                decode = sum(min(r.decode_seconds_all or [math.nan]) for r in mine)
                assert total.encode_seconds == pytest.approx(encode)
                assert total.decode_seconds == pytest.approx(decode)
                assert total.encode_mb_per_s == pytest.approx(total.raw_bytes / encode / 1e6)
                assert total.decode_mb_per_s == pytest.approx(total.raw_bytes / decode / 1e6)
        assert [(t.level, len(t.encode_process_seconds_all), t.bit_exact) for t in ckpt.tar_zstd] == [
            (3, 2, True),
            (19, 1, True),
        ]
        assert all(0 < t.stored_bytes < t.tar_bytes for t in ckpt.tar_zstd)


def test_bf16_cast_rows_are_lossy_and_carry_the_cast_error(
    trained: TrainResult, compared: CompareResult, builtin_codecs: None
) -> None:
    from safetensors.torch import load_file

    for c, ckpt in zip(trained.checkpoints, compared.checkpoints, strict=True):
        weights = load_file(checkpoint_dir(trained.config.out_dir, c.step) / MODEL_FILE)
        error = max(float((w.to(torch.bfloat16).float() - w).abs().max()) for w in weights.values())
        assert error > 0
        cast = [
            TensorRecord(
                TensorMeta(name=n, dtype="bfloat16", shape=tuple(w.shape)),
                w.to(torch.bfloat16).view(torch.int16).numpy(),
            )
            for n, w in weights.items()
        ]
        stored = _stored_by_candidate(bench_compare(cast, candidates_for(), threads=2))
        assert [t.candidate for t in ckpt.bf16_cast.totals] == [f"bf16-cast+{codec}" for codec in LOSSLESS]
        for total in ckpt.bf16_cast.totals:
            codec = total.candidate.removeprefix("bf16-cast+")
            assert total.label == f"cast to bfloat16, then {codec}"
            assert not total.lossless
            assert total.max_abs_err == error
            assert total.raw_bytes == sum(w.numel() * 4 for w in weights.values())
            assert total.stored_bytes == stored[codec]
            assert total.coding_bit_exact
        assert '"lossless":true' not in ckpt.bf16_cast.model_dump_json()


def test_compare_records_dtypes_and_archive_round_trips(trained: TrainResult, compared: CompareResult) -> None:
    roles = ["adam_m", "adam_v", "step", "weight"] + (["muon_momentum"] if trained.config.optimizer == "muon" else [])
    for i, (c, ckpt) in enumerate(zip(trained.checkpoints, compared.checkpoints, strict=True)):
        assert ckpt.dtypes == {role: ["float32"] for role in sorted(roles)}
        tensors = len(load_records(checkpoint_dir(trained.config.out_dir, c.step)))
        expected: list[tuple[str, int | None]] = [(codec, None) for codec in LOSSLESS]
        if i:
            expected += [(codec, trained.checkpoints[i - 1].step) for codec in DELTAS]
        assert [(a.candidate, a.base_step) for a in ckpt.archive_checks] == expected
        assert all((a.tensors, a.identical, a.errors) == (tensors, tensors, []) for a in ckpt.archive_checks)


def test_an_archive_read_that_raises_counts_as_not_identical(
    trained: TrainResult, builtin_codecs: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jabara.container import Archive
    from jabara.errors import ChecksumError

    read = Archive.read

    def broken(self: Archive, name: str, **kwargs: object) -> bytes:
        if name.endswith("exp_avg"):
            raise ChecksumError(f"{name}: broken on purpose")
        return read(self, name)

    monkeypatch.setattr(Archive, "read", broken)
    records = load_records(checkpoint_dir(trained.config.out_dir, trained.checkpoints[0].step))
    (check,) = compare.archive_checks(records, None, None, {"zstd/1": candidates_for(["zstd/1"])["zstd/1"]}, tmp_path)
    assert check.tensors == len(records)
    assert check.identical == len(records) - len(check.errors) > 0
    assert check.errors
    assert all("broken on purpose" in e for e in check.errors)


def _stored_by_candidate(report: BenchReport) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in report.rows:
        out[row.candidate] = out.get(row.candidate, 0) + row.stored_bytes
    return out


def test_compare_numbers_match_a_recomputation_from_the_files(
    trained: TrainResult, compared: CompareResult, zstd_cli: str, builtin_codecs: None
) -> None:
    """Delta rows, file sizes, and the tar | zstd baseline recomputed from the checkpoint files with the library's
    own loader, `tarfile`, and the zstd command line tool, not with the compare stage's helpers."""
    dirs = [checkpoint_dir(trained.config.out_dir, c.step) for c in trained.checkpoints]
    records = [load_records(d) for d in dirs]
    expected_bases = [(None, None), (0, None), (1, 0)]
    for i, ckpt in enumerate(compared.checkpoints):
        by_name: dict[str, Section] = {s.name: s for s in ckpt.sections}
        for name, base_index in zip(("delta_prev", "delta_first"), expected_bases[i], strict=True):
            if base_index is None:
                assert name not in by_name
                continue
            section = by_name[name]
            assert section.base_step == trained.checkpoints[base_index].step
            again = bench_compare(records[i], candidates_for(DELTAS), base=records[base_index], threads=2)
            assert _stored_by_candidate(section.report) == _stored_by_candidate(again)

        files = trained.checkpoints[i].files
        assert [f.name for f in files] == [MODEL_FILE, OPTIMIZER_FILE]
        on_disk = sum((dirs[i] / f.name).stat().st_size for f in files)
        stream = baseline_stream(dirs[i], [f.name for f in files])
        for row in ckpt.tar_zstd:
            assert row.files_bytes == sum(f.bytes for f in files) == on_disk
            assert row.tar_bytes == len(stream)
            cmd = [zstd_cli, f"-{row.level}", f"-T{compared.config.threads}", "-q", "-c"]
            assert row.stored_bytes == len(subprocess.run(cmd, input=stream, capture_output=True, check=True).stdout)


def test_the_baseline_is_a_function_of_file_names_and_contents(zstd_cli: str, tmp_path: Path) -> None:
    """Two checkpoint directories with the same names and bytes and different modification times give the same tar,
    and so the same zstd sizes."""
    rng = np.random.default_rng(0)
    contents = {MODEL_FILE: rng.bytes(5000), OPTIMIZER_FILE: rng.bytes(3000)}
    cfg = CompareConfig(
        train_result=tmp_path / "t.json", out_dir=tmp_path / "out", threads=2, repeats=1, zstd=zstd_cli
    )
    rows = []
    for i, mtime in enumerate((1_000_000_000, 1_700_000_123.456789)):
        src = tmp_path / str(i) / "step-000002"
        src.mkdir(parents=True)
        for name, data in contents.items():
            (src / name).write_bytes(data)
            os.utime(src / name, (mtime, mtime))
        rows.append(tar_zstd(src, cfg))
        assert rows[-1][0].tar_bytes == len(baseline_stream(src, [MODEL_FILE, OPTIMIZER_FILE]))
    assert [(r.level, r.tar_bytes, r.stored_bytes) for r in rows[0]] == [
        (r.level, r.tar_bytes, r.stored_bytes) for r in rows[1]
    ]
    assert baseline_stream(tmp_path / "0" / "step-000002", [MODEL_FILE, OPTIMIZER_FILE]) == baseline_stream(
        tmp_path / "1" / "step-000002", [MODEL_FILE, OPTIMIZER_FILE]
    )


def test_failures_finds_a_lossless_row_that_is_not_exact(compared: CompareResult) -> None:
    ckpt = compared.checkpoints[0]
    section = ckpt.sections[0]
    row = section.report.rows[0]
    broken_report = section.report.model_copy(update={"rows": [row.model_copy(update={"bit_exact": False})]})
    broken = ckpt.model_copy(update={"sections": [section.model_copy(update={"report": broken_report})]})
    assert failures(broken) == [f"step 2 lossless {row.candidate} {row.role}: not bit-exact"]
    cast = ckpt.bf16_cast.totals[0]
    bad_cast = ckpt.bf16_cast.model_copy(update={"totals": [cast.model_copy(update={"coding_bit_exact": False})]})
    assert failures(ckpt.model_copy(update={"bf16_cast": bad_cast})) == [
        f"step 2 {cast.candidate}: coding not bit-exact"
    ]


def test_compare_skips_the_same_run_and_reruns_a_changed_one(
    train_config: TrainConfig, zstd_cli: str, empty_comparisons: None, tmp_path: Path
) -> None:
    trained = run_train(train_config)
    cfg = compare_config(trained, tmp_path / "compare", zstd_cli, repeats=1)
    result_file = cfg.out_dir / "compare.json"
    first = run_compare(cfg)
    stamp = result_file.stat().st_mtime_ns
    # With empty comparisons both runs fit in one second, and a key that held the time in seconds would still match.
    time.sleep(1.05)
    assert run_compare(cfg) == first
    assert result_file.stat().st_mtime_ns == stamp
    changed = run_compare(cfg.model_copy(update={"repeats": 2}))
    assert changed.run_key != first.run_key
    assert read_result(result_file, CompareResult) == changed
    retrained = run_train(train_config.model_copy(update={"lr": 2e-3}))
    rerun = run_compare(cfg.model_copy(update={"repeats": 2}))
    assert rerun.run_key != changed.run_key
    assert rerun.train == retrained


def test_compare_reruns_with_another_zstd(
    train_config: TrainConfig, zstd_cli: str, empty_comparisons: None, tmp_path: Path
) -> None:
    trained = run_train(train_config)
    cfg = compare_config(trained, tmp_path / "compare", zstd_cli, repeats=1)
    first = run_compare(cfg)
    other = tmp_path / "bin" / "zstd"
    other.parent.mkdir()
    other.write_text(
        f'#!/bin/sh\nif [ "$1" = --version ]; then echo "zstd v9.9.9"; exit 0; fi\nexec {zstd_cli} "$@"\n',
        encoding="utf-8",
    )
    other.chmod(0o755)
    again = run_compare(cfg.model_copy(update={"zstd": str(other)}))
    assert again.run_key != first.run_key
    assert again.zstd_version == "zstd v9.9.9"


def test_run_key_covers_the_environment(train_config: TrainConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    first = run_train(train_config)
    monkeypatch.setattr("jabara_experiments.common.environment._cpu_model", lambda: "another CPU")
    again = run_train(train_config)
    assert again.run_key != first.run_key
    assert again.environment.cpu_model == "another CPU"


def test_compare_refuses_a_checkpoint_changed_after_training(
    train_config: TrainConfig, zstd_cli: str, builtin_codecs: None, tmp_path: Path
) -> None:
    trained = run_train(train_config)
    target = checkpoint_dir(train_config.out_dir, 2) / MODEL_FILE
    data = bytearray(target.read_bytes())
    data[-1] ^= 1
    target.write_bytes(bytes(data))
    with pytest.raises(RuntimeError, match="SHA-256 differs"):
        run_compare(compare_config(trained, tmp_path, zstd_cli, repeats=1))
    assert not (tmp_path / "compare.json").exists()


def test_a_result_whose_inputs_changed_is_refused_on_read(
    train_config: TrainConfig, zstd_cli: str, empty_comparisons: None, tmp_path: Path
) -> None:
    trained = run_train(train_config)
    run_compare(compare_config(trained, tmp_path, zstd_cli, repeats=1))
    run_train(train_config.model_copy(update={"lr": 2e-3}))
    with pytest.raises(StaleResultError, match="SHA-256 differs"):
        read_result(tmp_path / "compare.json", CompareResult)


def test_an_interrupted_compare_leaves_no_older_result(
    train_config: TrainConfig,
    zstd_cli: str,
    empty_comparisons: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trained = run_train(train_config)
    cfg = compare_config(trained, tmp_path, zstd_cli, repeats=1)
    run_compare(cfg)

    def interrupted(*args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(compare, "compare_checkpoint", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_compare(cfg.model_copy(update={"repeats": 2}))
    assert not (tmp_path / "compare.json").exists()


def test_an_interrupted_training_leaves_no_older_result(
    train_config: TrainConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_train(train_config)

    def interrupted(*args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("jabara_experiments.common.checkpoints.save_checkpoint", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_train(train_config.model_copy(update={"lr": 2e-3}))
    assert not (train_config.out_dir / "train.json").exists()


@pytest.mark.parametrize("trained", ["adamw"], indirect=True)  # with empty comparisons the optimizer changes nothing
def test_a_failed_compare_replaces_the_result_with_the_failure_file(
    trained: TrainResult,
    zstd_cli: str,
    empty_comparisons: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = compare_config(trained, tmp_path, zstd_cli, repeats=1)
    run_compare(cfg)
    with monkeypatch.context() as m:
        m.setattr(compare, "failures", lambda ckpt: [f"step {ckpt.step}: broken"])
        with pytest.raises(RuntimeError, match="step 2: broken"):
            run_compare(cfg.model_copy(update={"repeats": 2}))
    assert not (tmp_path / "compare.json").exists()
    assert read_result(tmp_path / "compare.failed.json", CompareResult).config.repeats == 2
    run_compare(cfg)
    assert (tmp_path / "compare.json").exists()
    assert not (tmp_path / "compare.failed.json").exists()


def test_the_smoke_configs_run_both_scripts(tiny_model: Path, text_file: Path, zstd_cli: str, tmp_path: Path) -> None:
    """The committed CPU smoke configs through the commands of scripts/llm/README.md, in fresh processes. The Hub model
    and the downloaded text are replaced by local files, so the test needs no network; every other field, the random
    init included, is the committed one."""
    train_fields = json.loads((REPO / "config/llm/train/run_train/smoke_cpu.json").read_text(encoding="utf-8"))
    train_fields.update(
        model=str(tiny_model),
        revision=None,
        dataset_path=str(text_file),
        dataset_sha256=sha256_file(text_file),
        out_dir=str(tmp_path / "train"),
    )
    compare_fields = json.loads((REPO / "config/llm/compare/run_compare/smoke_cpu.json").read_text(encoding="utf-8"))
    compare_fields.update(train_result=str(tmp_path / "train" / "train.json"), out_dir=str(tmp_path / "compare"))
    (tmp_path / "train.json").write_text(json.dumps(train_fields), encoding="utf-8")
    (tmp_path / "compare.json").write_text(json.dumps(compare_fields), encoding="utf-8")
    run = [sys.executable, "-I"]
    subprocess.run([*run, "scripts/llm/train/run_train.py", str(tmp_path / "train.json")], cwd=REPO, check=True)
    subprocess.run(
        [*run, "scripts/llm/compare/run_compare.py", str(tmp_path / "compare.json"), f"--zstd={zstd_cli}"],
        cwd=REPO,
        check=True,
    )
    trained = read_result(tmp_path / "train" / "train.json", TrainResult)
    arch = train_fields["random_init"]
    weights = load_records(checkpoint_dir(trained.config.out_dir, trained.checkpoints[0].step) / MODEL_FILE)
    shapes = {r.meta.name.removeprefix("model."): r.meta.shape for r in weights}
    assert shapes["norm.weight"] == (arch["hidden_size"],)
    assert shapes["layers.0.self_attn.q_proj.weight"] == (
        arch["num_attention_heads"] * arch["head_dim"],
        arch["hidden_size"],
    )
    assert shapes["layers.0.self_attn.k_proj.weight"] == (
        arch["num_key_value_heads"] * arch["head_dim"],
        arch["hidden_size"],
    )
    assert shapes["layers.0.mlp.up_proj.weight"] == (arch["intermediate_size"], arch["hidden_size"])
    assert {n.split(".")[1] for n in shapes if n.startswith("layers.")} == {
        str(i) for i in range(arch["num_hidden_layers"])
    }
    result = read_result(tmp_path / "compare" / "compare.json", CompareResult)
    assert result.config.zstd == zstd_cli
    assert len(result.checkpoints) == trained.config.saves
    assert [s.name for s in result.checkpoints[-1].sections] == ["lossless", "quant8", "delta_prev", "delta_first"]


def test_random_init_refuses_a_field_the_model_config_lacks(train_config: TrainConfig) -> None:
    with pytest.raises(ValueError, match=r"\['hiden_size'\] are not fields"):
        run_train(train_config.model_copy(update={"random_init": {"hiden_size": 8}}))


def test_the_environment_records_the_cuda_determinism_switches() -> None:
    """`run_train` sets them only for `cuda`; they are process-wide, so this runs in a fresh process."""
    code = (
        "from jabara_experiments.common.checkpoints import deterministic_cuda\n"
        "from jabara_experiments.common.environment import run_environment\n"
        "before = run_environment('cpu', None)\n"
        "deterministic_cuda()\n"
        "print(before.model_dump_json(), run_environment('cpu', None).model_dump_json(), sep='\\n')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True).stdout
    before, after = (json.loads(line) for line in out.splitlines()[-2:])
    switches = ["deterministic_algorithms", "cudnn_benchmark", "cublas_workspace_config", "float32_matmul_precision"]
    assert [after[k] for k in switches] == [True, False, ":4096:8", "highest"]
    assert after["cudnn_deterministic"] is True
    assert before["deterministic_algorithms"] is False
    cuda = RunEnvironment.model_validate({**after, "device": "cuda"})
    assert expected_bit_reproducible(cuda)
    for switch, off in [*zip(switches, [False, True, None, "high"], strict=True), ("cudnn_deterministic", False)]:
        assert not expected_bit_reproducible(cuda.model_copy(update={switch: off})), switch
    assert not expected_bit_reproducible(cuda.model_copy(update={"device": "mps"}))


def test_a_tree_that_is_not_a_git_checkout_is_refused_with_what_is_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A copy of the files (a `git archive`, a tarball) has no commit to record; no unknown commit is recorded."""
    monkeypatch.setattr(environment, "REPO", tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    with pytest.raises(
        RuntimeError, match=rf"{tmp_path}: `git rev-parse --show-toplevel` failed.*git checkout of the repository"
    ):
        environment.run_environment("cpu", 0)


def _git_in(cwd: Path, *args: str) -> None:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t"}
    env["GIT_COMMITTER_EMAIL"] = "t@t"
    subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=True)


def _copy_code(dest: Path) -> None:
    """The experiment code and the library it measures, without the data or the git metadata."""
    (dest / "src").mkdir(parents=True)
    for package in ("jabara", "jabara_experiments"):
        shutil.copytree(REPO / "src" / package, dest / "src" / package, ignore=shutil.ignore_patterns("__pycache__"))


def _start_run_in(tree: Path) -> subprocess.CompletedProcess[str]:
    """Start a run on the code of `tree`, as a stage does, in a fresh process that imports `tree/src`."""
    code = (
        "from jabara_experiments.common import environment\n"
        "e = environment.run_environment('cpu', None)\n"
        "print(environment.REPO, e.git_commit, e.git_dirty)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(tree / "src")}
    return subprocess.run([sys.executable, "-c", code], cwd=tree, env=env, capture_output=True, text=True, check=False)


def test_a_copy_inside_another_repository_is_refused_at_start(tmp_path: Path) -> None:
    """The outer repository's commit would be recorded with a clean flag for code it does not hold."""
    outer = tmp_path / "outer"
    outer.mkdir()
    _git_in(outer, "init", "-q")
    (outer / ".gitignore").write_text("copy/\n")
    (outer / "notes.txt").write_text("x\n")
    _git_in(outer, "add", ".")
    _git_in(outer, "commit", "-q", "-m", "outer")
    _copy_code(outer / "copy")
    done = _start_run_in(outer / "copy")
    assert done.returncode != 0
    assert "working tree of the git repository whose commit is recorded" in done.stderr
    assert str((outer / "copy").resolve()) in done.stderr
    assert str(outer.resolve()) in done.stderr


def test_a_copy_that_its_own_repository_does_not_track_is_refused_at_start(tmp_path: Path) -> None:
    """Right top level, but the commit holds none of the code: the files are untracked there."""
    tree = tmp_path / "tree"
    _copy_code(tree)
    _git_in(tree, "init", "-q")
    (tree / "notes.txt").write_text("x\n")
    _git_in(tree, "add", "notes.txt")
    _git_in(tree, "commit", "-q", "-m", "notes only")
    done = _start_run_in(tree)
    assert done.returncode != 0
    assert "tracked at that commit" in done.stderr


def test_the_checkout_and_a_git_worktree_of_it_start(tmp_path: Path) -> None:
    done = _start_run_in(REPO)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split()[0] == str(REPO.resolve())
    worktree = tmp_path / "wt"
    _git_in(REPO, "worktree", "add", "--detach", str(worktree), "HEAD")
    try:
        done = _start_run_in(worktree)
    finally:
        _git_in(REPO, "worktree", "remove", "--force", str(worktree))
    assert done.returncode == 0, done.stderr
    assert done.stdout.split()[0] == str(worktree.resolve())


class Spawned:
    """The candidate and environment of every process `compare_isolated` starts, in order."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[tuple[str, dict[str, str]]] = []
        real: Callable[..., object] = subprocess.run

        def run(*args: object, **kwargs: object) -> object:
            if args and args[0] == isolation.CHILD:  # subprocess.run is shared by every caller
                env = kwargs["env"]
                assert isinstance(env, dict)
                self.calls.append((json.loads(str(kwargs["input"]))["candidate"], dict(env)))
            return real(*args, **kwargs)

        monkeypatch.setattr(subprocess, "run", run)


@pytest.mark.parametrize("section", ["lossless", "quant8", "delta_prev"])
def test_isolated_sections_equal_one_call_for_everything_but_the_timings(
    trained: TrainResult, builtin_codecs: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, section: str
) -> None:
    out_dir, optimizer = trained.config.out_dir, trained.config.optimizer
    steps = [c.step for c in trained.checkpoints]
    records = checkpoint_records(checkpoint_dir(out_dir, steps[1]), optimizer)
    names = {"lossless": list(candidates_for()), "quant8": list(QUANTIZERS), "delta_prev": DELTAS}[section]
    base = checkpoint_records(checkpoint_dir(out_dir, steps[0]), optimizer) if section == "delta_prev" else None
    base_file = None if base is None else write_records(tmp_path / "base", base)
    monkeypatch.setenv("MALLOC_ARENA_MAX", "1")
    monkeypatch.setenv("GLIBC_TUNABLES", "glibc.malloc.trim_threshold=1")
    spawned = Spawned(monkeypatch)
    isolated = compare_isolated(write_records(tmp_path / "records", records), base_file, names, threads=2, repeats=3)
    together = bench_compare(records, candidates_for(names), base=base, threads=2, repeats=3)

    assert [r.model_dump(exclude=TIMINGS) for r in isolated.rows] == [
        r.model_dump(exclude=TIMINGS) for r in together.rows
    ]
    assert all(len(r.encode_seconds_all) == 3 and r.encode_seconds == min(r.encode_seconds_all) for r in isolated.rows)
    varying = {"load_average_1m", "optional_packages"}
    assert isolated.environment.model_dump(exclude=varying) == together.environment.model_dump(exclude=varying)
    # one process per candidate and timed pass, in compare's round order, with the allocator at its defaults
    assert [c for c, _ in spawned.calls] == names + names[::-1] + names
    assert all(not any(k.startswith("MALLOC_") or k == "GLIBC_TUNABLES" for k in env) for _, env in spawned.calls)


def two_roles() -> list[TensorRecord]:
    """Two roles of two float32 tensors each: enough for every check of a process's report, quick to measure."""
    data = np.random.default_rng(0).standard_normal(4096).astype("<f4")
    return [
        TensorRecord(TensorMeta(name=f"{role}/{i}", dtype="float32", shape=(1024,), role=role), data[k << 10 :][:1024])
        for k, (role, i) in enumerate((r, i) for r in ("weight", "adam_m") for i in range(2))
    ]


def doctor(monkeypatch: pytest.MonkeyPatch, change: Callable[[int, dict[str, Any]], None]) -> None:
    """Pass what the `i`-th isolated process prints, as JSON, through `change(i, data)` before the parent reads it."""
    real: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run
    count = itertools.count()

    def run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        done = real(*args, **kwargs)
        if args and args[0] == isolation.CHILD and done.returncode == 0:
            data = json.loads(done.stdout)
            change(next(count), data)
            done.stdout = json.dumps(data)
        return done

    monkeypatch.setattr(subprocess, "run", run)


def _report(data: dict[str, Any]) -> dict[str, Any]:
    report: dict[str, Any] = data.get("report", data)
    return report


def _rows(data: dict[str, Any]) -> list[Any]:
    rows: list[Any] = _report(data)["rows"]
    return rows


def _env(data: dict[str, Any]) -> dict[str, Any]:
    env: dict[str, Any] = _report(data)["environment"]
    return env


def _in(process: int, change: Callable[[dict[str, Any]], object]) -> Callable[[int, dict[str, Any]], None]:
    def apply(i: int, data: dict[str, Any]) -> None:
        if i == process:
            change(data)

    return apply


def _two_passes(data: dict[str, Any]) -> None:
    row = _rows(data)[0]
    row["encode_seconds_all"] *= 2


DOCTORED: dict[str, tuple[Callable[[int, dict[str, Any]], None], str]] = {
    "another candidate measured": (
        _in(0, lambda d: [r.update(candidate="zipnn/1") for r in _rows(d)]),
        (
            r"quant8-linear/1, round 0 \(process 1 of 4\): rows\[\*\]\.candidate is \['zipnn/1'\], expected "
            r"\['quant8-linear/1'\]"
        ),
    ),
    "a role dropped": (
        _in(0, lambda d: _report(d).update(rows=_rows(d)[1:])),
        r"process 1 of 4\): rows\[\*\]\.role is \['adam_m'\], expected \['weight', 'adam_m'\]",
    ),
    "a role added": (
        _in(1, lambda d: _rows(d).append({**_rows(d)[0], "role": "probe_role"})),
        r"quant8-log/1, round 0 \(process 2 of 4\): rows\[\*\]\.role is \['weight', 'adam_m', 'probe_role'\]",
    ),
    "two candidates run": (
        _in(0, lambda d: d.update(candidates=["quant8-linear/1", "raw/1"])),
        (
            r"quant8-linear/1, round 0 \(process 1 of 4\): candidates is \['quant8-linear/1', 'raw/1'\], expected "
            r"\['quant8-linear/1'\]"
        ),
    ),
    "another allocator": (
        _in(1, lambda d: d.update(allocator={"libc": "glibc", "version": "1.0"})),
        (
            r"quant8-log/1, round 0 \(process 2 of 4\): allocator is Allocator\(libc='glibc', version='1\.0'\), expected "
            r"Allocator\("
        ),
    ),
    "another round": (_in(0, lambda d: d["job"].update(round=1)), r"process 1 of 4\): job\.round is 1, expected 0"),
    "another candidate asked": (
        _in(0, lambda d: d["job"].update(candidate="zipnn/1")),
        r"job\.candidate is 'zipnn/1', expected 'quant8-linear/1'",
    ),
    "other threads": (_in(0, lambda d: _env(d).update(threads=3)), r"environment\.threads is 3, expected 2"),
    "two timed passes": (_in(0, lambda d: _env(d).update(repeats=2)), r"environment\.repeats is 2, expected 1"),
    "two samples": (
        _in(0, _two_passes),
        r"quant8-linear/1, round 0 \(process 1 of 4\): rows\[weight\]\.encode_seconds_all has 2 entries, expected 1",
    ),
    "another spin": (_in(0, lambda d: _env(d).update(spin_seconds=0.2)), r"environment\.spin_seconds is 0\.2"),
    "another numpy": (_in(0, lambda d: _env(d).update(numpy="0.0")), r"environment\.numpy is '0\.0', expected '"),
    "another torch": (
        _in(1, lambda d: _env(d).update(optional_packages={"torch": "0.0"})),
        r"quant8-log/1, round 0 \(process 2 of 4\): environment\.optional_packages\.torch is '0\.0', expected '",
    ),
    "other raw bytes": (
        _in(0, lambda d: _rows(d)[1].update(raw_bytes=4)),
        r"rows\[adam_m\]\.raw_bytes is 4, expected 8192",
    ),
    "another cpu": (
        _in(1, lambda d: _env(d).update(cpu_model="other cpu")),
        r"quant8-log/1, round 0 \(process 2 of 4\): environment\.cpu_model is 'other cpu', expected ",
    ),
    "other sizes": (
        _in(3, lambda d: _rows(d)[0].update(stored_bytes=1)),
        (
            r"quant8-linear/1, round 1 \(process 4 of 4\): rows\[weight\]\.stored_bytes is 1, expected \d+ as in "
            r"process 1"
        ),
    ),
}


@pytest.mark.parametrize("case", DOCTORED)
def test_the_parent_refuses_a_process_report_that_is_not_what_it_asked_for(
    builtin_codecs: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Each process's report must hold the one candidate, the round, the roles and sizes, and the environment the
    parent asked for; the message names the candidate, the process, and the field."""
    change, message = DOCTORED[case]
    records = write_records(tmp_path / "records", two_roles())
    assert compare_isolated(records, None, list(QUANTIZERS), threads=2, repeats=2).environment.repeats == 2
    doctor(monkeypatch, change)
    with pytest.raises(RuntimeError, match=message):
        compare_isolated(records, None, list(QUANTIZERS), threads=2, repeats=2)


def test_every_environment_field_is_checked() -> None:
    """A field added to BenchEnvironment must be checked against what the parent expects or between processes."""
    checked = set(isolation.expected_environment(2)) | isolation.SAME_IN_EVERY_PROCESS | isolation.PER_PROCESS
    assert checked == set(BenchEnvironment.model_fields)


def test_merge_takes_one_timed_pass_per_round_of_every_candidate() -> None:
    records = two_roles()
    report = bench_compare(records, candidates_for(["zstd/1"]), threads=1)

    def measured(k: int, report: BenchReport = report) -> isolation._Measured:
        job = isolation._Measurement(records=Path("r"), base=None, candidate="zstd/1", threads=1, round=k)
        return isolation._Measured(job=job, candidates=["zstd/1"], allocator=isolation.allocator(), report=report)

    merged = merge([measured(0), measured(1)], ["zstd/1"], repeats=2)
    assert merged.environment.repeats == 2
    assert all(r.encode_seconds_all == r.encode_seconds_all[:1] * 2 for r in merged.rows)
    with pytest.raises(RuntimeError, match=r"zstd/1 weight: timed passes from rounds \[0, 0\], expected one from "):
        merge([measured(0), measured(0)], ["zstd/1"], repeats=2)
    with pytest.raises(RuntimeError, match=r"zstd/1 weight: timed passes from rounds \[0\], expected one from each"):
        merge([measured(0)], ["zstd/1"], repeats=2)


def measure_alone(
    job: isolation._Measurement, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> isolation._Measured:
    """Run the body of an isolated process on `job` in this process, and return what it prints."""
    monkeypatch.setattr(sys, "stdin", io.StringIO(job.model_dump_json()))
    isolation._measure_alone()
    return isolation._Measured.model_validate_json(capsys.readouterr().out)


def test_a_process_runs_its_one_candidate_and_records_it(
    builtin_codecs: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[list[str]] = []
    real: Callable[..., BenchReport] = bench_compare

    def spy(tensors: Sequence[TensorRecord], candidates: Mapping[str, Assigner], **kwargs: object) -> BenchReport:
        calls.append(list(candidates))
        return real(tensors, candidates, **kwargs)

    monkeypatch.setattr(isolation, "compare", spy)
    records = write_records(tmp_path / "records", two_roles())
    job = isolation._Measurement(records=records, base=None, candidate="zstd/1", threads=2, round=0)
    measured = measure_alone(job, monkeypatch, capsys)
    assert calls == [["zstd/1"]]
    assert measured.candidates == ["zstd/1"]
    assert [r.candidate for r in measured.report.rows] == ["zstd/1", "zstd/1"]


def test_reading_the_tensors_stays_out_of_the_timed_passes(
    builtin_codecs: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The clock jumps by an hour while the process reads the checkpoint and the base: a timed pass that took in a
    read, or a time added to it that spans one, holds the hour."""
    offset = [0.0]
    clock, read = time.perf_counter, isolation.read_records
    monkeypatch.setattr(time, "perf_counter", lambda: clock() + offset[0])

    def slow_read(path: Path) -> list[TensorRecord]:
        out = read(path)
        offset[0] += 3600.0
        return out

    monkeypatch.setattr(isolation, "read_records", slow_read)
    records = write_records(tmp_path / "records", two_roles())
    job = isolation._Measurement(records=records, base=records, candidate="xor-delta/1", threads=2, round=0)
    rows = measure_alone(job, monkeypatch, capsys).report.rows
    assert offset[0] == 7200.0
    assert all(s < 3600 for r in rows for s in [*r.encode_seconds_all, *(r.decode_seconds_all or [])])


@pytest.mark.parametrize(
    ("system", "libc", "mac", "expected"),
    [
        ("linux", ("glibc", "2.39"), ("", ("", "", ""), ""), ("glibc", "2.39")),
        ("darwin", ("", ""), ("15.1", ("", "", ""), "arm64"), ("macOS", "15.1")),
        ("linux", ("", ""), ("", ("", "", ""), ""), ("unknown", "")),
    ],
)
def test_the_allocator_is_named_as_the_process_reports_it(
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    libc: tuple[str, str],
    mac: tuple[str, tuple[str, str, str], str],
    expected: tuple[str, str],
) -> None:
    """glibc with its version on Linux, the macOS system allocator with the macOS version, and nothing claimed
    elsewhere: platform.libc_ver() reports no C library on macOS."""
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(platform, "libc_ver", lambda: libc)
    monkeypatch.setattr(platform, "mac_ver", lambda: mac)
    assert (isolation.allocator().libc, isolation.allocator().version) == expected


def test_the_allocator_variables_the_processes_ran_without_are_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("MALLOC_ARENA_MAX", "GLIBC_TUNABLES", "MallocNanoZone"):
        monkeypatch.setenv(name, "1")
    assert isolation.isolation().removed_variables == ["GLIBC_TUNABLES", "MALLOC_ARENA_MAX", "MallocNanoZone"]


@pytest.mark.parametrize("variable", ["LD_PRELOAD", "DYLD_INSERT_LIBRARIES"])
def test_a_preload_variable_stays_out_of_the_processes_and_is_recorded(
    builtin_codecs: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    """A preloaded allocator would replace the one the result names: the processes run without the variable, and the
    result names it as removed."""
    monkeypatch.setenv(variable, "/usr/lib/x86_64-linux-gnu/libjemalloc.so.2")
    spawned = Spawned(monkeypatch)
    compare_isolated(write_records(tmp_path / "records", two_roles()), None, ["zstd/1"], threads=2, repeats=1)
    assert [variable in env for _, env in spawned.calls] == [False]
    assert variable in isolation.isolation().removed_variables


def test_a_library_in_ld_so_preload_is_refused_before_any_process_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loader preloads what /etc/ld.so.preload lists into every process, whatever its environment."""
    listing = tmp_path / "ld.so.preload"
    listing.write_text("/usr/lib/x86_64-linux-gnu/libjemalloc.so.2\n")
    monkeypatch.setattr(isolation, "LD_SO_PRELOAD", listing)
    spawned = Spawned(monkeypatch)
    records = write_records(tmp_path / "records", two_roles())
    with pytest.raises(RuntimeError, match=r"ld\.so\.preload lists /usr/lib/x86_64-linux-gnu/libjemalloc\.so\.2"):
        compare_isolated(records, None, ["zstd/1"], threads=2, repeats=1)
    with pytest.raises(RuntimeError, match=r"ld\.so\.preload"):
        isolation.isolation()
    assert spawned.calls == []


def test_this_process_holds_no_tensor_while_a_process_measures(
    trained: TrainResult, builtin_codecs: None, zstd_cli: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The isolated processes read their own copy of the checkpoint and the base, so this process keeps neither in
    memory while one runs: every array it read from the checkpoint, the base, or the records file is freed by then."""
    arrays: list[weakref.ref[npt.NDArray[Any]]] = []
    called: list[str] = []

    def tracked(read: Callable[..., list[TensorRecord]]) -> Callable[..., list[TensorRecord]]:
        def run(*args: object) -> list[TensorRecord]:
            called.append(read.__name__)
            records = read(*args)
            arrays.extend(weakref.ref(r.data) for r in records if isinstance(r.data, np.ndarray))
            return records

        return run

    monkeypatch.setattr(compare, "checkpoint_records", tracked(compare.checkpoint_records))
    monkeypatch.setattr(compare, "read_records", tracked(isolation.read_records))
    held: list[int] = []
    real = isolation._run_child

    def run_child(job: isolation._Measurement, where: str) -> str:
        gc.collect()
        held.append(sum(a() is not None for a in arrays))
        return real(job, where)

    monkeypatch.setattr(isolation, "_run_child", run_child)
    cfg = compare_config(trained, tmp_path, zstd_cli, repeats=1)
    ckpt = compare.compare_checkpoint(trained, 2, cfg)
    assert [s.name for s in ckpt.sections] == ["lossless", "quant8", "delta_prev", "delta_first"]
    # Each patch must see calls: a patch on a name `compare_checkpoint` no longer reads would track nothing.
    assert {"checkpoint_records", "read_records"} <= set(called)
    assert arrays
    assert held
    assert set(held) == {0}


HANG = "import os, sys, time; open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(600)"


def gone(pid: int) -> bool:
    """Whether no process `pid` runs, after up to ten seconds for the system to reap it."""
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    return False


def test_a_process_gets_only_the_variables_it_needs(
    builtin_codecs: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No token or other variable of the stage reaches a process: only what Python, the thread pools, and the library
    need, and PYTHONUTF8."""
    monkeypatch.setenv("GITHUB_TOKEN", "secret")
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    monkeypatch.setenv("LANG", "C")
    spawned = Spawned(monkeypatch)
    compare_isolated(write_records(tmp_path / "records", two_roles()), None, ["zstd/1"], threads=2, repeats=1)
    ((_, env),) = spawned.calls
    assert env["OMP_NUM_THREADS"] == "3"
    assert env["PATH"] == os.environ["PATH"]
    assert env["PYTHONUTF8"] == "1"
    allowed = {"PATH", "TMPDIR", "PYTHONPATH", "LD_LIBRARY_PATH", "PYTHONUTF8"}
    assert {k for k in env if not k.startswith(isolation.THREAD_VARIABLES)} <= allowed


def test_a_process_that_does_not_finish_in_time_is_killed_and_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_file = tmp_path / "pid"
    monkeypatch.setattr(isolation, "CHILD", [sys.executable, "-c", HANG, str(pid_file)])
    monkeypatch.setattr(isolation, "TIMEOUT_START_SECONDS", 2.0)
    monkeypatch.setattr(isolation, "TIMEOUT_SECONDS_PER_BYTE", 0.0)
    records = write_records(tmp_path / "records", two_roles())
    with pytest.raises(RuntimeError, match=r"zstd/1, round 0 \(process 1 of 1\): no report after 2 s, the limit for "):
        compare_isolated(records, None, ["zstd/1"], threads=2, repeats=1)
    assert gone(int(pid_file.read_text()))


def test_the_timeout_grows_with_the_tensors_a_process_reads() -> None:
    assert isolation.child_timeout(0) == isolation.TIMEOUT_START_SECONDS
    assert isolation.child_timeout(5_900_000_000) > 2 * 3600


PARENT = """
import sys
from pathlib import Path
from jabara_experiments.llm import compare, isolation
isolation.CHILD = [sys.executable, "-c", sys.argv[3], sys.argv[2]]
compare.run_compare(compare.CompareConfig.model_validate_json(Path(sys.argv[1]).read_text()))
"""


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_to_the_stage_ends_its_process_and_removes_its_files(
    trained: TrainResult, zstd_cli: str, tmp_path: Path, signum: int
) -> None:
    out_dir, pid_file = tmp_path / "out", tmp_path / "pid"
    cfg_file = tmp_path / "compare.json"
    cfg_file.write_text(compare_config(trained, out_dir, zstd_cli).model_dump_json())
    parent = subprocess.Popen(
        [sys.executable, "-c", PARENT, str(cfg_file), str(pid_file), HANG], cwd=REPO, stderr=subprocess.PIPE, text=True
    )
    child = None
    try:
        deadline = time.monotonic() + 120
        while not (pid_file.exists() and pid_file.read_text()) and time.monotonic() < deadline:
            assert parent.poll() is None, parent.communicate()[1]
            time.sleep(0.1)
        child = int(pid_file.read_text())
        assert list(out_dir.glob(".archives-*")), "the records file exists while the process runs"
        parent.send_signal(signum)
        parent.wait(timeout=60)
        assert gone(child), "the isolated process outlived the stage"
        assert not list(out_dir.glob(".archives-*")), "the records file outlived the stage"
        assert parent.returncode != 0
    finally:
        parent.kill()
        if child is not None and not gone(child):
            os.kill(child, signal.SIGKILL)
