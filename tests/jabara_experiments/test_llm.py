from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from jabara.bench import BenchReport, candidates_for
from jabara.bench import compare as bench_compare
from jabara.files import load_records
from jabara.types import TensorMeta, TensorRecord
from jabara_experiments.common import environment
from jabara_experiments.common.environment import RunEnvironment
from jabara_experiments.common.results import StaleResultError, read_result, sha256_file
from jabara_experiments.llm import compare
from jabara_experiments.llm.compare import (
    QUANTIZERS,
    TIMINGS,
    CompareConfig,
    CompareResult,
    Section,
    checkpoint_records,
    compare_isolated,
    failures,
    merge,
    run_compare,
    tar_zstd,
    write_records,
)
from jabara_experiments.llm.train import (
    MODEL_FILE,
    OPTIMIZER_FILE,
    TrainConfig,
    TrainResult,
    build_optimizers,
    checkpoint_dir,
    expected_bit_reproducible,
    run_train,
)

from .conftest import REPO, baseline_stream, make_train_config

LOSSLESS = ["bytegroup-zstd/1", "raw/1", "zipnn/1", "zstd/1"]
DELTAS = ["xor-delta/1", "sub-delta/1"]


@pytest.fixture(scope="module", params=["adamw", "muon"])
def trained(
    request: pytest.FixtureRequest, tiny_model: Path, text_file: Path, tmp_path_factory: pytest.TempPathFactory
) -> TrainResult:
    out = tmp_path_factory.mktemp(f"train-{request.param}")
    return run_train(make_train_config(tiny_model, text_file, out, optimizer=request.param))


def compare_config(trained: TrainResult, out_dir: Path, zstd: str, repeats: int = 2) -> CompareConfig:
    return CompareConfig(
        train_result=trained.config.out_dir / "train.json", out_dir=out_dir, threads=2, repeats=repeats, zstd=zstd
    )


def test_train_writes_a_complete_result(trained: TrainResult) -> None:
    cfg = trained.config
    assert read_result(cfg.out_dir / "train.json", TrainResult) == trained
    assert len(trained.loss) == 6 and all(math.isfinite(x) for x in trained.loss)
    assert [c.step for c in trained.checkpoints] == [2, 4, 6]
    assert trained.environment.device == "cpu" and trained.expected_bit_reproducible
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
        assert not missing and not unexpected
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
    assert changed.run_key != first.run_key and changed.loss != first.loss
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


def test_compare_rows_are_exact_and_totals_add_up(
    trained: TrainResult, zstd_cli: str, builtin_codecs: None, tmp_path: Path
) -> None:
    result = run_compare(compare_config(trained, tmp_path, zstd_cli))
    assert read_result(tmp_path / "compare.json", CompareResult) == result
    assert result.isolation.candidates_per_process == 1 and result.isolation.libc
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
    trained: TrainResult, zstd_cli: str, builtin_codecs: None, tmp_path: Path
) -> None:
    from safetensors.torch import load_file

    result = run_compare(compare_config(trained, tmp_path, zstd_cli, repeats=1))
    for c, ckpt in zip(trained.checkpoints, result.checkpoints):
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


def test_compare_records_dtypes_and_archive_round_trips(
    trained: TrainResult, zstd_cli: str, builtin_codecs: None, tmp_path: Path
) -> None:
    result = run_compare(compare_config(trained, tmp_path, zstd_cli, repeats=1))
    roles = ["adam_m", "adam_v", "step", "weight"] + (["muon_momentum"] if trained.config.optimizer == "muon" else [])
    for i, (c, ckpt) in enumerate(zip(trained.checkpoints, result.checkpoints)):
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
    assert check.errors and all("broken on purpose" in e for e in check.errors)


def _stored_by_candidate(report: BenchReport) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in report.rows:
        out[row.candidate] = out.get(row.candidate, 0) + row.stored_bytes
    return out


def test_compare_numbers_match_a_recomputation_from_the_files(
    trained: TrainResult, zstd_cli: str, builtin_codecs: None, tmp_path: Path
) -> None:
    """Delta rows, file sizes, and the tar | zstd baseline recomputed from the checkpoint files with the library's
    own loader, `tarfile`, and the zstd command line tool, not with the compare stage's helpers."""
    cfg = compare_config(trained, tmp_path, zstd_cli, repeats=1)
    result = run_compare(cfg)
    dirs = [checkpoint_dir(trained.config.out_dir, c.step) for c in trained.checkpoints]
    records = [load_records(d) for d in dirs]
    expected_bases = [(None, None), (0, None), (1, 0)]
    for i, ckpt in enumerate(result.checkpoints):
        by_name: dict[str, Section] = {s.name: s for s in ckpt.sections}
        for name, base_index in zip(("delta_prev", "delta_first"), expected_bases[i]):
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
            cmd = [zstd_cli, f"-{row.level}", f"-T{cfg.threads}", "-q", "-c"]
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


def test_failures_finds_a_lossless_row_that_is_not_exact(
    trained: TrainResult, zstd_cli: str, builtin_codecs: None, tmp_path: Path
) -> None:
    ckpt = run_compare(compare_config(trained, tmp_path, zstd_cli, repeats=1)).checkpoints[0]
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
    train_config: TrainConfig, zstd_cli: str, builtin_codecs: None, tmp_path: Path
) -> None:
    trained = run_train(train_config)
    cfg = compare_config(trained, tmp_path / "compare", zstd_cli, repeats=1)
    result_file = cfg.out_dir / "compare.json"
    first = run_compare(cfg)
    stamp = result_file.stat().st_mtime_ns
    assert run_compare(cfg) == first
    assert result_file.stat().st_mtime_ns == stamp
    changed = run_compare(cfg.model_copy(update={"repeats": 2}))
    assert changed.run_key != first.run_key
    assert read_result(result_file, CompareResult) == changed
    retrained = run_train(train_config.model_copy(update={"lr": 2e-3}))
    rerun = run_compare(cfg.model_copy(update={"repeats": 2}))
    assert rerun.run_key != changed.run_key and rerun.train == retrained


def test_compare_reruns_with_another_zstd(
    train_config: TrainConfig, zstd_cli: str, builtin_codecs: None, tmp_path: Path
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
    train_config: TrainConfig, zstd_cli: str, builtin_codecs: None, tmp_path: Path
) -> None:
    trained = run_train(train_config)
    run_compare(compare_config(trained, tmp_path, zstd_cli, repeats=1))
    run_train(train_config.model_copy(update={"lr": 2e-3}))
    with pytest.raises(StaleResultError, match="SHA-256 differs"):
        read_result(tmp_path / "compare.json", CompareResult)


def test_an_interrupted_compare_leaves_no_older_result(
    train_config: TrainConfig, zstd_cli: str, builtin_codecs: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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

    monkeypatch.setattr("jabara_experiments.llm.train._save", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_train(train_config.model_copy(update={"lr": 2e-3}))
    assert not (train_config.out_dir / "train.json").exists()


def test_a_failed_compare_replaces_the_result_with_the_failure_file(
    trained: TrainResult, zstd_cli: str, builtin_codecs: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    assert (tmp_path / "compare.json").exists() and not (tmp_path / "compare.failed.json").exists()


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
    assert result.config.zstd == zstd_cli and len(result.checkpoints) == trained.config.saves
    assert [s.name for s in result.checkpoints[-1].sections] == ["lossless", "quant8", "delta_prev", "delta_first"]


def test_random_init_refuses_a_field_the_model_config_lacks(train_config: TrainConfig) -> None:
    with pytest.raises(ValueError, match=r"\['hiden_size'\] are not fields"):
        run_train(train_config.model_copy(update={"random_init": {"hiden_size": 8}}))


def test_the_environment_records_the_cuda_determinism_switches() -> None:
    """`run_train` sets them only for `cuda`; they are process-wide, so this runs in a fresh process."""
    code = (
        "from jabara_experiments.llm.train import _deterministic_cuda\n"
        "from jabara_experiments.common.environment import run_environment\n"
        "before = run_environment('cpu', None)\n"
        "_deterministic_cuda()\n"
        "print(before.model_dump_json(), run_environment('cpu', None).model_dump_json(), sep='\\n')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True).stdout
    before, after = (json.loads(line) for line in out.splitlines()[-2:])
    switches = ["deterministic_algorithms", "cudnn_benchmark", "cublas_workspace_config", "float32_matmul_precision"]
    assert [after[k] for k in switches] == [True, False, ":4096:8", "highest"]
    assert after["cudnn_deterministic"] is True and before["deterministic_algorithms"] is False
    cuda = RunEnvironment.model_validate({**after, "device": "cuda"})
    assert expected_bit_reproducible(cuda)
    for switch, off in [*zip(switches, [False, True, None, "high"]), ("cudnn_deterministic", False)]:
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
    assert str((outer / "copy").resolve()) in done.stderr and str(outer.resolve()) in done.stderr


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
        real = subprocess.run

        def run(*args: object, **kwargs: object) -> object:
            if args and args[0] == [
                sys.executable,
                "-m",
                compare.__name__,
            ]:  # subprocess.run is shared by every caller
                self.calls.append((json.loads(str(kwargs["input"]))["candidate"], dict(kwargs["env"])))  # type: ignore[call-overload]
            return real(*args, **kwargs)  # type: ignore[call-overload]

        monkeypatch.setattr(compare.subprocess, "run", run)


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


def test_merge_refuses_processes_that_disagree_on_more_than_timings(tmp_path: Path) -> None:
    records = [TensorRecord(TensorMeta(name="w", dtype="float32", shape=(64,), role="weight"), np.ones(64, "<f4"))]
    one = bench_compare(records, candidates_for(["zstd/1"]), threads=1)
    assert merge([one, one], ["zstd/1"]).rows[0].encode_seconds_all == one.rows[0].encode_seconds_all * 2
    other = one.model_copy(update={"rows": [one.rows[0].model_copy(update={"stored_bytes": 1})]})
    with pytest.raises(RuntimeError, match="disagree on more than the timings"):
        merge([one, other], ["zstd/1"])
    threads = one.model_copy(update={"environment": one.environment.model_copy(update={"threads": 3})})
    with pytest.raises(RuntimeError, match="different environments"):
        merge([one, threads], ["zstd/1"])
