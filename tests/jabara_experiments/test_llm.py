from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from jabara.bench import candidates_for
from jabara.codecs import codec_ids, get_codec
from jabara_experiments.common.results import read_result
from jabara_experiments.llm.compare import (
    QUANTIZERS,
    CompareConfig,
    CompareResult,
    run_compare,
)
from jabara_experiments.llm.train import (
    MODEL_FILE,
    OPTIMIZER_FILE,
    TrainConfig,
    TrainResult,
    build_optimizers,
    checkpoint_dir,
    run_train,
    sha256_file,
)

from .conftest import make_train_config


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
    assert trained.tied_aliases == ["lm_head.weight"]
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


def test_train_skips_the_same_config_and_reruns_a_changed_one(train_config: TrainConfig) -> None:
    first = run_train(train_config)
    result_file = train_config.out_dir / "train.json"
    stamp = result_file.stat().st_mtime_ns
    assert run_train(train_config) == first
    assert result_file.stat().st_mtime_ns == stamp
    changed = run_train(train_config.model_copy(update={"lr": 2e-3}))
    assert changed.run_key != first.run_key and changed.loss != first.loss
    assert read_result(result_file, TrainResult) == changed


def test_train_reruns_when_a_checkpoint_is_missing(train_config: TrainConfig) -> None:
    run_train(train_config)
    (checkpoint_dir(train_config.out_dir, 4) / OPTIMIZER_FILE).unlink()
    run_train(train_config)
    assert (checkpoint_dir(train_config.out_dir, 4) / OPTIMIZER_FILE).is_file()


def test_compare_rows_are_exact_and_totals_add_up(trained: TrainResult, zstd_cli: str, tmp_path: Path) -> None:
    result = run_compare(compare_config(trained, tmp_path, zstd_cli))
    assert read_result(tmp_path / "compare.json", CompareResult) == result
    assert result.train == trained
    lossless = list(candidates_for())
    assert set(lossless) == {i for i in codec_ids() if get_codec(i).lossless and not get_codec(i).needs_ref}
    sections = [[s.name for s in c.sections] for c in result.checkpoints]
    assert sections == [
        ["lossless", "quant8", "bf16_cast"],
        ["lossless", "quant8", "delta_prev", "bf16_cast"],
        ["lossless", "quant8", "delta_prev", "delta_first", "bf16_cast"],
    ]
    roles = {
        "adamw": {"weight", "adam_m", "adam_v", "step"},
        "muon": {"weight", "adam_m", "adam_v", "step", "muon_momentum"},
    }[trained.config.optimizer]
    for ckpt in result.checkpoints:
        for section in ckpt.sections:
            rows = section.report.rows
            assert all(r.bit_exact for r in rows if r.lossless)
            assert all(r.fallback_tensors == 0 for r in rows)
            assert all(len(r.encode_seconds_all) == 2 for r in rows)
            section_roles = {r.role for r in rows}
            expected_roles = {
                "lossless": roles,
                "quant8": roles - {"weight"},
                "delta_prev": roles,
                "delta_first": roles,
                "bf16_cast": {"weight_bf16_cast"},
            }[section.name]
            assert section_roles == expected_roles
            candidates = {
                "quant8": list(QUANTIZERS),
                "delta_prev": ["xor-delta/1", "sub-delta/1"],
                "delta_first": ["xor-delta/1", "sub-delta/1"],
            }.get(section.name, lossless)
            assert [t.candidate for t in section.totals] == candidates
            for total in section.totals:
                mine = [r for r in rows if r.candidate == total.candidate]
                assert total.raw_bytes == sum(r.raw_bytes for r in mine)
                assert total.stored_bytes == sum(r.stored_bytes for r in mine)
                for i in range(2):
                    assert total.encode_seconds_all[i] == pytest.approx(sum(r.encode_seconds_all[i] for r in mine))
                    assert total.decode_seconds_all is not None
                    assert total.decode_seconds_all[i] == pytest.approx(
                        sum(r.decode_seconds_all[i] for r in mine if r.decode_seconds_all is not None)
                    )
                assert total.bit_exact == all(r.bit_exact for r in mine)
        assert [(t.level, len(t.encode_seconds_all), t.bit_exact) for t in ckpt.tar_zstd] == [
            (3, 2, True),
            (19, 1, True),
        ]
        assert all(0 < t.stored_bytes < t.tar_bytes for t in ckpt.tar_zstd)


def test_compare_skips_the_same_config_and_reruns_a_changed_one(
    trained: TrainResult, zstd_cli: str, tmp_path: Path
) -> None:
    cfg = compare_config(trained, tmp_path, zstd_cli, repeats=1)
    first = run_compare(cfg)
    stamp = (tmp_path / "compare.json").stat().st_mtime_ns
    assert run_compare(cfg) == first
    assert (tmp_path / "compare.json").stat().st_mtime_ns == stamp
    changed = run_compare(cfg.model_copy(update={"repeats": 2}))
    assert changed.run_key != first.run_key
    assert read_result(tmp_path / "compare.json", CompareResult) == changed
