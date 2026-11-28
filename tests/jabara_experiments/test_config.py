from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from jabara_experiments.common.config import load_cli_config
from jabara_experiments.llm.compare import CompareConfig
from jabara_experiments.llm.train import TrainConfig

from .conftest import REPO

COMPARE = {"train_result": "t/train.json", "out_dir": "c", "threads": 2, "repeats": 3, "zstd": "zstd"}


def write(tmp_path: Path, obj: object) -> Path:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def test_loads_file_and_applies_overrides(tmp_path: Path) -> None:
    path = write(tmp_path, COMPARE)
    assert load_cli_config(CompareConfig, path) == CompareConfig.model_validate(COMPARE)
    overridden = load_cli_config(CompareConfig, path, repeats=1, out_dir="elsewhere")
    assert (overridden.repeats, overridden.out_dir, overridden.threads) == (1, Path("elsewhere"), 2)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"colour": "red"}, "Extra inputs are not permitted"),
        ({"repeats": 0}, "greater than 0"),
        ({"threads": "many"}, "valid integer"),
    ],
)
def test_refuses_invalid_fields(tmp_path: Path, change: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        load_cli_config(CompareConfig, write(tmp_path, {**COMPARE, **change}))


def test_refuses_a_missing_field(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="zstd\n  Field required"):
        load_cli_config(CompareConfig, write(tmp_path, {k: v for k, v in COMPARE.items() if k != "zstd"}))


def test_refuses_an_unknown_override(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        load_cli_config(CompareConfig, write(tmp_path, COMPARE), repeat=1)


def test_refuses_a_file_that_is_not_an_object(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="expected a JSON object, got list"):
        load_cli_config(CompareConfig, write(tmp_path, [COMPARE]))


def test_train_config_needs_saves_to_divide_steps() -> None:
    fields = json.loads((REPO / "config/llm/train/run_train/smollm2_135m_adamw.json").read_text(encoding="utf-8"))
    with pytest.raises(ValidationError, match=r"steps \(100\) must be a multiple of saves \(3\)"):
        TrainConfig.model_validate({**fields, "steps": 100})


@pytest.mark.parametrize(
    ("pattern", "model"),
    [("config/llm/train/run_train/*.json", TrainConfig), ("config/llm/compare/run_compare/*.json", CompareConfig)],
)
def test_committed_configs_load(pattern: str, model: type[TrainConfig | CompareConfig]) -> None:
    paths = sorted(REPO.glob(pattern))
    assert [p.stem for p in paths] == ["smoke_cpu", "smollm2_135m_adamw", "smollm2_135m_muon"]
    for path in paths:
        load_cli_config(model, path)


def test_paper_configs_train_on_cuda_and_the_smoke_config_on_cpu() -> None:
    devices = {p.stem: load_cli_config(TrainConfig, p).device for p in REPO.glob("config/llm/train/run_train/*.json")}
    assert devices == {"smoke_cpu": "cpu", "smollm2_135m_adamw": "cuda", "smollm2_135m_muon": "cuda"}


def test_compare_configs_read_the_train_run_of_the_same_name() -> None:
    for path in sorted(REPO.glob("config/llm/compare/run_compare/*.json")):
        compare = load_cli_config(CompareConfig, path)
        train = load_cli_config(TrainConfig, REPO / "config/llm/train/run_train" / path.name)
        assert compare.train_result == train.out_dir / "train.json"
