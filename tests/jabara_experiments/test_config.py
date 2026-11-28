from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from jabara_experiments.common.config import load_cli_config
from jabara_experiments.llm.compare import CompareConfig
from jabara_experiments.llm.overhead import OverheadConfig
from jabara_experiments.llm.resume import ResumeConfig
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
    [
        ("config/llm/train/run_train/*.json", TrainConfig),
        ("config/llm/compare/run_compare/*.json", CompareConfig),
        ("config/llm/resume/run_resume/*.json", ResumeConfig),
        ("config/llm/overhead/run_overhead/*.json", OverheadConfig),
    ],
)
def test_committed_configs_load(
    pattern: str,
    model: type[TrainConfig | CompareConfig | ResumeConfig | OverheadConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("JABARA_LOCAL_SCRATCH", "/local/scratch")
    paths = sorted(REPO.glob(pattern))
    assert [p.stem for p in paths] == ["smoke_cpu", "smoke_cpu_muon", "smollm2_135m_adamw", "smollm2_135m_muon"]
    for path in paths:
        load_cli_config(model, path)


def test_paper_configs_train_on_cuda_and_the_smoke_config_on_cpu() -> None:
    devices = {p.stem: load_cli_config(TrainConfig, p).device for p in REPO.glob("config/llm/train/run_train/*.json")}
    assert devices == {
        "smoke_cpu": "cpu",
        "smoke_cpu_muon": "cpu",
        "smollm2_135m_adamw": "cuda",
        "smollm2_135m_muon": "cuda",
    }


@pytest.mark.parametrize("stage", ["compare", "resume", "overhead"])
def test_stage_configs_read_the_train_run_of_the_same_name(stage: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JABARA_LOCAL_SCRATCH", "/local/scratch")
    models: dict[str, type[CompareConfig | ResumeConfig | OverheadConfig]] = {
        "compare": CompareConfig,
        "resume": ResumeConfig,
        "overhead": OverheadConfig,
    }
    for path in sorted(REPO.glob(f"config/llm/{stage}/run_{stage}/*.json")):
        cfg: CompareConfig | ResumeConfig | OverheadConfig = load_cli_config(models[stage], path)
        train = load_cli_config(TrainConfig, REPO / "config/llm/train/run_train" / path.name)
        assert cfg.train_result == train.out_dir / "train.json"
        # The checks run_resume and run_overhead make before anything runs.
        if isinstance(cfg, ResumeConfig):
            assert cfg.from_step + cfg.resume_steps <= train.steps
        if isinstance(cfg, OverheadConfig):
            assert cfg.train_steps + 1 <= train.steps


@pytest.mark.parametrize("value", [None, ""])
def test_paper_overhead_configs_need_node_local_storage_named_explicitly(
    value: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The paper configs measure under $JABARA_LOCAL_SCRATCH; unset or empty, they are refused rather than run
    somewhere else."""
    if value is None:
        monkeypatch.delenv("JABARA_LOCAL_SCRATCH", raising=False)
    else:
        monkeypatch.setenv("JABARA_LOCAL_SCRATCH", value)
    for name in ("smollm2_135m_adamw", "smollm2_135m_muon"):
        with pytest.raises(ValidationError, match="JABARA_LOCAL_SCRATCH is not set"):
            load_cli_config(OverheadConfig, REPO / f"config/llm/overhead/run_overhead/{name}.json")
    monkeypatch.setenv("JABARA_LOCAL_SCRATCH", "/local/scratch")
    cfg = load_cli_config(OverheadConfig, REPO / "config/llm/overhead/run_overhead/smollm2_135m_adamw.json")
    assert cfg.work_dir == Path("/local/scratch/jabara/overhead/smollm2_135m_adamw")
