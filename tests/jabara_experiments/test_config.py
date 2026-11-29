from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from jabara_experiments.common.config import load_cli_config
from jabara_experiments.llm.compare import CompareConfig
from jabara_experiments.llm.overhead import OverheadConfig
from jabara_experiments.llm.report_runs import ReportConfig
from jabara_experiments.llm.resume import ResumeConfig
from jabara_experiments.llm.train import TrainConfig
from jabara_experiments.vision.train import VisionTrainConfig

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


SMOKE = ["smoke_cpu", "smoke_cpu_muon"]
SMOLLM2_135M = ["smollm2_135m_adamw", "smollm2_135m_muon"]
LARGER_MODELS = ["qwen2_5_0_5b_adamw", "smollm2_360m_adamw"]
# Which runs each stage has a config for: the paper runs the larger models through train and compare only.
RUNS_OF_STAGE = {
    "train": SMOKE + SMOLLM2_135M + LARGER_MODELS,
    "compare": SMOKE + SMOLLM2_135M + LARGER_MODELS,
    "resume": SMOKE + SMOLLM2_135M,
    "overhead": SMOKE + SMOLLM2_135M,
}
STAGE_MODELS: dict[str, type[TrainConfig | CompareConfig | ResumeConfig | OverheadConfig]] = {
    "train": TrainConfig,
    "compare": CompareConfig,
    "resume": ResumeConfig,
    "overhead": OverheadConfig,
}


def stage_config_path(stage: str, name: str) -> Path:
    return REPO / f"config/llm/{stage}/run_{stage}/{name}.json"


@pytest.mark.parametrize("stage", list(STAGE_MODELS))
def test_committed_configs_load(stage: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JABARA_LOCAL_SCRATCH", "/local/scratch")
    paths = sorted(REPO.glob(f"config/llm/{stage}/run_{stage}/*.json"))
    assert [p.stem for p in paths] == sorted(RUNS_OF_STAGE[stage])
    for path in paths:
        load_cli_config(STAGE_MODELS[stage], path)


def test_committed_report_configs_load() -> None:
    paths = sorted(REPO.glob("config/llm/report/run_report/*.json"))
    assert [p.stem for p in paths] == ["paper", "smoke_cpu", "smollm2_135m"]
    for path in paths:
        load_cli_config(ReportConfig, path)


def test_paper_configs_train_on_cuda_and_the_smoke_config_on_cpu() -> None:
    devices = {p.stem: load_cli_config(TrainConfig, p).device for p in REPO.glob("config/llm/train/run_train/*.json")}
    assert devices == {name: "cpu" if name in SMOKE else "cuda" for name in RUNS_OF_STAGE["train"]}


def test_the_paper_models_are_pinned_to_the_revisions_the_dry_start_used() -> None:
    pinned = {}
    for name in ("smollm2_135m_adamw", "smollm2_360m_adamw", "qwen2_5_0_5b_adamw"):
        cfg = load_cli_config(TrainConfig, stage_config_path("train", name))
        pinned[name] = (cfg.model, cfg.revision)
    assert pinned == {
        "smollm2_135m_adamw": ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"),
        "smollm2_360m_adamw": ("HuggingFaceTB/SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),
        "qwen2_5_0_5b_adamw": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
    }


def test_the_paper_train_configs_differ_only_in_the_fields_that_are_meant_to() -> None:
    """The three models train with one recipe. A hyperparameter that differs between two of their configs is a
    copy-and-paste slip unless it is listed here."""
    meant_to_differ = {"model", "revision", "out_dir"}
    base = load_cli_config(TrainConfig, stage_config_path("train", "smollm2_135m_adamw")).model_dump(mode="json")
    for name in LARGER_MODELS:
        other = load_cli_config(TrainConfig, stage_config_path("train", name)).model_dump(mode="json")
        assert {f for f in base if base[f] != other[f]} == meant_to_differ, name
    muon = load_cli_config(TrainConfig, stage_config_path("train", "smollm2_135m_muon")).model_dump(mode="json")
    assert {f for f in base if base[f] != muon[f]} == {"optimizer", "out_dir"}


def test_the_paper_compare_configs_differ_only_in_the_paths() -> None:
    meant_to_differ = {"train_result", "out_dir"}
    base = load_cli_config(CompareConfig, stage_config_path("compare", "smollm2_135m_adamw")).model_dump(mode="json")
    for name in [*LARGER_MODELS, "smollm2_135m_muon"]:
        other = load_cli_config(CompareConfig, stage_config_path("compare", name)).model_dump(mode="json")
        assert {f for f in base if base[f] != other[f]} == meant_to_differ, name


@pytest.mark.parametrize(
    ("path", "cls"),
    [
        *((f"config/llm/{s}/run_{s}/smoke_cpu.json", cls) for s, cls in STAGE_MODELS.items()),
        ("config/llm/report/run_report/smoke_cpu.json", ReportConfig),
        ("config/vision/train/run_vision_train/smoke_cpu.json", VisionTrainConfig),
    ],
)
def test_every_field_of_every_config_can_be_overridden_from_the_command_line(
    path: str, cls: type[BaseModel], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`fire` passes `--field=value` as a keyword argument, so a field named like a parameter of `load_cli_config`
    (`model` once was one) fails with a `TypeError`. Each field of each config model is overridden in turn."""
    monkeypatch.setenv("JABARA_LOCAL_SCRATCH", "/local/scratch")
    base = load_cli_config(cls, REPO / path).model_dump(mode="json")
    assert set(cls.model_fields) == set(base)
    for field in cls.model_fields:
        assert load_cli_config(cls, REPO / path, **{field: base[field]}).model_dump(mode="json") == base, field


def test_a_model_override_replaces_the_model_of_the_file() -> None:
    cfg = load_cli_config(TrainConfig, stage_config_path("train", "smoke_cpu"), model="org/Other", revision=None)
    assert (cfg.model, cfg.revision, cfg.optimizer) == ("org/Other", None, "adamw")


@pytest.mark.parametrize("stage", ["compare", "resume", "overhead"])
def test_stage_configs_read_the_train_run_of_the_same_name(stage: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JABARA_LOCAL_SCRATCH", "/local/scratch")
    for path in sorted(REPO.glob(f"config/llm/{stage}/run_{stage}/*.json")):
        cfg = load_cli_config(STAGE_MODELS[stage], path)
        assert isinstance(cfg, (CompareConfig, ResumeConfig, OverheadConfig))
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
