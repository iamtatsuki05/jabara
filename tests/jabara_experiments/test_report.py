"""The report stage: the smoke runs of the four stages, then the report, checked against a recomputation from the raw
JSON of the result files, against the paper checker's rules, and against broken inputs and broken code."""

from __future__ import annotations

import contextlib
import dataclasses
import getpass
import hashlib
import json
import math
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel, ValidationError

from jabara.bench import BenchRow
from jabara_experiments.common import environment
from jabara_experiments.common.config import load_cli_config
from jabara_experiments.common.results import sha256_file
from jabara_experiments.llm import compare as compare_stage
from jabara_experiments.llm import report, report_format, report_keys, report_runs
from jabara_experiments.llm.compare import CompareConfig, Section, run_compare
from jabara_experiments.llm.overhead import LoadSample, OverheadConfig, load_summary, run_overhead
from jabara_experiments.llm.report import build, key_table_markdown, load_spec, outputs
from jabara_experiments.llm.report_format import ColumnSpec, Diverged, Exact, Format, ReportSpec, RowSpec, format_value
from jabara_experiments.llm.report_runs import ReportConfig, ReportRefused
from jabara_experiments.llm.resume import ResumeConfig, ResumeResult, loss_diffs, run_resume
from jabara_experiments.llm.train import TrainConfig, run_train
from jabara_experiments.vision.train import VisionTrainConfig, run_vision_train

from .conftest import REPO, build_once, only_builtin_codecs, shared_temp

M = TypeVar("M", bound=BaseModel)

VARIANTS = ("smoke_cpu", "smoke_cpu_muon")
OTHER = "smoke_cpu_other"
# A third model through all four stages, AdamW and Muon: a secondary run whose resume and overhead results differ from
# the primary model's, so a key taken from the wrong run differs from the right one.
THIRD = ("smoke_cpu_third", "smoke_cpu_third_muon")
# The secondary models have other tensor sizes than the primary model (the committed smoke configs' random init).
OTHER_INIT = {"hidden_size": 48, "intermediate_size": 96}
THIRD_INIT = {"hidden_size": 24, "intermediate_size": 48, "num_hidden_layers": 3}
STAGES: tuple[report_runs.Stage, ...] = ("train", "compare", "resume", "overhead")
VISION = "vision/smoke_cpu"  # the name the report gives the vision run: its train directory's name, under vision/
# The vision keys and the pooled keys they mirror.
VISION_TWINS = {
    "vision-num-checkpoints": "setup-num-checkpoints",
    "vision-ratio-whole-best-codec": "ratio-whole-best-codec",
    "vision-ratio-whole-best": "ratio-whole-best",
    "vision-ratio-whole-zstd": "ratio-whole-zstd",
}
# The 35 inline keys of the paper's NUMBERS-NEEDED.md, which its scripts/check_numbers.py requires numbers.tex to hold,
# no more and no fewer.
PAPER_KEYS = {
    "setup-models",
    "setup-optimizers",
    "setup-num-runs",
    "setup-num-checkpoints",
    "setup-dtypes",
    "setup-raw-gb",
    "setup-threads",
    "setup-repeats",
    "setup-cpu",
    "ratio-whole-best-codec",
    "ratio-whole-best",
    "ratio-whole-zstd",
    "delta-interval",
    "ratio-weight-delta",
    "vision-num-checkpoints",
    "vision-ratio-whole-best-codec",
    "vision-ratio-whole-best",
    "vision-ratio-whole-zstd",
    "exact-tensors",
    "total-tensors",
    "resume-steps",
    "resume-maxdiff-hf",
    "resume-maxdiff-lightning",
    "resume-maxdiff-baseline",
    "resume-restored-tensors-hf",
    "quant-resume-maxdiff-log",
    "quant-resume-maxdiff-linear",
    "save-checkpoint-gb",
    "save-seconds-plain",
    "save-seconds-jabara",
    "load-seconds-plain",
    "load-seconds-jabara",
    "loc-codec",
    "loc-schema",
    "loc-assigner",
}
# NUMBERS-NEEDED.md: the tables' rows in order, and their columns after the codec column.
TABLE_ROWS = {
    "lossless": [
        ("zstd/1", "lossless"),
        ("bytegroup-zstd/1", "lossless"),
        ("zipnn/1", "lossless"),
        ("xor-delta/1", "delta_prev"),
        ("sub-delta/1", "delta_prev"),
    ],
    "lossy": [("quant8-linear/1", "quant8"), ("quant8-log/1", "quant8")],
}
TABLE_COLUMNS = {"lossless": 6, "lossy": 6}


@dataclass(frozen=True)
class Smoke:
    root: Path
    config_file: Path
    config: ReportConfig
    dirs: dict[str, dict[str, Path]]
    vision: dict[str, Path]


def _clean_tree(m: pytest.MonkeyPatch) -> None:
    """The stages record whether the working tree differs from its commit, and the report refuses a result from a
    dirty tree. Tests also run on a tree with uncommitted changes, so here the stages see a clean one; the refusal has
    its own test."""
    real = environment._git
    m.setattr(environment, "_git", lambda *args: "" if args[0] == "status" else real(*args))


def _config(stage: str, variant: str) -> Path:
    return REPO / f"config/llm/{stage}/run_{stage}/{variant}.json"


def _vision_config(stage: str, variant: str = "smoke_cpu") -> Path:
    script = "vision_train" if stage == "train" else stage
    return REPO / f"config/vision/{stage}/run_{script}/{variant}.json"


def _vision_dirs(root: Path) -> dict[str, Path]:
    """The vision smoke run's train and compare directories."""
    return {s: root / "vision" / s / "smoke_cpu" for s in ("train", "compare")}


def _committed(cls: type[M], stage: str, variant: str, /, **fields: object) -> M:
    """The committed config with `fields` replaced."""
    return cls.model_validate({**_json(_config(stage, variant)), **fields})


def _vision_committed(cls: type[M], stage: str, /, **fields: object) -> M:
    """The committed vision smoke config with `fields` replaced."""
    return cls.model_validate({**_json(_vision_config(stage)), **fields})


@pytest.fixture(scope="session")
def smoke_runs(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Smoke:
    """The smoke runs and their report, built once per test session. The pytest-xdist workers share the build out: each
    takes the parts (`_smoke_parts`) that no other worker has taken and whose inputs are built, until all are built.
    Tests must not change these files: `copied` gives a test copies to break."""
    root = shared_temp(tmp_path_factory) / "report-smoke"
    parts = _smoke_parts(
        root,
        request.getfixturevalue("tiny_model"),
        request.getfixturevalue("text_file"),
        request.getfixturevalue("zstd_cli"),
    )
    while [name for name in parts if not _build_part(parts, name)]:
        time.sleep(1)
    config_file = root / "report.json"
    raw = _json(config_file)
    return Smoke(root, config_file, ReportConfig.model_validate(raw), _smoke_dirs(root), _vision_dirs(root))


@pytest.fixture
def smoke(smoke_runs: Smoke, monkeypatch: pytest.MonkeyPatch) -> Smoke:
    """The smoke runs, with the stage configs they ran with taken for committed ones (see `_test_configs`)."""
    _test_configs(monkeypatch, smoke_runs.root)
    return smoke_runs


def _other_dirs(root: Path) -> dict[str, Path]:
    """The run of a second model that has train and compare results only."""
    return {s: root / s / OTHER for s in ("train", "compare")}


def _third_dirs(root: Path) -> dict[str, dict[str, Path]]:
    return {v: {s: root / s / v for s in STAGES} for v in THIRD}


def _test_configs(m: pytest.MonkeyPatch, root: Path) -> None:
    """The report requires each result's config to equal a config committed for its stage. The smoke runs replace the
    Hub model, the downloaded text, and the directories of the committed smoke configs by local ones, so here the
    configs they ran with, which `_build_smoke` saved under root/configs/, count as committed as well. The script in
    a fresh process sees only the committed ones (`test_the_script_refuses_runs_no_committed_config_describes`)."""
    real = report_runs.committed_configs

    def committed(
        stage: report_runs.Stage, commit: str, pipeline: report_runs.Pipeline = "llm"
    ) -> dict[str, BaseModel | str]:
        if pipeline == "vision":
            path = root / "configs" / "vision" / stage / "smoke_cpu.json"
            saved: dict[str, BaseModel | str] = {
                f"tests: configs/vision/{stage}/smoke_cpu.json": report_runs.VISION_CONFIGS[stage].model_validate_json(
                    path.read_bytes()
                )
            }
            return {**real(stage, commit, pipeline), **saved}
        saved = {
            f"tests: configs/{stage}/{v}.json": report_runs.STAGE_CONFIGS[stage].model_validate_json(
                (root / "configs" / stage / f"{v}.json").read_bytes()
            )
            for v in (*VARIANTS, OTHER, *THIRD)
            if (root / "configs" / stage / f"{v}.json").exists()
        }
        return {**real(stage, commit), **saved}

    m.setattr(report_runs, "committed_configs", committed)


def _smoke_dirs(root: Path) -> dict[str, dict[str, Path]]:
    return {v: {s: root / s / v for s in STAGES} for v in VARIANTS}


@dataclass(frozen=True)
class _Part:
    """One stage of one smoke run: `build` writes `out` once the parts named in `needs` are built."""

    out: Path
    build: Callable[[], object]
    needs: tuple[str, ...] = ()


def _build_part(parts: dict[str, _Part], name: str) -> bool:
    """Whether part `name` is built, after building it here if its inputs are built and no other worker holds it."""
    part = parts[name]
    return all(_build_part(parts, n) for n in part.needs) and build_once(part.out, part.build, wait=False)


def _smoke_parts(root: Path, tiny_model: Path, text_file: Path, zstd_cli: str) -> dict[str, _Part]:
    """The committed smoke configs of the four stages, AdamW and Muon, with the Hub model and the downloaded text
    replaced by local files and every output under `root`; then the committed smoke report config, with the same
    directories. Every run reads the model and the text from one copy under root/inputs, whichever worker builds it:
    the report counts runs whose model paths differ as runs of different models."""
    inputs = root / "inputs"
    vision = _vision_dirs(root)
    local = {"revision": None, "dataset_path": inputs / text_file.name, "dataset_sha256": sha256_file(text_file)}
    # variant: the committed config it starts from, its model under inputs/, and the fields its random_init replaces.
    # The second model (a copy of the local model under another name) runs train and compare only; the third model
    # runs all four stages, with AdamW and with Muon.
    runs: dict[str, tuple[str, str, dict[str, int]]] = {
        **{v: (v, tiny_model.name, {}) for v in VARIANTS},
        OTHER: ("smoke_cpu", "other-model", OTHER_INIT),
        THIRD[0]: ("smoke_cpu", "third-model", THIRD_INIT),
        THIRD[1]: ("smoke_cpu_muon", "third-model", THIRD_INIT),
    }

    def saved(path: Path, config: M) -> M:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(config.model_dump_json(), encoding="utf-8")
        return config

    def copy_inputs() -> None:
        inputs.mkdir(parents=True)
        shutil.copy(text_file, inputs / text_file.name)
        for model in (tiny_model.name, "other-model", "third-model"):
            shutil.copytree(tiny_model, inputs / model)

    def stage(name: str, variant: str, cls: type[M], run: Callable[[M], object], **fields: object) -> _Part:
        out = root / name / variant
        if name != "train":
            fields["train_result"] = root / "train" / variant / "train.json"

        def build() -> None:
            config = _committed(cls, name, runs[variant][0], **fields, out_dir=out)
            with _stage_patches(root):
                run(saved(root / "configs" / name / f"{variant}.json", config))

        return _Part(out, build, ("inputs",) if name == "train" else (f"train/{variant}",))

    def vision_train() -> None:
        # It saves 2 checkpoints, where each language-model run saves 3: a vision key read from a language-model run
        # (or the other way round) then has another value.
        config = _vision_committed(VisionTrainConfig, "train", out_dir=vision["train"], steps=4, saves=2)
        with _stage_patches(root):
            run_vision_train(saved(root / "configs" / "vision" / "train" / "smoke_cpu.json", config))

    def vision_compare() -> None:
        # The same conditions as the language-model smoke compares (the committed configs say threads 2 and repeats 2
        # in both); zstd level 19 on the 89 MB tar of a ResNet-18 checkpoint is left out, as in test_vision.
        fields = {"train_result": vision["train"] / "train.json", "out_dir": vision["compare"], "zstd": zstd_cli}
        config = _vision_committed(CompareConfig, "compare", **fields)
        with _stage_patches(root) as m:
            m.setattr(compare_stage, "ZSTD_LEVELS", (3,))
            run_compare(saved(root / "configs" / "vision" / "compare" / "smoke_cpu.json", config))

    def build_report() -> None:
        raw = _json(_config("report", "smoke_cpu"))
        raw["runs"] = [{s: str(p) for s, p in _smoke_dirs(root)[v].items()} for v in VARIANTS]
        raw["vision"] = {s: str(p) for s, p in vision.items()}
        raw["out_dir"] = str(root / "out")
        with _stage_patches(root):
            report.run_report(ReportConfig.model_validate(raw))
        (root / "report.json").write_text(json.dumps(raw), encoding="utf-8")

    parts = {"inputs": _Part(inputs, copy_inputs), "vision/train": _Part(vision["train"], vision_train)}
    for variant, (base, model, init) in runs.items():
        random_init = {**_json(_config("train", base))["random_init"], **init}
        fields = {**local, "model": str(inputs / model), "random_init": random_init}
        parts[f"train/{variant}"] = stage("train", variant, TrainConfig, run_train, **fields)
    for variant in runs:
        parts[f"compare/{variant}"] = stage("compare", variant, CompareConfig, run_compare, zstd=zstd_cli)
    parts["vision/compare"] = _Part(vision["compare"], vision_compare, ("vision/train",))
    for variant in (*VARIANTS, *THIRD):
        parts[f"resume/{variant}"] = stage("resume", variant, ResumeConfig, run_resume)
        work_dir = root / "work" / variant
        parts[f"overhead/{variant}"] = stage("overhead", variant, OverheadConfig, run_overhead, work_dir=work_dir)
    # Last: `_test_configs` reads the configs of every run saved by then.
    parts["report"] = _Part(root / "out", build_report, tuple(parts))
    return parts


@contextlib.contextmanager
def _stage_patches(root: Path) -> Iterator[pytest.MonkeyPatch]:
    """What every smoke stage runs under: a clean working tree, Jabara's own codecs, and the configs the runs were
    saved with taken for committed ones."""
    with pytest.MonkeyPatch.context() as m:
        _clean_tree(m)
        only_builtin_codecs(m)
        _test_configs(m, root)
        yield m


# --- an independent recomputation from the raw JSON -------------------------------------------------------------


def _json(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def two_significant(x: float) -> str:
    digits = 1 - math.floor(math.log10(abs(x)))
    text = f"{x:.{digits}f}"
    return f"{x:.{digits - 1}f}" if len(text.lstrip("-0.")) > 2 else text  # 0.0996 rounds up to 0.10


def fmt1(x: float) -> str:
    """One decimal place, or two significant digits for a non-zero value that would print as 0.0."""
    return two_significant(x) if x != 0 and f"{x:.1f}" == "0.0" else f"{x:.1f}"


def fmt_int(x: float) -> str:
    return two_significant(x) if x != 0 and round(x) == 0 else f"{round(x):,}"


def fmt_sci(x: float) -> str:
    """Two significant digits: scientific below 1, positional from 1 up."""
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.1e}".split("e")
    if int(exponent) >= 0:
        return f"{float(mantissa) * 10 ** int(exponent):,.{max(0, 1 - int(exponent))}f}"
    return f"${mantissa}{{\\times}}10^{{{int(exponent)}}}$"


def fmt_loss(diff: float | tuple[int, float | None]) -> str:
    if isinstance(diff, tuple):
        step, before = diff
        return f"diverged at step {step}" + (
            "" if before is None else f", after differing by at most {fmt_sci(before)}"
        )
    return fmt_sci(diff)


def section_rows(compares: list[Any], section: str, candidate: str, role: str | None = None) -> list[Any]:
    return [
        row
        for c in compares
        for ckpt in c["checkpoints"]
        for s in ckpt["sections"]
        if s["name"] == section
        for row in s["report"]["rows"]
        if row["candidate"] == candidate and (role is None or row["role"] == role)
    ]


def expected_cells(compares: list[Any]) -> dict[str, list[list[tuple[float, str]]]]:
    """Every cell of both tables as (value, formatted text): sizes as sum over sum, throughput as total bytes over the
    total of each row's best (smallest) pass, errors as the largest."""
    out: dict[str, list[list[tuple[float, str]]]] = {"lossless": [], "lossy": []}
    for candidate, section in TABLE_ROWS["lossless"]:
        row = []
        for role in ("weight", "adam_m", "adam_v", None):
            rows = section_rows(compares, section, candidate, role)
            size = 100 * sum(r["stored_bytes"] for r in rows) / sum(r["raw_bytes"] for r in rows)
            row.append((size, fmt1(size)))
        rows = section_rows(compares, section, candidate)
        for kind in ("encode", "decode"):
            rate = sum(r["raw_bytes"] for r in rows) / sum(min(r[f"{kind}_seconds_all"]) for r in rows) / 1e6
            row.append((rate, fmt_int(rate)))
        out["lossless"].append(row)
    for candidate, section in TABLE_ROWS["lossy"]:
        row = []
        for role in ("weight", "adam_m", "adam_v"):
            rows = section_rows(compares, section, candidate, role)
            size = 100 * sum(r["stored_bytes"] for r in rows) / sum(r["raw_bytes"] for r in rows)
            err = max(r["max_abs_err"] for r in rows)
            row += [(size, fmt1(size)), (err, fmt_sci(err))]
        out["lossy"].append(row)
    return out


def _loss_diff(runs: dict[str, Any], name: str, first_step: int) -> tuple[Any, Any]:
    """(largest, last) absolute loss difference of run `name` against original_a; for a run whose loss is not finite
    at some step, (step, largest before it) twice."""
    a, b = runs[name]["loss"], runs["original_a"]["loss"]
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        if not (math.isfinite(x) and math.isfinite(y)):
            diverged = (first_step + i, max(abs(p - q) for p, q in zip(a[:i], b[:i], strict=True)) if i else None)
            return diverged, diverged
    d = [abs(x - y) for x, y in zip(a, b, strict=True)]
    return max(d), d[-1]


def expected_run_keys(
    resumed: dict[str, Any], measured: dict[str, Any], quant_codec: str
) -> dict[str, tuple[Any, str]]:
    """The resume and overhead keys of one run, from the losses, the archive stats, and the samples."""
    steps = resumed["config"]["resume_steps"]
    out: dict[str, tuple[Any, str]] = {"resume-steps": (steps, f"{steps:,}")}
    first = resumed["config"]["from_step"] + 1
    runs = {fw: {r["name"]: r for r in resumed[fw]["runs"]} for fw in ("hf", "lightning")}
    for fw in ("hf", "lightning"):
        largest, last = _loss_diff(runs[fw], "jabara", first)
        out[f"resume-maxdiff-{fw}"] = (largest, fmt_sci(largest))
        out[f"resume-finaldiff-{fw}"] = (last, fmt_sci(last))
        largest, _ = _loss_diff(runs[fw], "original_b", first)
        out[f"resume-maxdiff-baseline-{fw}"] = (largest, fmt_sci(largest))
        restored = runs[fw]["jabara"]["restored_state"]
        out[f"resume-restored-identical-{fw}"] = (None, "yes" if restored["identical"] else "no")
        out[f"resume-restored-tensors-{fw}"] = (restored["tensors"], f"{restored['tensors']:,}")
    for i, key in enumerate(("resume-maxdiff-baseline", "resume-finaldiff-baseline")):
        value = max(_loss_diff(runs[fw], "original_b", first)[i] for fw in ("hf", "lightning"))
        out[key] = (value, fmt_sci(value))
    for codec, slug in (("quant8-linear/1", "linear"), ("quant8-log/1", "log")):
        for value, kind in zip(_loss_diff(runs["hf"], codec, first), ("maxdiff", "finaldiff"), strict=True):
            out[f"quant-resume-{kind}-{slug}"] = (value, fmt_loss(value))
        if codec == quant_codec:
            out["quant-resume-loss-diff"] = out[f"quant-resume-maxdiff-{slug}"]
            out["quant-resume-loss-finaldiff"] = out[f"quant-resume-finaldiff-{slug}"]
        (ckpt,) = (c for c in resumed["hf"]["checkpoints"] if c["arm"] == codec)
        for archive in ckpt["archives"]:
            if archive["role"] in resumed["config"]["lossy_roles"]:
                role = archive["role"].replace("_", "-")
                out[f"quant-resume-err-{role}-{slug}"] = (archive["max_abs_err"], fmt_sci(archive["max_abs_err"]))
    gb = measured["raw_tensor_bytes"] / 1e9
    out["save-checkpoint-gb"] = (gb, fmt1(gb))
    sizes = {
        arm: {
            sum(s["files"][f"{n}{suffix}"] for n in ("model.safetensors", "optimizer.pt"))
            for s in measured["saves"]
            if s["arm"] == arm
        }
        for arm, suffix in (("plain", ""), ("jabara", ".jbr"))
    }
    ((plain,), (archives,)) = sizes["plain"], sizes["jabara"]
    out["save-stored-percent"] = (100 * archives / plain, fmt1(100 * archives / plain))
    for arm in ("plain", "jabara"):
        for field, suffix in (("blocking_seconds", ""), ("durable_seconds", "-durable")):
            mean = statistics.fmean(s[field] for s in measured["saves"] if s["arm"] == arm)
            out[f"save-seconds-{arm}{suffix}"] = (mean, fmt1(mean))
        for state, suffix in (("warm", ""), ("cold", "-cold")):
            samples = [s["seconds"] for s in measured["loads"] if s["arm"] == arm and s["page_cache"] == state]
            if samples:
                mean = statistics.fmean(samples)
                out[f"load-seconds-{arm}{suffix}"] = (mean, fmt1(mean))
    return out


def expected_vision_keys(compare: dict[str, Any]) -> dict[str, tuple[Any, str]]:
    """The vision keys: the pooled keys of the same names, recomputed from the vision run's compare.json alone."""
    pooled = expected_pooled([compare])
    checkpoints = len(compare["checkpoints"])
    pooled["setup-num-checkpoints"] = (checkpoints, str(checkpoints))
    return {key: pooled[twin] for key, twin in VISION_TWINS.items()}


def expected_keys(
    smoke: Smoke, dirs: dict[str, dict[str, Path]], vision: Path | None = None
) -> dict[str, tuple[Any, str]]:
    compares = [_json(dirs[v]["compare"] / "compare.json") for v in VARIANTS]
    out: dict[str, tuple[Any, str]] = expected_vision_keys(_json((vision or smoke.vision["compare"]) / "compare.json"))
    for variant, suffix in zip(VARIANTS, ("", "-muon"), strict=True):
        resumed = _json(dirs[variant]["resume"] / "resume.json")
        measured = _json(dirs[variant]["overhead"] / "overhead.json")
        out.update(
            {k + suffix: v for k, v in expected_run_keys(resumed, measured, smoke.config.quant_resume_codec).items()}
        )
    out.update(expected_pooled(compares))
    out.update(expected_setup_keys(compares, dirs, vision or smoke.vision["compare"]))
    return out


def expected_pooled(compares: list[Any]) -> dict[str, tuple[Any, str]]:
    """The keys pooled over every listed run's comparison, from the raw JSON."""
    out: dict[str, tuple[Any, str]] = {}
    zstd = section_rows(compares, "lossless", "zstd/1")
    raw = sum(r["raw_bytes"] for r in zstd)
    out["setup-raw-gb"] = (raw / 1e9, fmt1(raw / 1e9))
    size = 100 * sum(r["stored_bytes"] for r in zstd) / raw
    out["ratio-whole-zstd"] = (size, fmt1(size))
    checks = [a for c in compares for ckpt in c["checkpoints"] for a in ckpt["archive_checks"]]
    for key, field in (("exact-tensors", "identical"), ("total-tensors", "tensors")):
        total = sum(a[field] for a in checks)
        out[key] = (total, f"{total:,}")
    sizes = {c: lossless_size(compares, c) for c in ("zstd/1", "bytegroup-zstd/1", "zipnn/1")}
    best = min(sizes, key=lambda c: sizes[c])
    out["ratio-whole-best-codec"] = (None, best)
    out["ratio-whole-best"] = (sizes[best], fmt1(sizes[best]))
    delta = section_rows(compares, "delta_prev", "xor-delta/1", "weight")
    size = 100 * sum(r["stored_bytes"] for r in delta) / sum(r["raw_bytes"] for r in delta)
    out["ratio-weight-delta"] = (size, fmt1(size))
    tar = [t for c in compares for ckpt in c["checkpoints"] for t in ckpt["tar_zstd"] if t["level"] == 3]
    size = 100 * sum(t["stored_bytes"] for t in tar) / sum(t["files_bytes"] for t in tar)
    out["ratio-whole-tarzstd"] = (size, fmt1(size))
    return out


def lossless_size(compares: list[Any], candidate: str) -> float:
    rows = section_rows(compares, "lossless", candidate)
    size: float = 100 * sum(r["stored_bytes"] for r in rows) / sum(r["raw_bytes"] for r in rows)
    return size


# How the paper names the tensors of each role and their dtypes.
ROLE_WORDS = {
    "weight": "weights",
    "adam_m": "Adam moments",
    "adam_v": "Adam moments",
    "adam_vmax": "AMSGrad maxima",
    "momentum": "momentum buffers",
    "muon_momentum": "Muon momentum buffers",
    "step": "step counters",
    "other": "other optimizer state",
}
DTYPE_WORDS = {"float32": "FP32", "float16": "FP16", "bfloat16": "BF16", "float64": "FP64"}


def english_list(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def allocator_text(isolation: dict[str, Any]) -> str:
    """setup-allocator in English, recomputed from CompareResult.isolation."""
    allocator, removed = isolation["allocator"], isolation["removed_variables"]
    text = {
        "glibc": f"glibc {allocator['version']} malloc, default settings",
        "macOS": f"macOS {allocator['version']} system allocator, default settings",
        "unknown": "the allocator of an unknown C library",
    }[allocator["libc"]]
    return report_format.latex_text(
        text + (f" ({english_list(removed)} removed from the environment)" if removed else "")
    )


def os_name(platform: str, machine: str) -> str:
    system, release = platform.split("-")[:2]
    libc = re.search(r"-with-([a-z]+)([\d.]+)$", platform)
    return report_format.latex_text(
        f"{system} {release} ({machine}" + (f", {libc[1]} {libc[2]}" if libc else "") + ")"
    )


def expected_machine_keys(
    compares: list[Any], dirs: dict[str, dict[str, Path]], vision: Path
) -> dict[str, tuple[Any, str]]:
    """The keys of the machines and the software every result shares, from the raw JSON, the vision run's included."""
    vision_compare = _json(vision / "compare.json")
    vision_train = _json(Path(vision_compare["config"]["train_result"]))
    results = [*(_json(dirs[v][s] / f"{s}.json") for v in VARIANTS for s in STAGES), vision_train, vision_compare]
    envs = [r["environment"] for r in results]
    benches = [
        s["report"]["environment"]
        for c in [*compares, vision_compare]
        for ckpt in c["checkpoints"]
        for s in ckpt["sections"]
    ]
    out: dict[str, tuple[Any, str]] = {}
    (python,) = {e["python"] for e in [*envs, *benches]}
    (system,) = {os_name(e["platform"], e["machine"]) for e in [*envs, *benches]}
    (torch,) = {e["packages"]["torch"].split("+")[0] for e in envs} | {
        b["optional_packages"]["torch"].split("+")[0] for b in benches if "torch" in b["optional_packages"]
    }
    out["setup-python"], out["setup-os"], out["setup-torch"] = (None, python), (None, system), (None, torch)
    training = [_json(dirs[v][s] / f"{s}.json")["environment"] for v in VARIANTS for s in ("train", "resume")]
    training.append(vision_train["environment"])
    measured = [_json(dirs[v]["overhead"] / "overhead.json")["environment"] for v in VARIANTS]
    for prefix, machine in (("train", training), ("overhead", measured)):
        (cpu,) = {(e["cpu_model"], e["cpu_count"]) for e in machine}
        (gpu,) = {e["device_name"] or "none" for e in machine}
        out[f"{prefix}-cpu"], out[f"{prefix}-gpu"] = (None, f"{cpu[0]} ({cpu[1]} logical CPUs)"), (None, gpu)
    return out


def expected_setup_keys(
    compares: list[Any], dirs: dict[str, dict[str, Path]], vision: Path
) -> dict[str, tuple[Any, str]]:
    """The text and count keys that describe the runs and the measurement, from the raw JSON."""
    trains = [_json(dirs[v]["train"] / "train.json") for v in VARIANTS]
    measured = [_json(dirs[v]["overhead"] / "overhead.json") for v in VARIANTS]
    sections = [s for c in compares for ckpt in c["checkpoints"] for s in ckpt["sections"]]
    out: dict[str, tuple[Any, str]] = {}
    name = Path(trains[0]["config"]["model"]).name
    out["setup-models"] = (None, f"{name} ({fmt1(trains[0]['parameters'] / 1e6)}M parameters, random init)")
    out["setup-optimizers"] = (None, "AdamW and Muon")
    out["setup-num-runs"] = (len(VARIANTS), str(len(VARIANTS)))
    checkpoints = sum(len(c["checkpoints"]) for c in compares)
    out["setup-num-checkpoints"] = (checkpoints, str(checkpoints))
    dtypes: dict[str, set[str]] = {}
    for c in compares:
        for ckpt in c["checkpoints"]:
            for role, names in ckpt["dtypes"].items():
                dtypes.setdefault(ROLE_WORDS[role], set()).update(DTYPE_WORDS[n] for n in names)
    words = [w for w in dict.fromkeys(ROLE_WORDS.values()) if w in dtypes]
    out["setup-dtypes"] = (None, english_list([f"{'/'.join(sorted(dtypes[w]))} {w}" for w in words]))
    (threads,) = {s["report"]["environment"]["threads"] for s in sections}
    (repeats,) = {s["report"]["environment"]["repeats"] for s in sections}
    out["setup-threads"], out["setup-repeats"] = (threads, str(threads)), (repeats, str(repeats))
    (spin,) = {s["report"]["environment"]["spin_seconds"] for s in sections}
    out["setup-spin-ms"] = (round(spin * 1000), str(round(spin * 1000)))
    (per_process,) = {c["isolation"]["candidates_per_process"] for c in compares}
    out["setup-candidates-per-process"] = (per_process, str(per_process))
    (isolation,) = {json.dumps(c["isolation"]) for c in compares}
    out["setup-allocator"] = (None, allocator_text(json.loads(isolation)))
    (cpu,) = {(c["environment"]["cpu_model"], c["environment"]["cpu_count"]) for c in compares}
    out["setup-cpu"] = (None, f"{cpu[0]} ({cpu[1]} logical CPUs)")
    out.update(expected_machine_keys(compares, dirs, vision))
    (steps,) = {t["config"]["steps"] for t in trains}
    out["setup-train-steps"] = (steps, f"{steps:,}")
    (dataset,) = {Path(t["config"]["dataset_path"]).parent.name for t in trains}
    out["setup-dataset"] = (None, dataset)
    (device,) = {m["environment"]["device"] for m in measured}
    (filesystem,) = {m["storage"]["filesystem"] for m in measured}
    out["overhead-device"], out["overhead-filesystem"] = (None, device), (None, filesystem)
    (interval,) = {
        ckpt["step"] - s["base_step"]
        for c in compares
        for ckpt in c["checkpoints"]
        for s in ckpt["sections"]
        if s["name"] == "delta_prev"
    }
    out["delta-interval"] = (interval, str(interval))
    results = [_json(dirs[v][s] / f"{s}.json") for v in VARIANTS for s in STAGES]
    (commit,) = {r["environment"]["git_commit"] for r in results}
    out["setup-commit"] = (None, commit)
    return out


def parse_numbers(text: str) -> dict[str, str]:
    keys = re.findall(r"^\\jbrset\{([^}]+)\}\{(.*)\}$", text, re.MULTILINE)
    assert len(keys) == len({k for k, _ in keys}), "a key is set twice"
    # A diverged cited key is wrapped in red; the recomputation compares the text inside.
    return {k: re.sub(r"^\\textcolor\{red\}\{\\textbf\{(.*)\}\}$", r"\1", v) for k, v in keys}


def parse_table(text: str) -> list[list[str]]:
    return [[c.strip() for c in line.removesuffix("\\\\").split("&")] for line in text.splitlines() if line.strip()]


def vision_provenance_problems(data: dict[str, Any]) -> list[str]:
    """A vision key must name the vision compare.json and no other result, and the pooled key it mirrors must not name
    a vision file: where a value cannot tell a vision run from a language-model run (both pick the same codec), the
    provenance can."""
    vision = data["config"]["vision"]
    if vision is None:
        return []
    own = f"{vision['compare']}/compare.json"
    vision_files = {f"{vision[s]}/{s}.json" for s in ("train", "compare")}
    keys = {k["key"]: {f.split(": ")[0] for f in k["fields"]} for k in data["keys"]}
    bad = [f"{k}: names {sorted(keys[k])}, not {own}" for k in VISION_TWINS if keys[k] != {own}]
    bad += [f"{t}: names the vision file {own}" for t in VISION_TWINS.values() if keys[t] & vision_files]
    return bad


def mismatches(
    files: dict[str, str],
    smoke: Smoke,
    dirs: dict[str, dict[str, Path]] | None = None,
    vision: Path | None = None,
) -> list[str]:
    """Where the report's files differ from the recomputation: the formatted text in the .tex files and the unrounded
    number in numbers.json, for every table cell and every key `expected_keys` recomputes."""
    bad = []
    numbers = parse_numbers(files["generated/numbers.tex"]) | parse_numbers(files["generated/numbers-extra.tex"])
    unrounded = {k["key"]: k["number"] for k in json.loads(files["numbers.json"])["keys"]}
    dirs = dirs or smoke.dirs
    for key, (value, text) in expected_keys(smoke, dirs, vision).items():
        if numbers.get(key) != text:
            bad.append(f"{key}: {numbers.get(key)!r}, recomputed {text!r}")
        if isinstance(value, float) and not math.isclose(unrounded[key], value, rel_tol=1e-9, abs_tol=1e-300):
            bad.append(f"{key}: numbers.json {unrounded[key]!r}, recomputed {value!r}")
    bad += vision_provenance_problems(json.loads(files["numbers.json"]))
    cells = expected_cells([_json(dirs[v]["compare"] / "compare.json") for v in VARIANTS])
    tables = {t["name"]: t for t in json.loads(files["numbers.json"])["tables"]}
    for name, rows in cells.items():
        printed = parse_table(files[f"generated/table-{name}.tex"])
        for i, row in enumerate(rows):
            for j, (value, text) in enumerate(row):
                if printed[i][j + 1] != text:
                    bad.append(f"table-{name} row {i + 1} column {j + 2}: {printed[i][j + 1]!r}, recomputed {text!r}")
                number = tables[name]["rows"][i][j]["number"]
                if not math.isclose(number, value, rel_tol=1e-9, abs_tol=1e-300):
                    bad.append(
                        f"table-{name} row {i + 1} column {j + 2}: numbers.json {number!r}, recomputed {value!r}"
                    )
    return bad


def written(out_dir: Path) -> dict[str, str]:
    return {
        str(p.relative_to(out_dir)): p.read_text(encoding="utf-8") for p in sorted(out_dir.rglob("*")) if p.is_file()
    }


def produced(cfg: ReportConfig, spec: ReportSpec | None = None) -> dict[str, str]:
    """The report's files, built in this process without writing them."""
    return outputs(*build(cfg, spec=spec))


# --- the report from the smoke runs -------------------------------------------------------------------------------


def test_the_report_of_the_smoke_runs_matches_a_recomputation_from_the_result_files(smoke: Smoke) -> None:
    files = written(smoke.config.out_dir)
    assert mismatches(files, smoke) == []
    numbers = parse_numbers(files["generated/numbers.tex"])
    # The smoke runs on the CPU resume bit for bit, and every tensor reads back from its archive.
    for key in ("resume-maxdiff-hf", "resume-maxdiff-lightning", "resume-maxdiff-baseline"):
        assert numbers[key] == "0"
    assert numbers["exact-tensors"] == numbers["total-tensors"]
    assert numbers["setup-num-runs"] == "2"
    assert numbers["setup-optimizers"] == "AdamW and Muon"
    assert numbers["delta-interval"] == "2"
    assert parse_numbers(files["generated/numbers-extra.tex"])["quant-resume-codec"] == "quant8-log/1"
    assert numbers["setup-threads"] == "2"
    assert numbers["setup-repeats"] == "2"
    params = _json(smoke.dirs["smoke_cpu"]["train"] / "train.json")["parameters"]
    assert re.fullmatch(rf"tiny-llama\d* \({fmt1(params / 1e6)}M parameters, random init\)", numbers["setup-models"])
    assert numbers["loc-codec"] == "11"
    assert numbers["loc-schema"] == "4"
    assert numbers["loc-assigner"] == "5"


def test_the_japanese_fragment_puts_the_text_keys_into_japanese(smoke: Smoke) -> None:
    """main_ja.tex reads numbers-ja.tex after numbers.tex: the keys whose value is an English phrase, in Japanese,
    with model, optimizer, dtype, and CPU names as they are."""
    files = written(smoke.config.out_dir)
    ja = parse_numbers(files["generated/numbers-ja.tex"])
    train = _json(smoke.dirs["smoke_cpu"]["train"] / "train.json")
    compared = _json(smoke.dirs["smoke_cpu"]["compare"] / "compare.json")
    cpu, allocator = compared["environment"], compared["isolation"]["allocator"]
    trained = train["environment"]
    measured = _json(smoke.dirs["smoke_cpu"]["overhead"] / "overhead.json")["environment"]
    name = Path(train["config"]["model"]).name
    assert ja == {
        "setup-models": f"{name}（パラメータ数 {fmt1(train['parameters'] / 1e6)}M、ランダム初期化）",
        "setup-optimizers": "AdamW と Muon",
        "setup-dtypes": "FP32 の重み、FP32 の Adam モーメント、FP32 の Muon のモーメンタムバッファと FP32 のステップカウンタ",
        "setup-cpu": f"{cpu['cpu_model']}（論理 CPU {cpu['cpu_count']} 個）",
        "train-cpu": f"{trained['cpu_model']}（論理 CPU {trained['cpu_count']} 個）",
        "overhead-cpu": f"{measured['cpu_model']}（論理 CPU {measured['cpu_count']} 個）",
        "setup-allocator": {
            "glibc": f"glibc {allocator['version']} の malloc、既定の設定",
            "macOS": f"macOS {allocator['version']} のシステムアロケータ、既定の設定",
        }[allocator["libc"]],
    }
    keys = {k["key"]: k for k in json.loads(files["numbers.json"])["keys"]}
    assert {k: v["value_ja"] for k, v in keys.items() if v["value_ja"] is not None} == ja


def test_a_value_that_would_print_as_zero_is_printed_with_two_significant_digits(smoke: Smoke) -> None:
    """The smoke runs are small: their checkpoint is 0.0x GB and its saves take hundredths of a second."""
    data = json.loads(written(smoke.config.out_dir)["numbers.json"])
    entries = [*data["keys"], *(c for t in data["tables"] for row in t["rows"] for c in row)]
    rounded: dict[str, Callable[[float], float]] = {"decimal1": lambda x: float(f"{x:.1f}"), "integer": round}
    fallbacks = []
    for e in entries:
        would_be_zero = e["format"] in rounded and e["number"] != 0 and rounded[e["format"]](e["number"]) == 0
        assert e["two_significant_digits"] is would_be_zero, e
        if would_be_zero:
            fallbacks.append(e.get("key"))
            assert float(e["value"]) != 0, e
            assert len(e["value"].lstrip("0.")) == 2, e
    assert "save-checkpoint-gb" in fallbacks


def test_the_files_follow_the_paper_checker(smoke: Smoke) -> None:
    """What the paper's scripts/check_numbers.py checks: numbers.tex sets exactly the paper's keys, and every row of a
    table file ends in \\\\, has the table's column count, and holds no rule; here also the row order."""
    files = written(smoke.config.out_dir)
    assert set(parse_numbers(files["generated/numbers.tex"])) == PAPER_KEYS
    assert not set(parse_numbers(files["generated/numbers-extra.tex"])) & PAPER_KEYS
    for name, rows in TABLE_ROWS.items():
        lines = [line for line in files[f"generated/table-{name}.tex"].splitlines() if line.strip()]
        assert len(lines) == len(rows)
        for line, (candidate, _) in zip(lines, rows, strict=True):
            assert line.rstrip().endswith("\\\\")
            assert line.count("&") == TABLE_COLUMNS[name]
            assert not re.search(r"\\(top|mid|bottom)rule", line)
            assert line.startswith(f"\\texttt{{{candidate}}} &")


def test_every_key_has_a_definition_unit_and_provenance(smoke: Smoke) -> None:
    data = json.loads((smoke.config.out_dir / "numbers.json").read_text(encoding="utf-8"))
    sources = {s["path"] for s in data["sources"]}
    for entry in [*data["keys"], *(c for t in data["tables"] for row in t["rows"] for c in row)]:
        assert entry["unit"]
        assert entry["formula"]
        assert entry["fields"]
        for field in entry["fields"]:
            path = field.split(": ", 1)[0]
            assert path in sources or path.startswith("report config"), field
    keys = {k["key"]: k for k in data["keys"]}
    assert all(keys[k]["definition"] for k in keys)
    # Single-valued keys are the AdamW run's, with the Muon run's beside them; the cold page cache is not measured.
    assert "resume-maxdiff-hf-muon" in keys
    assert "quant-resume-err-momentum-log-muon" in keys
    assert "quant-resume-err-momentum-log" not in keys
    assert "load-seconds-plain-cold" not in keys
    assert {s["sha256"] for s in data["sources"] if s["stage"] == "compare"} == {
        sha256_file(d / "compare.json")
        for d in [*(smoke.dirs[v]["compare"] for v in VARIANTS), smoke.vision["compare"]]
    }


def test_the_site_data_are_the_measured_bench_reports(smoke: Smoke) -> None:
    from jabara.bench import BenchReport

    data = smoke.config.out_dir / "site" / "data"
    manifest = _json(data / "manifest.json")
    sections = [
        s
        for v in VARIANTS
        for ckpt in _json(smoke.dirs[v]["compare"] / "compare.json")["checkpoints"]
        for s in ckpt["sections"]
    ]
    assert len(manifest["reports"]) == len(sections)
    for entry, section in zip(manifest["reports"], sections, strict=True):
        # What web/src/bench.ts parseManifest requires, and the label that turns the synthetic banner off.
        assert {k: type(v) for k, v in entry.items()} == {"file": str, "title": str, "synthetic": bool, "note": str}
        assert entry["synthetic"] is False
        assert entry["note"].startswith("Measured, not synthetic")
        # Product and acronym names are written as such: AdamW, not adamw; CUDA, not cuda.
        assert re.search(r", (AdamW|Muon), \d+ steps, seed \d+, trained on (CPU|CUDA|MPS)\)", entry["note"])
        text = (data / entry["file"]).read_text(encoding="utf-8")
        assert BenchReport.model_validate_json(text).model_dump(mode="json") == section["report"]


def test_no_file_names_the_user_the_home_directory_or_the_host(smoke: Smoke) -> None:
    """The site data are published, and the rest is copied into the paper's repository: no file holds an absolute
    path, and paths are written relative to the output directory."""
    private = {getpass.getuser(), str(Path.home()), socket.gethostname()}
    files = written(smoke.config.out_dir)
    assert len(files) > 20
    for name, text in files.items():
        assert not [p for p in private if p in text], name
        assert not re.search(r"(?<![\w.])/[A-Za-z]", text), name


def test_results_whose_path_names_the_user_are_refused(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path
) -> None:
    """Relative to the output directory, a result directory elsewhere can read ../../<user>/...; numbers.json would
    print it."""
    for variant in VARIANTS:
        target = tmp_path / getpass.getuser() / "compare" / variant
        shutil.move(copied[variant]["compare"], target)
        copied[variant]["compare"] = target
    refused(
        config_for(smoke, copied, tmp_path),
        rf"{re.escape(str(copied['smoke_cpu']['compare']))}: relative to out_dir .* names your user or home directory",
    )


def test_the_report_is_the_same_when_run_again(smoke: Smoke, tmp_path: Path) -> None:
    cfg = smoke.config.model_copy(update={"out_dir": tmp_path / "out"})
    runs = []
    for _ in range(2):
        report.run_report(cfg)
        runs.append(written(cfg.out_dir))
    assert runs[0] == runs[1]


def provenance(numbers: dict[str, Any]) -> dict[str, Any]:
    """What numbers.json says each value comes from, in the order it lists them, with the commit left out."""
    commit = numbers["sources"][0]["git_commit"]

    def of(x: dict[str, Any]) -> list[Any]:
        return [x["formula"], [f.replace(commit, "<commit>") for f in x["fields"]]]

    return {
        "keys": {k["key"]: of(k) for k in numbers["keys"]},
        "cells": {
            f"{t['name']} / {c['row']} / {c['column']}": of(c)
            for t in numbers["tables"]
            for row in t["rows"]
            for c in row
        },
        "sources": {s["path"]: [s["stage"], s["run"], s["config_file"]] for s in numbers["sources"]},
    }


def test_the_provenance_of_the_smoke_report_is_the_recorded_one(smoke: Smoke) -> None:
    """`report_provenance.json` is `provenance` of the smoke report as recorded once: the formula and the fields of
    every key and cell and the files read, in order. The recomputation above checks the values, not these strings.
    After a change that means to alter them, rewrite the file from the new report and review its diff:

        JABARA_RECORD_PROVENANCE=1 uv run pytest tests/jabara_experiments/test_report.py -k recorded_one
    """
    path = Path(__file__).parent / "report_provenance.json"
    found = provenance(json.loads(written(smoke.config.out_dir)["numbers.json"]))
    if os.environ.get("JABARA_RECORD_PROVENANCE") == "1":
        path.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    recorded = json.loads(path.read_text(encoding="utf-8"))
    assert [(name, list(part.items())) for name, part in found.items()] == [
        (name, list(part.items())) for name, part in recorded.items()
    ]


def test_each_result_names_the_committed_config_it_matched(smoke: Smoke) -> None:
    sources = json.loads(written(smoke.config.out_dir)["numbers.json"])["sources"]
    matched = {(s["run"], s["stage"]): s["config_file"] for s in sources if s["stage"] != "examples"}
    assert matched == {
        **{(v, s): f"tests: configs/{s}/{v}.json" for v in VARIANTS for s in STAGES},
        **{(VISION, s): f"tests: configs/vision/{s}/smoke_cpu.json" for s in ("train", "compare")},
    }


def test_the_committed_configs_are_read_at_the_commit(smoke_runs: Smoke, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JABARA_LOCAL_SCRATCH", "/local/scratch")  # the paper's overhead configs read it
    commit = smoke_commit(smoke_runs)
    for stage in STAGES:
        configs = report_runs.committed_configs(stage, commit)
        listed = subprocess.run(
            ["git", "ls-tree", "--name-only", commit, f"config/llm/{stage}/run_{stage}/"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        assert sorted(configs) == sorted(listed)
        assert all(isinstance(c, BaseModel) for c in configs.values())


def test_the_committed_vision_configs_are_read_at_the_commit(smoke_runs: Smoke) -> None:
    commit = smoke_commit(smoke_runs)
    stages: tuple[tuple[report_runs.Stage, str], ...] = (("train", "run_vision_train"), ("compare", "run_compare"))
    for stage, script in stages:
        configs = report_runs.committed_configs(stage, commit, "vision")
        listed = subprocess.run(
            ["git", "ls-tree", "--name-only", commit, f"config/vision/{stage}/{script}/"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        assert listed
        assert sorted(configs) == sorted(listed)
        assert all(isinstance(c, BaseModel) for c in configs.values())


def test_a_committed_config_that_is_not_json_is_named_not_raised(
    smoke_runs: Smoke, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = report_runs.committed_file
    broken = "config/llm/compare/run_compare/smoke_cpu.json"
    monkeypatch.setattr(report_runs, "committed_file", lambda c, p: b"{not json" if p == broken else real(c, p))
    configs = report_runs.committed_configs("compare", smoke_commit(smoke_runs))
    assert isinstance(configs[broken], str)
    assert "Expecting property name" in configs[broken]


def test_the_script_refuses_runs_no_committed_config_describes(smoke: Smoke, tmp_path: Path) -> None:
    """Without the test's configs: the smoke runs replaced the committed configs' model, text, and directories."""
    config_file = tmp_path / "report.json"
    config_file.write_text(smoke.config.model_copy(update={"out_dir": tmp_path / "out"}).model_dump_json())
    done = subprocess.run(
        [sys.executable, "-I", "scripts/llm/report/run_report.py", str(config_file)],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode != 0
    train = smoke.dirs["smoke_cpu"]["train"] / "train.json"
    pattern = (
        rf"{re.escape(str(train))}: run smoke_cpu: its train config matches no config committed at "
        rf"{smoke_commit(smoke)} in config/llm/train/run_train/; the closest, "
        r"config/llm/train/run_train/smoke_cpu\.json, differs in model \(recorded .*, committed "
        r'"HuggingFaceTB/SmolLM2-135M"\), revision'
    )
    assert re.search(pattern, done.stderr), done.stderr
    assert not (tmp_path / "out").exists()


# --- refusals ----------------------------------------------------------------------------------------------------


@pytest.fixture
def copied(smoke: Smoke, tmp_path: Path) -> dict[str, dict[str, Path]]:
    """The result files of compare, resume, and overhead copied to `tmp_path`, so a test can break them; train.json
    and the checkpoints stay where the copies' covered files name them."""
    dirs = {}
    for variant in VARIANTS:
        dirs[variant] = {"train": smoke.dirs[variant]["train"]}
        for stage in STAGES[1:]:
            target = tmp_path / stage / variant
            target.mkdir(parents=True)
            shutil.copy(smoke.dirs[variant][stage] / f"{stage}.json", target)
            dirs[variant][stage] = target
    return dirs


def config_for(smoke: Smoke, dirs: dict[str, dict[str, Path]], tmp_path: Path, **fields: object) -> ReportConfig:
    raw = smoke.config.model_dump(mode="json")
    raw.update(runs=[{s: str(p) for s, p in dirs[v].items()} for v in VARIANTS], out_dir=str(tmp_path / "out"))
    return ReportConfig.model_validate({**raw, **fields})


def edit(path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    data = _json(path)
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def copy_train(copied: dict[str, dict[str, Path]], variant: str, tmp_path: Path) -> Path:
    """The run's train directory, checkpoints included, copied to `tmp_path`, with its train.json and the copied
    results of the later stages pointing at the copy. Returns the copy."""
    target = tmp_path / "train" / variant
    shutil.copytree(copied[variant]["train"], target)
    edit(target / "train.json", lambda d: d["config"].update(out_dir=str(target)))
    copied[variant]["train"] = target
    repoint(copied, variant)
    return target


def repoint(copied: dict[str, dict[str, Path]], variant: str) -> None:
    """After a test changed the run's copied train.json: the later stages read it as it is now."""
    train = copied[variant]["train"] / "train.json"
    data, sha = _json(train), sha256_file(train)

    def change(result: dict[str, Any]) -> None:
        result.update(train=data, train_sha256=sha)
        result["config"].update(train_result=str(train))

    for stage in STAGES[1:]:
        edit(copied[variant][stage] / f"{stage}.json", change)


def refused(cfg: ReportConfig, *patterns: str) -> None:
    """The report refuses with a message that matches each pattern, and writes nothing."""
    with pytest.raises(ReportRefused) as e:
        report.run_report(cfg)
    for pattern in patterns:
        assert re.search(pattern, str(e.value)), str(e.value)
    assert not cfg.out_dir.exists()


def test_the_copies_report_like_the_originals(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path
) -> None:
    files = produced(config_for(smoke, copied, tmp_path))
    assert mismatches(files, smoke) == []


def test_a_refusal_removes_the_output_of_an_earlier_report(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path
) -> None:
    """Otherwise the copy step would copy the earlier report's numbers as if they were this one's."""
    cfg = config_for(smoke, copied, tmp_path)
    report.run_report(cfg)
    assert (cfg.out_dir / "generated" / "numbers.tex").is_file()
    path = copied["smoke_cpu"]["resume"] / "resume.json"
    path.unlink()
    refused(cfg, rf"{re.escape(str(path))}: missing")


def test_a_report_leaves_no_file_of_an_earlier_report(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path
) -> None:
    """Such as the site files of a run the report config no longer lists."""
    cfg = config_for(smoke, copied, tmp_path)
    report.run_report(cfg)
    (cfg.out_dir / "site" / "data" / "gone-step-000002-lossless.json").write_text("{}", encoding="utf-8")
    report.run_report(cfg)
    assert written(cfg.out_dir) == produced(cfg)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(["compare", "out", "overhead", "resume"])


@pytest.mark.parametrize("with_report", [False, True], ids=["other-files", "a-report-and-other-files"])
def test_an_output_directory_the_report_did_not_write_is_left_alone(
    smoke: Smoke, tmp_path: Path, with_report: bool
) -> None:
    """Such as a paper checkout an earlier version of the report wrote its numbers.json into."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "notes.txt").write_text("mine", encoding="utf-8")
    if with_report:
        shutil.copy(smoke.config.out_dir / "numbers.json", out)
    before = sorted(p.name for p in out.iterdir())
    with pytest.raises(ReportRefused, match=r"exists and is not the output of a report"):
        report.run_report(smoke.config.model_copy(update={"out_dir": out}))
    assert sorted(p.name for p in out.iterdir()) == before


def test_an_output_directory_that_is_a_link_is_left_alone(smoke: Smoke, tmp_path: Path) -> None:
    target = tmp_path / "target"
    report.run_report(smoke.config.model_copy(update={"out_dir": target}))
    link = tmp_path / "out"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ReportRefused, match=r"or is a symbolic link"):
        report.run_report(smoke.config.model_copy(update={"out_dir": link}))
    assert link.is_symlink()
    assert (target / "numbers.json").is_file()


def test_a_missing_result_is_refused(smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path) -> None:
    path = copied["smoke_cpu_muon"]["compare"] / "compare.json"
    path.unlink()
    refused(config_for(smoke, copied, tmp_path), rf"{re.escape(str(path))}: missing")


def test_a_comparison_without_isolated_candidates_is_refused(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path
) -> None:
    """A compare.json from before every timed pass had a process of its own cannot join a report."""
    path = copied["smoke_cpu"]["compare"] / "compare.json"
    edit(path, lambda d: d.pop("isolation"))
    refused(config_for(smoke, copied, tmp_path), rf"{re.escape(str(path))}: does not validate as CompareResult")


def test_comparisons_with_different_allocators_are_refused(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path
) -> None:
    path = copied["smoke_cpu"]["compare"] / "compare.json"
    edit(path, lambda d: d["isolation"]["allocator"].update(libc="glibc", version="1.0"))
    refused(config_for(smoke, copied, tmp_path), r"allocators differ", re.escape(str(path)))


@pytest.mark.parametrize(
    ("allocator", "removed", "english", "japanese"),
    [
        (
            {"libc": "glibc", "version": "2.39"},
            ["GLIBC_TUNABLES", "MALLOC_ARENA_MAX"],
            r"glibc 2.39 malloc, default settings (GLIBC\_TUNABLES and MALLOC\_ARENA\_MAX removed from the environment)",
            r"glibc 2.39 の malloc、既定の設定（環境変数 GLIBC\_TUNABLES と MALLOC\_ARENA\_MAX を除去）",
        ),
        (
            {"libc": "macOS", "version": "15.1"},
            [],
            "macOS 15.1 system allocator, default settings",
            "macOS 15.1 のシステムアロケータ、既定の設定",
        ),
        (
            {"libc": "unknown", "version": ""},
            [],
            "the allocator of an unknown C library",
            "不明な C ライブラリのアロケータ",
        ),
    ],
)
def test_the_allocator_key_says_what_each_comparison_recorded(
    smoke: Smoke,
    copied: dict[str, dict[str, Path]],
    vision_copied: dict[str, Path],
    tmp_path: Path,
    allocator: dict[str, Any],
    removed: list[str],
    english: str,
    japanese: str,
) -> None:
    """Only glibc and the macOS system allocator, whose tunables the stage removes, are said to run with their
    defaults; a removed variable is named."""
    # The vision run's comparison is one of the comparisons: the report refuses one that ran under another allocator.
    for path in (*(copied[v]["compare"] for v in VARIANTS), vision_copied["compare"]):
        edit(
            path / "compare.json",
            lambda d: d.update(isolation={**d["isolation"], "allocator": allocator, "removed_variables": removed}),
        )
    files = produced(config_for(smoke, copied, tmp_path, vision={s: str(p) for s, p in vision_copied.items()}))
    assert parse_numbers(files["generated/numbers-extra.tex"])["setup-allocator"] == english
    assert parse_numbers(files["generated/numbers-ja.tex"])["setup-allocator"] == japanese


def test_a_failed_stage_is_refused(smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path) -> None:
    path = copied["smoke_cpu"]["resume"] / "resume.json"
    failed = path.rename(path.with_name("resume.failed.json"))
    refused(config_for(smoke, copied, tmp_path), rf"{re.escape(str(failed))}: the resume stage failed")


def test_a_stale_result_is_refused(smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path) -> None:
    """overhead.json records the SHA-256 train.json had when the stage read it; a train.json that changed since is
    another run."""
    path = copied["smoke_cpu"]["overhead"] / "overhead.json"
    edit(path, lambda d: d.update(train_sha256="0" * 64))
    refused(config_for(smoke, copied, tmp_path), rf"{re.escape(str(path))}: stale, .*train\.json: SHA-256 differs")


def test_a_checkpoint_changed_after_the_comparison_is_refused(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path
) -> None:
    checkpoint = copy_train(copied, "smoke_cpu", tmp_path) / "step-000002" / "model.safetensors"
    original = checkpoint.read_bytes()
    checkpoint.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    compare = copied["smoke_cpu"]["compare"] / "compare.json"
    refused(
        config_for(smoke, copied, tmp_path),
        rf"{re.escape(str(compare))}: stale, .*model\.safetensors: SHA-256 differs",
    )


def set_commit(copied: dict[str, dict[str, Path]], variant: str, stage: str, commit: str, tmp_path: Path) -> Path:
    """Record `commit` in the copied result of `stage` (for train.json, in a copy of the train directory) and return
    its path."""
    if stage == "train" and not copied[variant]["train"].is_relative_to(tmp_path):
        copy_train(copied, variant, tmp_path)
    path = copied[variant][stage] / f"{stage}.json"
    edit(path, lambda d: d["environment"].update(git_commit=commit))
    if stage == "train":
        repoint(copied, variant)
    return path


def smoke_commit(smoke: Smoke) -> str:
    commit: str = _json(smoke.dirs["smoke_cpu"]["train"] / "train.json")["environment"]["git_commit"]
    return commit


@pytest.mark.parametrize("stage", STAGES)
def test_a_result_from_another_commit_is_refused(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path, stage: str
) -> None:
    other = "1" * 40
    path = set_commit(copied, "smoke_cpu_muon", stage, other, tmp_path)
    refused(
        config_for(smoke, copied, tmp_path),
        r"the results come from 2 commits",
        rf"{other} in {re.escape(str(path))}[;.]",
        rf"{smoke_commit(smoke)} in {re.escape(str(copied['smoke_cpu']['train'] / 'train.json'))}, ",
        r"run every stage of every run at one commit into empty output directories",
    )


def test_results_from_a_commit_the_repository_lacks_are_refused(
    smoke: Smoke, copied: dict[str, dict[str, Path]], vision_copied: dict[str, Path], tmp_path: Path
) -> None:
    missing = "0" * 40
    for variant in VARIANTS:
        for stage in STAGES:
            set_commit(copied, variant, stage, missing, tmp_path)
    vision = set_vision_commit(smoke, tmp_path, vision_copied, missing)
    refused(config_for(smoke, copied, tmp_path, vision=vision), rf"has no commit {missing}")


def test_a_run_no_committed_config_describes_is_refused(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path
) -> None:
    """As a run with a command-line override records it: its config, which no committed config file holds."""
    path = copied["smoke_cpu_muon"]["compare"] / "compare.json"
    edit(path, lambda d: d["config"].update(repeats=3))
    refused(
        config_for(smoke, copied, tmp_path),
        rf"{re.escape(str(path))}: run smoke_cpu_muon: its compare config matches no config committed at "
        rf"{smoke_commit(smoke)} in config/llm/compare/run_compare/; the closest, "
        r"tests: configs/compare/smoke_cpu_muon\.json, differs in repeats \(recorded 3, committed 2\)\.",
        r"commit the config the run used, or run the stage again with a committed config",
    )


def test_a_result_from_a_dirty_tree_is_refused(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path
) -> None:
    path = copied["smoke_cpu_muon"]["overhead"] / "overhead.json"
    edit(path, lambda d: d["environment"].update(git_dirty=True))
    refused(config_for(smoke, copied, tmp_path), rf"{re.escape(str(path))}: measured on a dirty tree")


def _threads_3(compare: dict[str, Any]) -> None:
    compare["checkpoints"][1]["sections"][0]["report"]["environment"]["threads"] = 3


def test_runs_measured_with_other_thread_counts_are_refused(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path
) -> None:
    path = copied["smoke_cpu_muon"]["compare"] / "compare.json"
    edit(path, _threads_3)
    refused(
        config_for(smoke, copied, tmp_path), r"thread counts differ", rf"3 in {re.escape(str(path))} step 4 lossless"
    )


COLD_KEYS = [
    "load-seconds-plain-cold",
    "load-seconds-jabara-cold",
    "load-seconds-plain-cold-muon",
    "load-seconds-jabara-cold-muon",
]


def with_cold_loads(data: dict[str, Any]) -> None:
    """Give an overhead result one cold load sample per warm one, three times as slow, and the summary they make. The
    smoke runs load from the warm page cache only: dropping a file's pages needs Linux and a local disk."""
    warm = [s for s in data["loads"] if s["page_cache"] == "warm"]
    start = len(data["loads"])
    for i, s in enumerate(warm):
        model, optimizer = 3 * s["model_seconds"], 3 * s["optimizer_seconds"]
        data["loads"].append(
            {
                **s,
                "order": start + i,
                "page_cache": "cold",
                "resident_fraction": 0.0,
                "model_seconds": model,
                "optimizer_seconds": optimizer,
                "seconds": model + optimizer,
            }
        )
    summary = load_summary([LoadSample.model_validate(s) for s in data["loads"]])
    data["load_seconds"] = {
        mode: {arm: s.model_dump(mode="json") for arm, s in arms.items()} for mode, arms in summary.items()
    }


def test_the_cold_page_cache_keys_are_the_means_of_the_cold_samples(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path
) -> None:
    """No smoke run computes the four cold keys, so the overhead results get cold samples here; the report emits the
    keys to numbers-extra.tex, and each is the mean of its run's and arm's cold samples."""
    for variant in VARIANTS:
        edit(copied[variant]["overhead"] / "overhead.json", with_cold_loads)
    files = produced(config_for(smoke, copied, tmp_path, page_cache=["warm", "cold"]))
    extra = parse_numbers(files["generated/numbers-extra.tex"])
    assert sorted(k for k in extra if "-cold" in k) == sorted(COLD_KEYS)
    unrounded = {k["key"]: k["number"] for k in json.loads(files["numbers.json"])["keys"]}
    for variant, suffix in zip(VARIANTS, ("", "-muon"), strict=True):
        loads = _json(copied[variant]["overhead"] / "overhead.json")["loads"]
        for arm in ("plain", "jabara"):
            cold = [s["seconds"] for s in loads if s["arm"] == arm and s["page_cache"] == "cold"]
            assert math.isclose(unrounded[f"load-seconds-{arm}-cold{suffix}"], statistics.fmean(cold), rel_tol=1e-9)
    assert mismatches(files, smoke, copied) == []


def test_other_conditions_and_run_lists_are_refused(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path
) -> None:
    path = copied["smoke_cpu"]["compare"] / "compare.json"
    edit(path, lambda d: d["environment"].update(cpu_model="Another CPU"))
    refused(config_for(smoke, copied, tmp_path), r"CPU models and counts differ", r"Another CPU")
    shutil.copy(smoke.dirs["smoke_cpu"]["compare"] / "compare.json", path)
    overhead = copied["smoke_cpu"]["overhead"] / "overhead.json"
    refused(
        config_for(smoke, copied, tmp_path, page_cache=["warm", "cold"]),
        rf"{re.escape(str(overhead))}: load samples in the page cache states \['warm'\]",
    )
    one_optimizer = smoke.config.model_copy(update={"runs": smoke.config.runs[:1], "out_dir": tmp_path / "out"})
    refused(one_optimizer, r"with optimizers \['adamw'\]; the primary model \(the first run's\) needs one adamw run")


# --- a model whose runs list train and compare only ----------------------------------------------------------------


def with_other(smoke: Smoke, tmp_path: Path, other: dict[str, Path] | None = None, **fields: object) -> ReportConfig:
    """The smoke report config with the second model's run, which lists no resume and no overhead directory, added."""
    raw = smoke.config.model_dump(mode="json")
    dirs = other or _other_dirs(smoke.root)
    raw["runs"].append({s: str(p) for s, p in dirs.items()})
    raw["out_dir"] = str(tmp_path / "out")
    return ReportConfig.model_validate({**raw, **fields})


@pytest.fixture
def other_copied(smoke: Smoke, tmp_path: Path) -> dict[str, Path]:
    """The second model's compare result copied to `tmp_path`, so a test can break it."""
    target = tmp_path / "compare" / OTHER
    target.mkdir(parents=True)
    shutil.copy(_other_dirs(smoke.root)["compare"] / "compare.json", target)
    return {"train": _other_dirs(smoke.root)["train"], "compare": target}


def test_a_run_may_list_train_and_compare_only_when_its_model_is_not_the_primary_one(
    smoke: Smoke, tmp_path: Path
) -> None:
    two = {k.key: k.value for k in build(smoke.config)[0].keys}
    cfg = with_other(smoke, tmp_path)
    report_, loaded = build(cfg)
    runs = loaded.runs
    three = {k.key: k.value for k in report_.keys}
    compares = [_json(smoke.dirs[v]["compare"] / "compare.json") for v in VARIANTS]
    compares.append(_json(_other_dirs(smoke.root)["compare"] / "compare.json"))
    # The totals over all checkpoints cover every listed run, the third one included.
    raw = sum(r["raw_bytes"] for r in section_rows(compares, "lossless", "zstd/1"))
    assert three["setup-raw-gb"] == fmt1(raw / 1e9)
    assert three["ratio-whole-zstd"] == fmt1(lossless_size(compares, "zstd/1"))
    assert three["setup-num-runs"] == "3"
    assert three["setup-num-checkpoints"] == str(sum(len(c["checkpoints"]) for c in compares))
    assert three[f"setup-num-runs-{runs[2].model_slug}"] == "1"
    # The keys that come from resume and overhead are those of the runs that have them: unchanged, and no copy for
    # the model that has none.
    from_stages = ("resume-", "quant-resume-", "save-", "load-", "overhead-")
    first, other = (f"-{slug}" for slug in dict.fromkeys(r.model_slug for r in runs))
    assert {k: v for k, v in three.items() if k.startswith(from_stages) and not k.endswith((first, other))} == {
        k: v for k, v in two.items() if k.startswith(from_stages)
    }
    assert not [k for k in three if k.startswith(from_stages) and k.endswith(other)]
    assert all(three[k + first] == v for k, v in two.items() if k.startswith(from_stages) and k + first in three)
    assert three[f"resume-steps{first}"] == two["resume-steps"]
    assert three["setup-threads"] == two["setup-threads"]
    assert three["setup-optimizers"] == "AdamW and Muon"
    assert [s.stage for s in report_.sources if s.run == OTHER] == ["train", "compare"]
    assert [r.name for r in runs] == [*VARIANTS, OTHER]
    assert set(report_.config.runs[2]) == {"train", "compare"}
    assert report.run_report(cfg).keys == report_.keys


def with_secondary_models(smoke: Smoke, tmp_path: Path) -> tuple[ReportConfig, list[dict[str, Path]]]:
    """The smoke report config with the other model's run (train and compare) and the third model's AdamW and Muon
    runs (all four stages) added; the run directories in the order listed. Their tensor sizes differ from the primary
    model's."""
    other = _other_dirs(smoke.root)
    third = _third_dirs(smoke.root)
    dirs = [*(smoke.dirs[v] for v in VARIANTS), other, *third.values()]
    raw = smoke.config.model_dump(mode="json")
    raw["runs"] = [{s: str(p) for s, p in d.items()} for d in dirs]
    raw["out_dir"] = str(tmp_path / "out")
    return ReportConfig.model_validate(raw), dirs


def test_the_tables_and_pooled_keys_cover_every_listed_run(smoke: Smoke, tmp_path: Path) -> None:
    """Every cell of both tables and every pooled key is recomputed from the raw compare.json of all listed runs. The
    secondary runs have other sizes than the primary model's, so a table or key over the primary model's runs only
    would differ."""
    cfg, dirs = with_secondary_models(smoke, tmp_path)
    report_, _ = build(cfg)
    compares = [_json(d["compare"] / "compare.json") for d in dirs]
    primary = compares[:2]
    cells = expected_cells(compares)
    pooled = expected_pooled(compares)
    assert cells != expected_cells(primary)  # the fixture tells the two apart
    assert [
        k for k, (value, _) in pooled.items() if isinstance(value, float) and value == expected_pooled(primary)[k][0]
    ] == []
    bad = []
    tables = {t.name: t for t in report_.tables}
    for name, rows in cells.items():
        for i, row in enumerate(rows):
            for j, (value, text) in enumerate(row):
                got = tables[name].rows[i][j]
                if got.value != text or not math.isclose(got.number, value, rel_tol=1e-9):
                    bad.append((name, i, j, got.value, text))
    assert bad == []
    keys = {k.key: k for k in report_.keys}
    for key, (value, text) in pooled.items():
        assert keys[key].value == text, key
        number = keys[key].number
        if isinstance(value, float):
            assert number is not None, key
            assert math.isclose(number, value, rel_tol=1e-9), key
    checkpoints = sum(len(c["checkpoints"]) for c in compares)
    assert keys["setup-num-checkpoints"].value == str(checkpoints)
    assert keys["setup-num-runs"].value == str(len(dirs))


def test_each_run_specific_key_comes_from_its_own_run(smoke: Smoke, tmp_path: Path) -> None:
    """The keys without a model suffix come from the primary model's AdamW run, the `-muon` keys from its Muon run, and
    `-<model>` keys from that model's run of the optimizer: the value is the one recomputed from that run's raw
    results, and the provenance record names only that run's result files."""
    cfg, dirs = with_secondary_models(smoke, tmp_path)
    keys = {k.key: k for k in build(cfg)[0].keys}
    quant = smoke.config.quant_resume_codec
    by_name = {d["train"].name: d for d in dirs}
    expected = {}
    for variant, suffix, slug in [
        (VARIANTS[0], "", ""),
        (VARIANTS[1], "-muon", ""),
        (THIRD[0], "", "-third-model"),
        (THIRD[1], "-muon", "-third-model"),
    ]:
        d = by_name[variant]
        run_keys = expected_run_keys(_json(d["resume"] / "resume.json"), _json(d["overhead"] / "overhead.json"), quant)
        expected[variant] = {k + suffix + slug: v for k, v in run_keys.items()}
    # The runs' own values differ where a mix-up would show: tensor counts and checkpoint sizes.
    for key in ("resume-restored-tensors-hf", "save-checkpoint-gb"):
        values = {
            expected[v][key + suffix + slug][1]
            for v, suffix, slug in [
                (VARIANTS[0], "", ""),
                (VARIANTS[1], "-muon", ""),
                (THIRD[0], "", "-third-model"),
                (THIRD[1], "-muon", "-third-model"),
            ]
        }
        assert len(values) > 1, key
    assert (
        expected[VARIANTS[0]]["resume-restored-tensors-hf"]
        != expected[THIRD[0]]["resume-restored-tensors-hf-third-model"]
    )
    assert (
        expected[VARIANTS[1]]["save-checkpoint-gb-muon"][1]
        != expected[THIRD[1]]["save-checkpoint-gb-muon-third-model"][1]
    )
    for variant, per_key in expected.items():
        d = by_name[variant]
        own = {os.path.relpath(d[s] / f"{s}.json", cfg.out_dir) for s in STAGES}
        for name, (value, text) in per_key.items():
            found = keys[name]
            assert found.value == text, name
            if isinstance(value, float):
                assert found.number is not None, name
                assert math.isclose(found.number, value, rel_tol=1e-9, abs_tol=1e-300), name
            sources = {f.split(": ")[0] for f in found.fields}  # the result files the provenance names
            assert sources, (name, sources - own)
            assert sources <= own, (name, sources - own)
    # No key of the primary model's runs names another run's files, and no key has a copy for the model that lists
    # train and compare only.
    other_slug = "-other-model"
    assert not [k for k in keys if k.startswith(("resume-", "save-", "load-", "overhead-")) and k.endswith(other_slug)]


def test_the_definitions_of_run_keys_name_the_model_and_optimizer_they_come_from(smoke: Smoke, tmp_path: Path) -> None:
    """With several models a reader of numbers.json sees from the definition alone that a key without a model suffix
    is the primary model's, and which optimizer's run it is."""
    cfg, _ = with_secondary_models(smoke, tmp_path)
    report_, loaded = build(cfg)
    keys = {k.key: k for k in report_.keys}
    name = loaded.runs[0].model_name
    for suffix, optimizer in (("", "AdamW"), ("-muon", "Muon")):
        for base in ("resume-maxdiff-hf", "save-seconds-plain", "load-seconds-jabara", "save-checkpoint-gb"):
            assert f" From the {optimizer} run of {name}, the primary model." in keys[base + suffix].definition, base
    assert "primary model" not in keys["save-seconds-plain-third-model"].definition
    assert "From the AdamW run of third-model." in keys["save-seconds-plain-third-model"].definition
    assert "primary model" not in {k.key: k for k in build(smoke.config)[0].keys}["save-seconds-plain"].definition


def test_setup_commit_is_defined_as_the_commit_of_every_listed_stage_of_every_listed_run() -> None:
    definition = next(k.definition for k in load_spec().keys if k.key == "setup-commit")
    assert "every stage that every run lists" in definition
    assert "a run that lists train and compare only contributes those two" in definition


def test_the_primary_model_needs_all_four_stages(smoke: Smoke, tmp_path: Path) -> None:
    raw = smoke.config.model_dump(mode="json")
    for stage in ("resume", "overhead"):
        runs = [dict(r) for r in raw["runs"]]
        runs[1][stage] = None
        refused(
            ReportConfig.model_validate({**raw, "runs": runs, "out_dir": str(tmp_path / "out")}),
            rf"the run \S*smoke_cpu_muon\S* of the primary model lists no {stage} directory",
        )


def test_a_listed_stage_without_its_result_is_refused(smoke: Smoke, tmp_path: Path) -> None:
    """An entry that declares a stage but whose directory holds no result is not a run that has no such stage."""
    other = _other_dirs(smoke.root)
    for stage in ("resume", "overhead"):
        cfg = with_other(smoke, tmp_path, {**other, stage: tmp_path / "nowhere" / stage})
        refused(cfg, rf"{stage}\.json: missing")


@pytest.mark.parametrize("fault", ["missing", "failed", "stale", "dirty", "other-commit", "uncommitted-config"])
def test_the_listed_stages_of_a_train_and_compare_run_are_checked_as_strictly_as_any_other(
    smoke: Smoke, tmp_path: Path, other_copied: dict[str, Path], fault: str
) -> None:
    path = other_copied["compare"] / "compare.json"
    patterns: tuple[str, ...]
    if fault == "missing":
        path.unlink()
        patterns = (rf"{re.escape(str(path))}: missing",)
    elif fault == "failed":
        failed = path.rename(path.with_name("compare.failed.json"))
        patterns = (rf"{re.escape(str(failed))}: the compare stage failed",)
    elif fault == "stale":
        edit(path, lambda d: d.update(train_sha256="0" * 64))
        patterns = (rf"{re.escape(str(path))}: stale, .*train\.json: SHA-256 differs",)
    elif fault == "dirty":
        edit(path, lambda d: d["environment"].update(git_dirty=True))
        patterns = (rf"{re.escape(str(path))}: measured on a dirty tree",)
    elif fault == "other-commit":
        edit(path, lambda d: d["environment"].update(git_commit="1" * 40))
        patterns = (r"the results come from 2 commits", rf"{'1' * 40} in {re.escape(str(path))}[;.]")
    else:
        edit(path, lambda d: d["config"].update(repeats=3))
        patterns = (rf"{re.escape(str(path))}: run {OTHER}: its compare config matches no config committed",)
    refused(with_other(smoke, tmp_path, other_copied), *patterns)


def test_a_model_with_two_runs_of_one_optimizer_is_refused(smoke: Smoke, tmp_path: Path) -> None:
    """The other model's keys name its run of each optimizer, so there can be only one."""
    cfg = with_other(smoke, tmp_path)
    runs = report_runs.load_runs(cfg).runs
    twice = [*runs, dataclasses.replace(runs[2], name="again")]
    problems = report_runs._run_list_problems(cfg, twice)
    assert any("a model needs at most one run per optimizer" in p for p in problems), problems


def _overhead_machine(cpu_model: str, cpu_count: int, filesystem: str) -> Callable[[dict[str, Any]], None]:
    def change(d: dict[str, Any]) -> None:
        d["environment"].update(cpu_model=cpu_model, cpu_count=cpu_count)
        d["storage"].update(filesystem=filesystem)

    return change


def test_the_overhead_machine_has_keys_of_its_own(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path
) -> None:
    """The overhead stage may run on another machine than the comparisons (a GPU node); its keys say which."""
    for variant in VARIANTS:
        edit(copied[variant]["overhead"] / "overhead.json", _overhead_machine("Other CPU", 128, "ext4"))
    data = json.loads(produced(config_for(smoke, copied, tmp_path))["numbers.json"])
    keys = {k["key"]: k for k in data["keys"]}
    compared = _json(smoke.dirs["smoke_cpu"]["compare"] / "compare.json")["environment"]
    assert keys["setup-cpu"]["value"] == f"{compared['cpu_model']} ({compared['cpu_count']} logical CPUs)"
    assert keys["overhead-cpu"]["value"] == "Other CPU (128 logical CPUs)"
    assert keys["overhead-device"]["value"] == "cpu"
    assert keys["overhead-gpu"]["value"] == "none"
    assert keys["overhead-filesystem"]["value"] == "ext4"
    trained = _json(smoke.dirs["smoke_cpu"]["train"] / "train.json")["environment"]
    assert keys["train-cpu"]["value"] == f"{trained['cpu_model']} ({trained['cpu_count']} logical CPUs)"
    assert keys["train-gpu"]["value"] == "none"
    names = (
        "setup-cpu",
        "overhead-cpu",
        "overhead-gpu",
        "train-cpu",
        "train-gpu",
        "save-seconds-jabara",
        "ratio-whole-zstd",
    )
    assert {k: keys[k]["machine"] for k in names} == {
        "setup-cpu": "comparison",
        "overhead-cpu": "overhead",
        "overhead-gpu": "overhead",
        "train-cpu": "training",
        "train-gpu": "training",
        "save-seconds-jabara": "overhead",
        "ratio-whole-zstd": None,
    }
    cells = {c["column"]: c["machine"] for c in data["tables"][0]["rows"][0]}
    assert cells["encode MB/s"] == "comparison"
    assert cells["all %"] is None


@pytest.mark.parametrize(
    ("change", "pattern"),
    [
        (lambda d: d["environment"].update(cpu_model="Other CPU", cpu_count=128), r"CPU models and counts"),
        (lambda d: d["storage"].update(filesystem="otherfs"), r"file systems"),
        (lambda d: d["environment"].update(device="cuda", device_name="Other GPU"), r"devices"),
    ],
    ids=["cpu", "filesystem", "gpu"],
)
def test_overhead_results_of_different_machines_are_refused(
    smoke: Smoke,
    copied: dict[str, dict[str, Path]],
    tmp_path: Path,
    change: Callable[[dict[str, Any]], None],
    pattern: str,
) -> None:
    path = copied["smoke_cpu_muon"]["overhead"] / "overhead.json"
    edit(path, change)
    refused(
        config_for(smoke, copied, tmp_path), rf"{pattern} of the overhead measurements differ", re.escape(str(path))
    )


def test_the_gpu_keys_name_the_gpu_alone(smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path) -> None:
    """overhead-device reads 'cuda (<GPU>)'; overhead-gpu is the GPU name a sentence can cite."""
    for variant in VARIANTS:
        edit(
            copied[variant]["overhead"] / "overhead.json",
            lambda d: d["environment"].update(device="cuda", device_name="NVIDIA Test GPU"),
        )
    keys = {
        k["key"]: k["value"] for k in json.loads(produced(config_for(smoke, copied, tmp_path))["numbers.json"])["keys"]
    }
    assert keys["overhead-device"] == "cuda (NVIDIA Test GPU)"
    assert keys["overhead-gpu"] == "NVIDIA Test GPU"


def test_the_gpu_of_an_mps_run_is_none(smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path) -> None:
    """mps is the GPU of the CPU that overhead-cpu names, not a GPU of its own."""
    for variant in VARIANTS:
        edit(copied[variant]["overhead"] / "overhead.json", lambda d: d["environment"].update(device="mps"))
    keys = {
        k["key"]: k["value"] for k in json.loads(produced(config_for(smoke, copied, tmp_path))["numbers.json"])["keys"]
    }
    assert (keys["overhead-device"], keys["overhead-gpu"]) == ("mps", "none")


def test_a_checkpoint_without_the_timed_tar_zstd_level_is_refused(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path
) -> None:
    path = copied["smoke_cpu"]["compare"] / "compare.json"

    def drop_level_3(d: dict[str, Any]) -> None:
        ckpt = d["checkpoints"][0]
        ckpt["tar_zstd"] = [t for t in ckpt["tar_zstd"] if t["level"] != 3]

    edit(path, drop_level_3)
    refused(config_for(smoke, copied, tmp_path), rf"{re.escape(str(path))} step \d+: 0 tar_zstd entries of level 3")


def test_the_torch_release_drops_the_build_label(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path
) -> None:
    """The GPU machine runs a CUDA build (+cu132) and the comparison machine a CPU build (+cpu) of one release."""
    release = _json(smoke.dirs["smoke_cpu"]["train"] / "train.json")["environment"]["packages"]["torch"].split("+")[0]
    for variant in VARIANTS:
        edit(
            copied[variant]["overhead"] / "overhead.json",
            lambda d: d["environment"]["packages"].update(torch=f"{release}+cu999"),
        )
    keys = {
        k["key"]: k["value"] for k in json.loads(produced(config_for(smoke, copied, tmp_path))["numbers.json"])["keys"]
    }
    assert keys["setup-torch"] == release


@pytest.mark.parametrize(
    ("change", "pattern"),
    [
        (lambda e: e.update(cpu_model="Other CPU"), r"CPU models and counts of the train and resume stages differ"),
        (lambda e: e.update(device="cuda", device_name="Other GPU"), r"devices of the train and resume stages differ"),
        (lambda e: e.update(python="3.0.0"), r"Python versions differ"),
        (lambda e: e.update(platform="Other-1.0-x"), r"operating systems differ"),
        (lambda e: e["packages"].update(torch="0.0.1+cpu"), r"torch versions differ"),
    ],
    ids=["train-cpu", "train-gpu", "python", "os", "torch"],
)
def test_a_result_of_another_machine_or_software_is_refused(
    smoke: Smoke,
    copied: dict[str, dict[str, Path]],
    tmp_path: Path,
    change: Callable[[dict[str, Any]], None],
    pattern: str,
) -> None:
    """setup-os, setup-python, setup-torch and the training machine's keys state one value for every result they read,
    so a resume.json of another machine or another software stack has no value to give."""
    path = copied["smoke_cpu_muon"]["resume"] / "resume.json"
    edit(path, lambda d: change(d["environment"]))
    refused(config_for(smoke, copied, tmp_path), pattern, re.escape(str(path)))


def test_os_names_keep_the_release_before_the_build() -> None:
    assert report_keys._os_name("Linux-6.8.0-151-generic-x86_64-with-glibc2.39", "x86_64", "") == (
        "Linux 6.8.0 (x86_64, glibc 2.39)"
    )
    assert report_keys._os_name("Linux-6.8.0-147-generic-x86_64-with-glibc2.39", "x86_64", "") == (
        "Linux 6.8.0 (x86_64, glibc 2.39)"
    )
    assert report_keys._os_name("macOS-15.1-arm64-arm-64bit", "arm64", "") == "macOS 15.1 (arm64)"
    with pytest.raises(ReportRefused, match="is not <system>-<release>"):
        report_keys._os_name("Linux", "x86_64", "where")


def test_a_lossless_resume_that_diverged_is_refused(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path
) -> None:
    path = copied["smoke_cpu"]["resume"] / "resume.json"
    result = ResumeResult.model_validate_json(path.read_bytes())
    runs = [
        r.model_copy(update={"loss": [r.loss[0], math.nan, *r.loss[2:]]}) if r.name == "jabara" else r
        for r in result.hf.runs
    ]
    end = result.config.from_step + result.config.resume_steps
    hf = result.hf.model_copy(
        update={"runs": runs, "diffs": loss_diffs(runs, result.hf.loss_before, result.train.loss[:end])}
    )
    path.write_text(result.model_copy(update={"hf": hf}).model_dump_json(), encoding="utf-8")
    refused(
        config_for(smoke, copied, tmp_path), rf"{re.escape(str(path))}: failed: .*hf jabara: loss not finite at step 4"
    )


# --- the vision run ------------------------------------------------------------------------------------------------


def _vision_numbers(files: dict[str, str]) -> dict[str, str]:
    return parse_numbers(files["generated/numbers.tex"])


def _loaded(smoke: Smoke) -> tuple[list[report_runs.Run], report_runs.VisionRun]:
    """The smoke report's language-model runs and its vision run."""
    loaded = report_runs.load_runs(smoke.config)
    assert loaded.vision is not None
    return loaded.runs, loaded.vision


@pytest.fixture
def vision_copied(smoke: Smoke, tmp_path: Path) -> dict[str, Path]:
    """The vision run's compare result copied to `tmp_path`, so a test can break it; its train directory stays."""
    target = tmp_path / "vision-results" / "compare" / "smoke_cpu"
    target.mkdir(parents=True)
    shutil.copy(smoke.vision["compare"] / "compare.json", target)
    return {"train": smoke.vision["train"], "compare": target}


def with_vision(smoke: Smoke, tmp_path: Path, vision: dict[str, Path] | None, **fields: object) -> ReportConfig:
    """The smoke report config with the vision run's directories replaced (`None`: no vision run)."""
    raw = smoke.config.model_dump(mode="json")
    raw.update(
        vision=None if vision is None else {s: str(p) for s, p in vision.items()}, out_dir=str(tmp_path / "out")
    )
    return ReportConfig.model_validate({**raw, **fields})


def edit_vision_train(
    smoke: Smoke,
    tmp_path: Path,
    vision: dict[str, Path],
    change: Callable[[dict[str, Any]], None],
    checkpoints: bool = False,
) -> dict[str, Path]:
    """The vision run's train.json copied to `tmp_path` and changed (with its checkpoints too when `checkpoints`, so
    a test can change one), and the copied compare.json repointed at the copy as it is now."""
    target = tmp_path / "vision-results" / "train" / "smoke_cpu"
    if checkpoints:
        shutil.copytree(vision["train"], target)
        edit(target / "train.json", lambda d: d["config"].update(out_dir=str(target)))
    else:
        target.mkdir(parents=True)
        shutil.copy(vision["train"] / "train.json", target)
    edit(target / "train.json", change)
    data, sha = _json(target / "train.json"), sha256_file(target / "train.json")

    def repoint(result: dict[str, Any]) -> None:
        result.update(train=data, train_sha256=sha)
        result["config"].update(train_result=str(target / "train.json"))

    edit(vision["compare"] / "compare.json", repoint)
    return {"train": target, "compare": vision["compare"]}


def set_vision_commit(smoke: Smoke, tmp_path: Path, vision_copied: dict[str, Path], commit: str) -> dict[str, str]:
    """Record `commit` in the vision run's copied train.json and compare.json; the `vision` entry of a report config."""
    vision = edit_vision_train(smoke, tmp_path, vision_copied, lambda d: d["environment"].update(git_commit=commit))
    edit(vision["compare"] / "compare.json", lambda d: d["environment"].update(git_commit=commit))
    return {s: str(p) for s, p in vision.items()}


def test_the_vision_keys_come_from_the_vision_comparison_alone(smoke: Smoke) -> None:
    """Every vision key is recomputed from the raw compare.json of the vision run; the fixture gives the vision run
    other tensor sizes and another checkpoint count than the language-model runs, so a vision key that read
    language-model results, or a language-model key that read the vision run, would differ."""
    files = written(smoke.config.out_dir)
    assert mismatches(files, smoke) == []
    keys = {k["key"]: k for k in json.loads(files["numbers.json"])["keys"]}
    vision = _json(smoke.vision["compare"] / "compare.json")
    language = [_json(smoke.dirs[v]["compare"] / "compare.json") for v in VARIANTS]

    def raw(compares: list[Any]) -> int:
        return sum(r["raw_bytes"] for r in section_rows(compares, "lossless", "zstd/1"))

    assert raw([vision]) != raw(language)
    assert len(vision["checkpoints"]) != sum(len(c["checkpoints"]) for c in language)
    for key, twin in VISION_TWINS.items():
        assert keys[key]["in_paper"], key
        assert keys[key]["file"] == "numbers.tex", key
        if keys[key]["number"] is not None:
            assert not math.isclose(keys[key]["number"], keys[twin]["number"], rel_tol=1e-9), key
        # The provenance names the vision compare.json and no language-model file.
        sources = {f.split(": ")[0] for f in keys[key]["fields"]}
        assert sources == {os.path.relpath(smoke.vision["compare"] / "compare.json", smoke.config.out_dir)}, key
        assert not {f.split(": ")[0] for f in keys[twin]["fields"]} & sources, twin
    numbers = _vision_numbers(files)
    assert numbers["vision-num-checkpoints"] == str(len(vision["checkpoints"]))


def test_each_vision_key_is_its_twin_computed_over_the_vision_run() -> None:
    """Each vision key runs its language-model twin's function, the same object, over the vision run: a key mapped to
    the wrong twin computes another quantity, which the recomputation misses wherever the two values happen to agree
    (zstd/1 being the best codec makes ratio-whole-best equal ratio-whole-zstd)."""
    assert report_keys.VISION_TWINS == VISION_TWINS
    for key, twin in VISION_TWINS.items():
        vision, language = report_keys.KEYS[key], report_keys.KEYS[twin]
        assert (vision.reads, language.reads) == ("vision", "pooled"), key
        assert vision.compute is language.compute, key
        assert vision.japanese is language.japanese, key
        assert vision.config == language.config, key


def test_a_vision_run_changes_no_other_key(smoke: Smoke, tmp_path: Path) -> None:
    """Pooled keys, run keys, tables: the same values with and without the vision run; only the vision keys and the
    provenance of the keys of the shared measurement conditions differ."""
    with_, without = (build(with_vision(smoke, tmp_path, vision))[0] for vision in (dict(smoke.vision), None))
    assert [k.key for k in with_.keys if k.key.startswith("vision-")] == list(VISION_TWINS)
    assert not [k for k in without.keys if k.key.startswith("vision-")]
    assert {k.key: (k.value, k.number) for k in with_.keys if not k.key.startswith("vision-")} == {
        k.key: (k.value, k.number) for k in without.keys
    }
    assert with_.tables == without.tables
    assert with_.config.vision is not None
    assert without.config.vision is None
    assert any(s.run == VISION for s in with_.sources)
    assert not any(s.run == VISION for s in without.sources)


@pytest.mark.parametrize("key", list(VISION_TWINS))
def test_pooling_the_vision_run_into_a_language_model_key_is_caught(
    smoke: Smoke, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    twin, vision = VISION_TWINS[key], _loaded(smoke)[1]
    real = report_keys.KEYS[twin]
    with monkeypatch.context() as m:
        m.setitem(
            report_keys.KEYS, twin, dataclasses.replace(real, compute=lambda runs: real.compute([*runs, vision]))
        )
        bad = mismatches(produced(smoke.config), smoke)
    assert any(b.startswith(f"{twin}:") for b in bad), bad
    assert mismatches(produced(smoke.config), smoke) == []


def test_pooling_the_vision_run_into_a_table_is_caught(smoke: Smoke, monkeypatch: pytest.MonkeyPatch) -> None:
    vision, real = _loaded(smoke)[1], report.compute_tables
    pooled: Any = real  # the mutation hands the tables a list that holds the vision run too
    with monkeypatch.context() as m:
        m.setattr(report, "compute_tables", lambda spec, runs: pooled(spec, [*runs, vision]))
        bad = mismatches(produced(smoke.config), smoke)
    assert any(b.startswith("table-lossless") for b in bad), bad
    assert any(b.startswith("table-lossy") for b in bad), bad
    assert mismatches(produced(smoke.config), smoke) == []


@pytest.mark.parametrize("key", list(VISION_TWINS))
def test_reading_a_vision_key_from_a_language_model_run_is_caught(
    smoke: Smoke, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    real, run = report_keys.KEYS[key], _loaded(smoke)[0][0]
    with monkeypatch.context() as m:
        m.setitem(report_keys.KEYS, key, dataclasses.replace(real, compute=lambda vision: real.compute([run])))
        bad = mismatches(produced(smoke.config), smoke)
    assert any(b.startswith(f"{key}:") for b in bad), bad
    assert mismatches(produced(smoke.config), smoke) == []


@pytest.mark.parametrize("fault", ["missing", "failed", "stale", "dirty", "other-commit", "uncommitted-config"])
def test_the_vision_comparison_is_checked_as_strictly_as_any_other(
    smoke: Smoke, tmp_path: Path, vision_copied: dict[str, Path], fault: str
) -> None:
    path = vision_copied["compare"] / "compare.json"
    patterns: tuple[str, ...]
    if fault == "missing":
        path.unlink()
        patterns = (rf"{re.escape(str(path))}: missing",)
    elif fault == "failed":
        failed = path.rename(path.with_name("compare.failed.json"))
        patterns = (rf"{re.escape(str(failed))}: the compare stage failed",)
    elif fault == "stale":
        edit(path, lambda d: d.update(train_sha256="0" * 64))
        patterns = (rf"{re.escape(str(path))}: stale, .*train\.json: SHA-256 differs",)
    elif fault == "dirty":
        edit(path, lambda d: d["environment"].update(git_dirty=True))
        patterns = (rf"{re.escape(str(path))}: measured on a dirty tree",)
    elif fault == "other-commit":
        edit(path, lambda d: d["environment"].update(git_commit="1" * 40))
        patterns = (r"the results come from 2 commits", rf"{'1' * 40} in {re.escape(str(path))}[;.]")
    else:
        edit(path, lambda d: d["config"].update(repeats=3))
        patterns = (
            (
                rf"{re.escape(str(path))}: run {VISION}: its compare config matches no config committed at "
                rf"{smoke_commit(smoke)} in config/vision/compare/run_compare/; the closest, "
                r"tests: configs/vision/compare/smoke_cpu\.json, differs in repeats \(recorded 3, committed 2\)\."
            ),
        )
    refused(with_vision(smoke, tmp_path, vision_copied), *patterns)


@pytest.mark.parametrize("fault", ["missing", "failed", "stale", "dirty", "other-commit", "uncommitted-config"])
def test_the_vision_training_is_checked_as_strictly_as_any_other(
    smoke: Smoke, tmp_path: Path, vision_copied: dict[str, Path], fault: str
) -> None:
    patterns: tuple[str, ...]
    if fault == "missing":
        nowhere = {**vision_copied, "train": tmp_path / "nowhere"}
        patterns = (rf"{re.escape(str(nowhere['train'] / 'train.json'))}: missing",)
    elif fault == "failed":
        failed = tmp_path / "failed-train"
        failed.mkdir()
        (failed / "train.failed.json").write_text("{}", encoding="utf-8")
        nowhere = {**vision_copied, "train": failed}
        patterns = (rf"{re.escape(str(failed / 'train.failed.json'))}: the train stage failed",)
    else:
        changes: dict[str, Any] = {
            "stale": lambda d: None,
            "dirty": lambda d: d["environment"].update(git_dirty=True),
            "other-commit": lambda d: d["environment"].update(git_commit="1" * 40),
            "uncommitted-config": lambda d: d["config"].update(lr=0.02),
        }
        nowhere = edit_vision_train(smoke, tmp_path, vision_copied, changes[fault], checkpoints=fault == "stale")
        train = nowhere["train"] / "train.json"
        if fault == "stale":
            checkpoint = nowhere["train"] / "step-000002" / "model.safetensors"
            data = checkpoint.read_bytes()
            checkpoint.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
            patterns = (rf"{re.escape(str(train))}: stale, .*model\.safetensors: SHA-256 differs",)
        elif fault == "dirty":
            patterns = (rf"{re.escape(str(train))}: measured on a dirty tree",)
        elif fault == "other-commit":
            patterns = (r"the results come from 2 commits", rf"{'1' * 40} in {re.escape(str(train))}[;.]")
        else:
            patterns = (
                (
                    rf"{re.escape(str(train))}: run {VISION}: its train config matches no config committed at "
                    rf"{smoke_commit(smoke)} in config/vision/train/run_vision_train/; the closest, "
                    r"tests: configs/vision/train/smoke_cpu\.json, differs in lr \(recorded 0\.02, committed 0\.05\)\."
                ),
            )
    refused(with_vision(smoke, tmp_path, nowhere), *patterns)


def test_a_vision_entry_that_names_language_model_results_is_refused(smoke: Smoke, tmp_path: Path) -> None:
    """A vision entry is read as a vision train.json, and its compare must have read that train.json."""
    language = smoke.dirs["smoke_cpu"]
    refused(
        with_vision(smoke, tmp_path, {"train": language["train"], "compare": language["compare"]}),
        rf"{re.escape(str(language['train'] / 'train.json'))}: does not validate as VisionTrainResult",
    )
    refused(
        with_vision(smoke, tmp_path, {"train": smoke.vision["train"], "compare": language["compare"]}),
        rf"{re.escape(str(language['compare'] / 'compare.json'))}: reads {re.escape(str(language['train']))}.*train\.json, "
        rf"not {re.escape(str(smoke.vision['train']))}.*train\.json",
    )


def _section_env(change: Callable[[dict[str, Any]], None]) -> Callable[[Any], None]:
    def edit_section(compare: dict[str, Any]) -> None:
        change(compare["checkpoints"][1]["sections"][0]["report"]["environment"])

    return edit_section


# What the paper states once, for every measurement: the vision run's comparison must agree on each. The candidates per
# process (a field that can only be 1) cannot differ in a result that validates.
CONDITIONS = {
    "threads": (_section_env(lambda e: e.update(threads=3)), r"thread counts differ", r"3 in "),
    "repeats": (_section_env(lambda e: e.update(repeats=3)), r"repeats differ", r"3 in "),
    "spin": (_section_env(lambda e: e.update(spin_seconds=0.5)), r"spin lengths differ", r"0\.5 in "),
    "cpu": (
        lambda d: d["environment"].update(cpu_model="Another CPU"),
        r"CPU models and counts differ",
        "Another CPU",
    ),
    "allocator": (
        lambda d: d["isolation"]["allocator"].update(libc="glibc", version="1.0"),
        r"allocators differ",
        r"glibc",
    ),
}


@pytest.mark.parametrize("condition", list(CONDITIONS))
def test_a_vision_comparison_measured_under_other_conditions_is_refused(
    smoke: Smoke,
    tmp_path: Path,
    vision_copied: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    condition: str,
) -> None:
    """The paper states one thread count, one repeat count and one CPU for every codec measurement, the vision run's
    included, so the vision comparison joins the comparison of the language-model runs in `Context.compared`. Without
    that (the mutation), the report accepts it."""
    change, what, shown = CONDITIONS[condition]
    path = vision_copied["compare"] / "compare.json"
    edit(path, change)
    cfg = with_vision(smoke, tmp_path, vision_copied)
    with monkeypatch.context() as m:
        m.setattr(report_keys.Context, "compared", property(lambda self: self.runs))
        assert produced(cfg)["generated/numbers.tex"]
    with pytest.raises(ReportRefused, match=what) as e:
        produced(cfg)
    assert re.search(shown, str(e.value)), str(e.value)
    assert str(path) in str(e.value), str(e.value)


def test_the_vision_run_has_to_be_measured_at_the_commit_of_every_other_result(
    smoke: Smoke, tmp_path: Path, vision_copied: dict[str, Path]
) -> None:
    """The vision train.json is one of the results that must share the commit."""
    nowhere = edit_vision_train(smoke, tmp_path, vision_copied, lambda d: d["environment"].update(git_commit="2" * 40))
    refused(with_vision(smoke, tmp_path, nowhere), r"the results come from 2 commits", rf"{'2' * 40} in .*train\.json")


def test_a_report_config_without_a_vision_run_emits_no_vision_key(smoke: Smoke, tmp_path: Path) -> None:
    files = produced(with_vision(smoke, tmp_path, None))
    assert not [k for k in parse_numbers(files["generated/numbers.tex"]) if k.startswith("vision-")]
    assert not [k for k in parse_numbers(files["generated/numbers-extra.tex"]) if k.startswith("vision-")]
    data = json.loads(files["numbers.json"])
    assert data["config"]["vision"] is None
    assert not any(s["run"].startswith("vision") for s in data["sources"])
    assert "## Vision run" not in files["summary.md"]


def test_a_report_at_a_newer_commit_reads_the_results_of_an_older_one(
    smoke: Smoke,
    copied: dict[str, dict[str, Path]],
    vision_copied: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The commit rule: every result records one commit, and the committed configs and the extension table are read at
    that commit, not at the checkout's. Here every result of the smoke runs, the vision run's included, records the
    parent of the checked-out commit, and the report reads them at the checked-out one."""
    older = subprocess.run(
        ["git", "rev-parse", "--verify", "-q", "HEAD~1^{commit}"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    if not older or older == smoke_commit(smoke):
        pytest.skip("the checkout has no commit before the one the smoke results record")
    for variant in VARIANTS:
        for stage in STAGES:
            set_commit(copied, variant, stage, older, tmp_path)
    vision = set_vision_commit(smoke, tmp_path, vision_copied, older)
    cfg = config_for(smoke, copied, tmp_path, vision=vision)
    # The copies of train.json moved the run's directories, so the configs the results record are no longer the ones the
    # fixture saved; they count as committed too. The committed configs are still read at the results' commit.
    relocated: dict[tuple[str, str], list[BaseModel]] = {}
    for variant in VARIANTS:
        for stage in STAGES:
            recorded = _json(copied[variant][stage] / f"{stage}.json")["config"]
            relocated.setdefault(("llm", stage), []).append(report_runs.STAGE_CONFIGS[stage].model_validate(recorded))
    for stage in ("train", "compare"):
        recorded = _json(Path(vision[stage]) / f"{stage}.json")["config"]
        relocated.setdefault(("vision", stage), []).append(report_runs.VISION_CONFIGS[stage].model_validate(recorded))
    previous = report_runs.committed_configs
    read_at: list[str] = []

    def committed(
        stage: report_runs.Stage, commit: str, pipeline: report_runs.Pipeline = "llm"
    ) -> dict[str, BaseModel | str]:
        read_at.append(commit)
        extra = {f"tests: relocated {pipeline} {stage} {i}": c for i, c in enumerate(relocated[(pipeline, stage)])}
        return {**previous(stage, commit, pipeline), **extra}

    monkeypatch.setattr(report_runs, "committed_configs", committed)
    now = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout
    assert older != now.strip()
    report_, _ = build(cfg)
    assert set(read_at) == {older}
    keys = {k.key: k.value for k in report_.keys}
    assert keys["setup-commit"] == older
    assert {s.git_commit for s in report_.sources} == {older}
    here = {k["key"]: k["value"] for k in json.loads(written(smoke.config.out_dir)["numbers.json"])["keys"]}
    assert {k: v for k, v in keys.items() if k != "setup-commit"} == {
        k: v for k, v in here.items() if k != "setup-commit"
    }


# --- the cited set ---------------------------------------------------------------------------------------------------


def test_the_cited_set_is_the_papers_and_the_keys_it_no_longer_cites_stay_as_extra_keys(smoke: Smoke) -> None:
    """Derived from the paper's NUMBERS-NEEDED.md (PAPER_KEYS, 35 keys) and the specification as it was on main (30
    cited keys): seven added, two kept as extra keys, none deleted."""
    on_main = PAPER_KEYS - {
        "resume-restored-tensors-hf",
        "quant-resume-maxdiff-log",
        "quant-resume-maxdiff-linear",
        *VISION_TWINS,
    } | {"quant-resume-codec", "quant-resume-loss-diff"}
    assert len(PAPER_KEYS) == 35
    assert len(on_main) == 30
    files = written(smoke.config.out_dir)
    cited, extra = parse_numbers(files["generated/numbers.tex"]), parse_numbers(files["generated/numbers-extra.tex"])
    assert set(cited) == PAPER_KEYS
    assert {"quant-resume-codec", "quant-resume-loss-diff"} <= set(extra)
    assert not set(extra) & PAPER_KEYS
    assert smoke.config.quant_resume_codec == "quant8-log/1"
    assert extra["quant-resume-loss-diff"] == cited["quant-resume-maxdiff-log"]
    # Every newly cited key, from the raw result JSON.
    resumed = _json(smoke.dirs["smoke_cpu"]["resume"] / "resume.json")
    (jabara,) = (r for r in resumed["hf"]["runs"] if r["name"] == "jabara")
    assert cited["resume-restored-tensors-hf"] == f"{jabara['restored_state']['tensors']:,}"
    assert jabara["restored_state"]["identical"] is True
    assert jabara["restored_state"]["differing"] == []
    runs = {r["name"]: r for r in resumed["hf"]["runs"]}
    first = resumed["config"]["from_step"] + 1
    assert cited["quant-resume-maxdiff-log"] == fmt_loss(_loss_diff(runs, "quant8-log/1", first)[0])
    assert cited["quant-resume-maxdiff-linear"] == fmt_loss(_loss_diff(runs, "quant8-linear/1", first)[0])


def test_a_resume_whose_lossless_run_restored_a_different_tensor_is_refused(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path
) -> None:
    """resume-restored-tensors-hf is cited in the sentence 'all N restored tensors were identical': the stage's checks
    refuse any resume.json for which that is false, so the report never prints N beside a difference."""
    path = copied["smoke_cpu"]["resume"] / "resume.json"
    result = ResumeResult.model_validate_json(path.read_bytes())
    runs = [
        r.model_copy(
            update={
                "restored_state": r.restored_state.model_copy(update={"differing": ["a.weight"], "identical": False})
            }
        )
        if r.name == "jabara"
        else r
        for r in result.hf.runs
    ]
    path.write_text(result.model_copy(update={"hf": result.hf.model_copy(update={"runs": runs})}).model_dump_json())
    refused(
        config_for(smoke, copied, tmp_path),
        rf"{re.escape(str(path))}: failed: .*hf jabara: restored tensors differ from the saved state: \['a\.weight'\]",
    )


def test_a_diverged_quantizer_run_keeps_its_marker_and_the_report_says_so(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The paper's sentence expects a number. A diverged run prints the marker, never a number that hides the
    divergence, and the report says so in summary.md and its log, naming the cited key, so that the lead rewords the
    sentence."""
    summary = (smoke.config.out_dir / "summary.md").read_text(encoding="utf-8")
    assert "## Warnings" not in summary
    path = copied["smoke_cpu"]["resume"] / "resume.json"
    result = ResumeResult.model_validate_json(path.read_bytes())
    runs = [
        r.model_copy(update={"loss": [r.loss[0], math.nan, *r.loss[2:]]}) if r.name == "quant8-log/1" else r
        for r in result.hf.runs
    ]
    end = result.config.from_step + result.config.resume_steps
    hf = result.hf.model_copy(
        update={"runs": runs, "diffs": loss_diffs(runs, result.hf.loss_before, result.train.loss[:end])}
    )
    path.write_text(result.model_copy(update={"hf": hf}).model_dump_json(), encoding="utf-8")
    cfg = config_for(smoke, copied, tmp_path)
    with caplog.at_level("WARNING", logger="jabara_experiments.llm.report"):
        report.run_report(cfg)
    files = written(cfg.out_dir)
    assert mismatches(files, smoke, copied) == []
    keys = {k["key"]: k for k in json.loads(files["numbers.json"])["keys"]}
    marker = keys["quant-resume-maxdiff-log"]["value"]
    assert re.fullmatch(r"diverged at step \d+(, after differing by at most .*)?", marker), marker
    # In the PDF the marker is red and bold, as a missing key is red, and the paper compiles it with the packages it has.
    lines = files["generated/numbers.tex"].splitlines()
    assert f"\\jbrset{{quant-resume-maxdiff-log}}{{\\textcolor{{red}}{{\\textbf{{{marker}}}}}}}" in lines
    assert [line for line in lines if "\\textcolor" in line] == [line for line in lines if "maxdiff-log}" in line]
    assert "\\textcolor" not in files["generated/numbers-extra.tex"]
    assert keys["quant-resume-maxdiff-log"]["diverged"] is True
    assert keys["quant-resume-maxdiff-log"]["number"] is None
    assert keys["quant-resume-maxdiff-linear"]["diverged"] is False
    assert keys["resume-maxdiff-hf"]["diverged"] is False
    summary = files["summary.md"]
    assert summary.index("## Warnings") < summary.index("## Runs")
    assert "THE PAPER CITES `quant-resume-maxdiff-log` AND ITS VALUE IS NOT A NUMBER" in summary
    assert "`quant-resume-loss-diff` (not cited by the paper)" in summary
    assert "quant-resume-maxdiff-linear" not in summary.split("## Runs")[0]
    logged = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("THE PAPER CITES `quant-resume-maxdiff-log`" in m for m in logged), logged


def test_the_text_keys_of_the_paper_are_in_japanese_unless_they_are_codec_ids(smoke: Smoke) -> None:
    """numbers-ja.tex holds every cited text key whose value is a phrase; the two codec ids stay as they are."""
    spec = load_spec()
    text_keys = {k.key for k in spec.keys if k.in_paper and k.format == "text"}
    ja = parse_numbers(written(smoke.config.out_dir)["generated/numbers-ja.tex"])
    assert text_keys - set(ja) == {"ratio-whole-best-codec", "vision-ratio-whole-best-codec"}
    assert {k for k, d in report_keys.KEYS.items() if d.japanese} - text_keys == {
        "setup-allocator",
        "train-cpu",
        "overhead-cpu",
    }


# --- the checks have teeth: each mutation of the code is caught, and the unmutated code passes again ------------


def test_swapped_role_columns_are_caught(smoke: Smoke) -> None:
    spec = load_spec()
    lossless = spec.tables[0]
    weight, adam_m, *rest = lossless.columns
    swapped = [weight.model_copy(update={"role": "adam_m"}), adam_m.model_copy(update={"role": "weight"}), *rest]
    mutated = spec.model_copy(update={"tables": [lossless.model_copy(update={"columns": swapped}), *spec.tables[1:]]})
    bad = mismatches(produced(smoke.config, spec=mutated), smoke)
    assert any(b.startswith("table-lossless row 1 column 2") for b in bad)
    assert mismatches(produced(smoke.config), smoke) == []


def test_a_delta_row_that_coded_a_tensor_without_a_base_is_refused_by_the_table(smoke: Smoke) -> None:
    """`compare` writes compare.failed.json for such a row and the report refuses that file; the cell checks the rows
    it sums as well, so a delta percentage never includes a tensor that was not delta coded."""
    run, *rest = report_runs.load_runs(smoke.config).runs

    def with_fallback(section: Section) -> Section:
        rows = [r.model_copy(update={"fallback_tensors": 1}) for r in section.report.rows]
        return section.model_copy(update={"report": section.report.model_copy(update={"rows": rows})})

    checkpoints = [
        c.model_copy(update={"sections": [with_fallback(s) if s.name == "delta_prev" else s for s in c.sections]})
        for c in run.compare.checkpoints
    ]
    broken = dataclasses.replace(run, compare=run.compare.model_copy(update={"checkpoints": checkpoints}))
    column = ColumnSpec(label="all %", measure="size", role=None, unit="% of raw", format="decimal1")
    with pytest.raises(ReportRefused, match=r"xor-delta/1 / all %: a delta row coded \d+ tensors without a base"):
        report_keys.cell([broken, *rest], RowSpec(candidate="xor-delta/1", section="delta_prev"), column)
    report_keys.cell([run, *rest], RowSpec(candidate="xor-delta/1", section="delta_prev"), column)


def test_a_mean_of_per_row_ratios_is_caught(smoke: Smoke, monkeypatch: pytest.MonkeyPatch) -> None:
    """The wrong denominator: each row's stored / raw averaged, instead of the sum of stored over the sum of raw."""
    with monkeypatch.context() as m:
        m.setattr(
            report_keys,
            "_size",
            lambda rows: sum(Fraction(100 * r.stored_bytes, r.raw_bytes) for r in rows) / len(rows),
        )
        bad = mismatches(produced(smoke.config), smoke)
    assert any(b.startswith("ratio-whole-zstd") for b in bad)
    assert any("table-lossy" in b for b in bad)
    assert mismatches(produced(smoke.config), smoke) == []


def test_the_first_repeat_instead_of_the_best_is_caught(smoke: Smoke, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = section_rows([_json(smoke.dirs[v]["compare"] / "compare.json") for v in VARIANTS], "lossless", "zstd/1")
    assert any(r["encode_seconds_all"][0] != min(r["encode_seconds_all"]) for r in rows)
    with monkeypatch.context() as m:
        m.setattr(report_keys, "_seconds", lambda row, kind: getattr(row, f"{kind}_seconds_all")[0])
        bad = mismatches(produced(smoke.config), smoke)
    assert any("table-lossless" in b and "numbers.json" in b for b in bad)
    assert mismatches(produced(smoke.config), smoke) == []


def _step_as_other(compare: dict[str, Any]) -> None:
    """The smoke runs have no tensor of the role `other` (optimizer state no schema names); call their step counters
    that."""
    for ckpt in compare["checkpoints"]:
        ckpt["dtypes"]["other"] = ckpt["dtypes"].pop("step")
        for section in ckpt["sections"]:
            for row in section["report"]["rows"]:
                if row["role"] == "step":
                    row["role"] = "other"


def test_the_role_other_counts_in_every_role_and_is_named(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edit(copied["smoke_cpu_muon"]["compare"] / "compare.json", _step_as_other)
    cfg = config_for(smoke, copied, tmp_path)
    files = produced(cfg)
    assert mismatches(files, smoke, copied) == []
    assert "other optimizer state" in parse_numbers(files["generated/numbers.tex"])["setup-dtypes"]
    real = report_keys._rows

    def without_other(
        runs: Sequence[report_runs.Compared], section: str, candidate: str, role: str | None = None
    ) -> list[BenchRow]:
        rows = real(runs, section, candidate, role)
        return [r for r in rows if r.role != "other"] if role is None else rows

    with monkeypatch.context() as m:
        m.setattr(report_keys, "_rows", without_other)
        bad = mismatches(produced(cfg), smoke, copied)
    assert any(b.startswith("ratio-whole-zstd") for b in bad), bad
    assert any("column 5" in b for b in bad), bad


def test_pooling_runs_with_other_thread_counts_is_caught(
    smoke: Smoke, copied: dict[str, dict[str, Path]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the check that the conditions agree, the report sums the rows of both runs into one table."""
    edit(copied["smoke_cpu_muon"]["compare"] / "compare.json", _threads_3)
    cfg = config_for(smoke, copied, tmp_path)
    with monkeypatch.context() as m:
        m.setattr(report_keys, "one", lambda values, what: next(iter(values))[0])
        assert produced(cfg)["generated/table-lossless.tex"]
    with pytest.raises(ReportRefused, match="thread counts differ"):
        produced(cfg)


# Resume keys on losses that differ: on the CPU every lossless difference is 0, which cannot tell the runs apart.
OFFSETS = {
    "hf": {"jabara": [1e-3, 4e-3, 2e-3, 3e-4], "original_b": [6e-3, 1e-4, 2e-4, 5e-4]},
    "lightning": {"jabara": [2e-4, 5e-4, 7e-3, 1e-3], "original_b": [1e-4, 2e-3, 3e-4, 9e-3]},
}


def perturb(path: Path) -> None:
    """Add OFFSETS to the losses of the lossless runs of a copied resume.json, with the diffs that follow from them,
    so each of max and last, jabara and original_b, Trainer and Lightning gives another number."""
    result = ResumeResult.model_validate_json(path.read_bytes())
    end = result.config.from_step + result.config.resume_steps
    for fw, offsets in OFFSETS.items():
        f = getattr(result, fw)
        runs = [
            r.model_copy(update={"loss": [x + d for x, d in zip(r.loss, offsets[r.name], strict=True)]})
            if r.name in offsets
            else r
            for r in f.runs
        ]
        diffs = loss_diffs(runs, f.loss_before, result.train.loss[:end])
        result = result.model_copy(update={fw: f.model_copy(update={"runs": runs, "diffs": diffs})})
    path.write_text(result.model_dump_json(), encoding="utf-8")


def _min_baseline(run: report_runs.Run) -> report_format.Value:
    values = [report_keys._lossless(run, fw, "original_b", "max_abs") for fw in ("hf", "lightning")]
    return report_format.Value(min(v.exact for v in values if isinstance(v.exact, Fraction)), "min", ())


@pytest.mark.parametrize(
    ("key", "mutation"),
    [
        ("resume-maxdiff-hf", partial(report_keys._lossless, framework="hf", name="original_b", field="max_abs")),
        ("resume-maxdiff-hf", partial(report_keys._lossless, framework="lightning", name="jabara", field="max_abs")),
        (
            "resume-maxdiff-lightning",
            partial(report_keys._lossless, framework="lightning", name="jabara", field="final_abs"),
        ),
        ("resume-maxdiff-baseline", _min_baseline),
    ],
    ids=["original_b-for-jabara", "lightning-for-hf", "last-for-max", "min-for-max"],
)
def test_resume_keys_tell_runs_frameworks_and_steps_apart(
    smoke: Smoke,
    copied: dict[str, dict[str, Path]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    mutation: Callable[..., report_format.Value],
) -> None:
    for variant in VARIANTS:
        perturb(copied[variant]["resume"] / "resume.json")
    cfg = config_for(smoke, copied, tmp_path)
    numbers = parse_numbers(produced(cfg)["generated/numbers.tex"])
    assert len({numbers[k] for k in ("resume-maxdiff-hf", "resume-maxdiff-lightning", "resume-maxdiff-baseline")}) == 3
    assert mismatches(produced(cfg), smoke, copied) == []
    with monkeypatch.context() as m:
        m.setitem(report_keys.KEYS, key, dataclasses.replace(report_keys.KEYS[key], compute=mutation))
        bad = mismatches(produced(cfg), smoke, copied)
    assert any(b.startswith(f"{key}:") for b in bad), bad
    assert mismatches(produced(cfg), smoke, copied) == []


def test_several_models_get_keys_of_their_own(smoke: Smoke) -> None:
    """The smoke runs again, as a second model: pooled keys count both, `-<model>` keys each one."""
    runs = report_runs.load_runs(smoke.config).runs

    def renamed(model: str) -> list[report_runs.Run]:
        return [
            dataclasses.replace(
                r, train=r.train.model_copy(update={"config": r.train.config.model_copy(update={"model": model})})
            )
            for r in runs
        ]

    keys = {k.key: k.value for k in report.compute_keys(load_spec(), runs + renamed("org/Other-Model"), smoke.config)}
    first = runs[0].model_slug
    assert keys["setup-num-runs"] == "4"
    assert keys[f"setup-num-runs-{first}"] == keys["setup-num-runs-other-model"] == "2"
    assert re.search(r" and Other-Model \(0\.0\d+M parameters, random init\)$", keys["setup-models"])
    assert keys["ratio-whole-zstd"] == keys[f"ratio-whole-zstd-{first}"] == keys["ratio-whole-zstd-other-model"]
    assert keys["resume-maxdiff-hf-muon-other-model"] == keys["resume-maxdiff-hf-muon"]
    with pytest.raises(ReportRefused, match="already exist"):
        report.compute_keys(load_spec(), runs + renamed("org/Muon"), smoke.config)


def test_the_commit_and_the_extension_lines_are_those_of_the_results(smoke: Smoke) -> None:
    """setup-commit is the commit every result records, and the loc-* keys come from examples/extend/README.md as
    that commit holds it, not from the working tree."""
    commit = smoke_commit(smoke)
    readme = subprocess.run(
        ["git", "show", f"{commit}:examples/extend/README.md"], cwd=REPO, capture_output=True, check=True
    ).stdout
    rows = dict(re.findall(r"^\| `(\w+\.py)` \| .+? \| (\d+) \|$", readme.decode(), re.MULTILINE))
    data = json.loads(written(smoke.config.out_dir)["numbers.json"])
    keys = {k["key"]: k["value"] for k in data["keys"]}
    assert keys["setup-commit"] == commit
    assert (keys["loc-codec"], keys["loc-schema"], keys["loc-assigner"]) == (
        rows["codec_with_params.py"],
        rows["custom_schema.py"],
        rows["custom_assigner.py"],
    )
    (source,) = (s for s in data["sources"] if s["stage"] == "examples")
    assert (source["git_commit"], source["sha256"]) == (commit, hashlib.sha256(readme).hexdigest())


# --- the specification and the formatter ---------------------------------------------------------------------------


def test_the_spec_names_the_papers_keys_and_every_key_has_a_function(tmp_path: Path) -> None:
    spec = load_spec()
    assert {k.key for k in spec.keys if k.in_paper} == PAPER_KEYS
    assert [(t.name, len(t.columns), [(r.candidate, r.section) for r in t.rows]) for t in spec.tables] == [
        (name, TABLE_COLUMNS[name], rows) for name, rows in TABLE_ROWS.items()
    ]
    path = tmp_path / "spec.json"
    path.write_text(spec.model_copy(update={"keys": spec.keys[1:]}).model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="setup-models"):
        load_spec(path)


def test_a_run_key_reads_the_stage_its_name_starts_with() -> None:
    """A run without that stage gets no copy of the key, so a key filed under the wrong stage would vanish or fail."""
    prefixes = {"resume": ("resume-", "quant-resume-"), "overhead": ("save-", "load-")}
    run_keys = [k.key for k in load_spec().keys if k.scope == "run"]
    assert run_keys
    assert all(k.startswith(prefixes[report_keys.KEYS[k].reads]) for k in run_keys)


@pytest.mark.parametrize(
    ("value", "fmt", "text"),
    [
        (Fraction(1999, 20), "decimal1", "100.0"),  # 99.95 rounds up across a digit
        (Fraction(49, 4), "decimal1", "12.3"),  # an exact tie rounds half up
        (Fraction(0), "decimal1", "0.0"),
        (0.04999999999999999, "decimal1", "0.050"),  # not zero: two significant digits instead of 0.0
        (Fraction(43, 1000), "decimal1", "0.043"),
        (0.0072, "decimal1", "0.0072"),
        (Fraction(995, 100000), "decimal1", "0.010"),  # rounds up across a power of ten
        (Fraction(1, 8 * 10**6), "decimal1", "0.00000013"),  # half up, and never in exponent form
        (Fraction(1, 20), "decimal1", "0.1"),
        (Fraction(2, 5), "integer", "0.40"),
        (Fraction(1, 2), "integer", "1"),
        (Fraction(0), "integer", "0"),
        (Fraction(19995, 10), "integer", "2,000"),
        (Fraction(0), "sci2", "0"),
        (0.0, "sci2", "0"),
        (Fraction(31, 100000), "sci2", "$3.1{\\times}10^{-4}$"),
        (9.96e-5, "sci2", "$1.0{\\times}10^{-4}$"),  # rounds up across a power of ten
        (9.94e-5, "sci2", "$9.9{\\times}10^{-5}$"),
        (5e-324, "sci2", "$4.9{\\times}10^{-324}$"),  # the smallest positive float, exactly 4.94...e-324
        (Fraction(15, 1000), "sci2", "$1.5{\\times}10^{-2}$"),
        (Fraction(125, 100) - Fraction(1, 10**40), "sci2", "1.2"),  # no rounding before the last
        (2.236328125, "sci2", "2.2"),  # the measured quant8-log/1 weight error: positional from 1 up
        (Fraction(999, 1000), "sci2", "1.0"),  # rounds to 1.0, which is positional
        (Fraction(99, 100), "sci2", "$9.9{\\times}10^{-1}$"),
        (12345.6, "sci2", "12,000"),
        (1234567, "count", "1,234,567"),
        (0, "count", "0"),
        (True, "yesno", "yes"),
        ("AMD EPYC 7543 & 50% of_it", "text", "AMD EPYC 7543 \\& 50\\% of\\_it"),
        (
            Diverged(37, Fraction(3, 1000)),
            "loss",
            "diverged at step 37, after differing by at most $3.0{\\times}10^{-3}$",
        ),
        (Diverged(3, None), "loss", "diverged at step 3"),
        (Fraction(0), "loss", "0"),
        (59.0388, "loss", "59"),  # the real AdamW quant8-linear/1 difference
        (70.479, "loss", "70"),
        (0.000173, "loss", "$1.7{\\times}10^{-4}$"),
        (1.2, "loss", "1.2"),
        (200, "loss", "200"),
        (1.0, "loss", "1.0"),
        (59.5, "loss", "60"),  # half up on the decimal value
        (12345.6, "loss", "12,000"),  # two significant digits, never 12,346
        (Fraction(995, 100), "loss", "10"),  # 9.95 rounds up across a power of ten
        (Fraction(1995, 20), "loss", "100"),  # 99.75 -> 100
        (Fraction(199, 2), "loss", "100"),  # 99.5 -> 100
        (Fraction(999, 1000), "loss", "1.0"),  # 0.999 rounds to 1.0, which is positional
        (Fraction(995, 1000), "loss", "1.0"),
        (Fraction(99, 100), "loss", "$9.9{\\times}10^{-1}$"),  # below 1 and stays below 1
        (99999, "loss", "100,000"),
        (Fraction(-1, 10**40), "loss", "$-1.0{\\times}10^{-40}$"),
        (Fraction(1, 10) ** 300 * 3, "loss", "$3.0{\\times}10^{-300}$"),
        (Diverged(5, Fraction(590388, 10000)), "loss", "diverged at step 5, after differing by at most 59"),
        (Fraction(59, 1), "sci2", "59"),  # a tensor error of 1 or more prints as a loss difference does
    ],
)
def test_format_value_rounds_once_as_the_spec_says(value: Exact, fmt: Format, text: str) -> None:
    assert format_value(value, fmt) == text


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("fmt", ["decimal1", "integer", "sci2", "loss"])
def test_format_value_refuses_a_number_that_is_not_finite(value: float, fmt: Format) -> None:
    with pytest.raises(ValueError, match="not a finite number"):
        format_value(value, fmt)


@pytest.mark.parametrize(
    ("value", "fmt"), [(1.5, "count"), (True, "count"), (1, "text"), ("1", "sci2"), (Diverged(1, None), "sci2")]
)
def test_format_value_refuses_a_value_its_format_does_not_take(value: Exact, fmt: Format) -> None:
    with pytest.raises(TypeError):
        format_value(value, fmt)


# --- configs and documentation ------------------------------------------------------------------------------------


PAPER_RUNS = ["smollm2_135m_adamw", "smollm2_135m_muon", "smollm2_360m_adamw", "qwen2_5_0_5b_adamw"]


@pytest.mark.parametrize("variant", ["smoke_cpu", "smollm2_135m", "paper"])
def test_report_configs_read_the_runs_of_the_stage_configs(variant: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JABARA_LOCAL_SCRATCH", "/local/scratch")
    cfg = load_cli_config(ReportConfig, _config("report", variant))
    names = {"smoke_cpu": list(VARIANTS), "smollm2_135m": PAPER_RUNS[:2], "paper": PAPER_RUNS}[variant]
    assert len(cfg.runs) == len(names)
    assert cfg.out_dir == Path(f"data/outputs/llm/report/{variant}")
    for run, name in zip(cfg.runs, names, strict=True):
        assert run.train == load_cli_config(TrainConfig, _config("train", name)).out_dir
        assert run.compare == load_cli_config(CompareConfig, _config("compare", name)).out_dir
        if name in PAPER_RUNS[2:]:  # the larger models: train and compare only
            assert (run.resume, run.overhead) == (None, None)
            assert not _config("resume", name).exists()
            assert not _config("overhead", name).exists()
            continue
        assert run.resume == load_cli_config(ResumeConfig, _config("resume", name)).out_dir
        overhead = load_cli_config(OverheadConfig, _config("overhead", name))
        assert run.overhead == overhead.out_dir
        assert sorted(cfg.page_cache) == sorted(overhead.page_cache)
    # The vision run: the paper cites the vision keys, so its report config and the smoke one name the run; the partial
    # smollm2_135m report names none.
    if variant == "smollm2_135m":
        assert cfg.vision is None
        return
    name = "smoke_cpu" if variant == "smoke_cpu" else "resnet18_cifar10_sgd"
    assert cfg.vision is not None
    assert cfg.vision.train == load_cli_config(VisionTrainConfig, _vision_config("train", name)).out_dir
    assert cfg.vision.compare == load_cli_config(CompareConfig, _vision_config("compare", name)).out_dir


def test_the_paper_report_lists_the_papers_runs_with_the_primary_model_first() -> None:
    cfg = load_cli_config(ReportConfig, _config("report", "paper"))
    assert [r.train.name for r in cfg.runs] == PAPER_RUNS
    assert [r.stages() for r in cfg.runs[:2]] == [("train", "compare", "resume", "overhead")] * 2
    assert [r.stages() for r in cfg.runs[2:]] == [("train", "compare")] * 2


def test_a_report_config_without_warm_is_refused() -> None:
    raw = _json(_config("report", "smoke_cpu"))
    with pytest.raises(ValidationError, match="must list warm"):
        ReportConfig.model_validate({**raw, "page_cache": ["cold"]})


@pytest.mark.parametrize("readme", ["README.md", "README_JA.md"])
def test_the_readme_key_table_is_generated_from_the_spec(readme: str) -> None:
    text = (REPO / "scripts" / "llm" / readme).read_text(encoding="utf-8")
    block = text.split("<!-- report-keys -->\n")[1].split("<!-- /report-keys -->")[0]
    expected = key_table_markdown()
    assert block == expected, (
        f"scripts/llm/{readme}: the key table differs from report_spec.json; replace the block between the "
        "report-keys markers with the output of: uv run python -c 'from jabara_experiments.llm.report import "
        'key_table_markdown; print(key_table_markdown(), end="")\''
    )


def test_the_readmes_and_the_definitions_say_what_one_process_measures() -> None:
    """Each timed pass follows an untimed pass of the same work in its process: the docs and the emitted definitions
    must not describe the seconds as a first save, nor as later passes of one process."""
    english = (REPO / "scripts" / "llm" / "README.md").read_text(encoding="utf-8")
    japanese = (REPO / "scripts" / "llm" / "README_JA.md").read_text(encoding="utf-8")
    spec = {k.key: k.definition for k in load_spec().keys}
    claim = "a process that has just done one untimed pass of the same work, not the first save of a fresh process"
    assert claim in english
    assert claim in spec["setup-candidates-per-process"]
    assert "同じ処理を計測せずに一回行った直後のプロセス" in japanese
    assert "新しいプロセスの最初の保存ではない" in japanese
    assert "each from a process of its own" in spec["setup-repeats"]
    assert "first timed decode after an encode" not in english
    assert "エンコード直後の最初の計測デコード" not in japanese
