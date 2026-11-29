"""Every number the paper prints, computed from the result files of the runs a report config lists.

`report_spec.json` is the paper's specification of its numbers (NUMBERS-NEEDED.md of the paper, amended by the
lead's decisions) as data: each key with its scope, unit, format and definition, and the two tables with their rows
and columns. `run_report` validates every result file (`load_runs`), computes every key and cell exactly (integers
and `Fraction`s of the recorded floats), formats each value once (`format_value`), and writes:

- `generated/numbers.tex`: `\\jbrset{<key>}{<value>}` for every key the paper cites (`in_paper`);
  `generated/numbers-ja.tex` the paper keys whose value is an English phrase, and setup-allocator, in Japanese;
  `generated/numbers-extra.tex` the same as numbers.tex for every other key; `generated/table-lossless.tex` and
  `generated/table-lossy.tex` the body rows of the two tables.
- `numbers.json`: every key and cell with its value, unit, format, definition, and provenance (the result files and
  fields it is computed from and the formula), and every result file read with its SHA-256.
- `summary.md`: the same for a human.
- `site/data/`: every `BenchReport` of every language-model `compare.json`, unchanged, and a `manifest.json` that
  labels them measured, in the format the results page under `web/` reads.

A report config may also name one vision run (`ReportConfig.vision`: its train and compare directories). Its result
files go through the same checks as every other result, and its comparison conditions must equal those of the
language-model runs, but it enters no language-model table and no pooled language-model key: only the `vision-*`
keys read it.

The report refuses (`ReportRefused`) before it writes anything when a result file is missing, failed, does not
validate, is stale, was measured on a dirty tree, or disagrees with the others, and then removes `out_dir`. A report
that succeeds replaces `out_dir` as a whole, so `out_dir` never holds a file of another report.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Any, Literal, Protocol, TypeVar

from pydantic import BaseModel, Field, ValidationError, field_validator

from jabara.bench import BenchRow
from jabara_experiments.common.config import Frozen
from jabara_experiments.common.environment import REPO
from jabara_experiments.common.results import RunResult, StaleResultError, read_result, sha256_file
from jabara_experiments.llm import compare, overhead, resume
from jabara_experiments.llm.compare import QUANTIZERS, CompareConfig, CompareResult, SectionName
from jabara_experiments.llm.overhead import OverheadConfig, OverheadResult, PageCache
from jabara_experiments.llm.resume import LossDiff, ResumeConfig, ResumeResult
from jabara_experiments.llm.train import TrainConfig, TrainResult
from jabara_experiments.vision.train import VisionTrainConfig, VisionTrainResult

logger = logging.getLogger(__name__)

SPEC_FILE = Path(__file__).with_name("report_spec.json")
EXTEND_README = "examples/extend/README.md"
NO_BASE = ("zstd/1", "bytegroup-zstd/1", "zipnn/1")
LOSSY_ROLES = {"adamw": ["adam_m", "adam_v"], "muon": ["adam_m", "adam_v", "momentum"]}
OPTIMIZER_NAMES = {"adamw": "AdamW", "muon": "Muon"}
DTYPE_NAMES = {"float32": "FP32", "float16": "FP16", "bfloat16": "BF16", "float64": "FP64"}
# How setup-dtypes names the tensors of each role; roles with one phrase share it.
ROLE_PHRASES = {
    "weight": "weights",
    "adam_m": "Adam moments",
    "adam_v": "Adam moments",
    "adam_vmax": "AMSGrad maxima",
    "momentum": "momentum buffers",
    "muon_momentum": "Muon momentum buffers",
    "step": "step counters",
    "other": "other optimizer state",
}
# The same phrases in Japanese, for numbers-ja.tex.
ROLE_PHRASES_JA = {
    "weight": "重み",
    "adam_m": "Adam モーメント",
    "adam_v": "Adam モーメント",
    "adam_vmax": "AMSGrad の最大値",
    "momentum": "モーメンタムバッファ",
    "muon_momentum": "Muon のモーメンタムバッファ",
    "step": "ステップカウンタ",
    "other": "その他のオプティマイザ状態",
}
SECTION_TITLES = {
    "lossless": "lossless codecs",
    "quant8": "8-bit quantizers",
    "delta_prev": "delta codecs against the previous checkpoint",
    "delta_first": "delta codecs against the first checkpoint",
}
NUMBERS_TEX = "numbers.tex"
JA_TEX = "numbers-ja.tex"
# Significant digits of a Fraction turned into a Decimal before it is rounded: far more than any format keeps.
PRECISION = 80
EXTRA_TEX = "numbers-extra.tex"

Optimizer = Literal["adamw", "muon"]
Format = Literal["text", "count", "decimal1", "integer", "sci2", "loss", "yesno"]
Scope = Literal["global", "pooled", "run", "vision"]
Pipeline = Literal["llm", "vision"]
Measure = Literal["size", "encode_mb_per_s", "decode_mb_per_s", "max_abs_err"]
Machine = Literal["comparison", "overhead"]
Stage = Literal["train", "compare", "resume", "overhead"]


class ReportRefused(RuntimeError):
    """A result file is missing, failed, does not validate, is stale, was measured on a dirty tree, or disagrees with
    the others. The message names each file and why."""


# --- the specification -------------------------------------------------------------------------------------------


class KeySpec(Frozen):
    """One inline key. `scope`: `global` (the measurement conditions, the config, the repository), `pooled` (over
    every language-model run, or every run of one model), `run` (the AdamW run of the primary model, and with `-muon`
    the Muon run), `vision` (the vision run of the report config alone, mirroring a pooled key; not emitted when the
    config names no vision run). `optimizers` lists the runs a `run` key exists for; `page_cache` names the state a key
    needs the report config to declare; `per_model: false` keeps a pooled key from getting per-model copies. `machine`
    names the machine whose speed the value measures or which it describes: the one of the comparisons or the one of
    the overhead stage."""

    key: str
    scope: Scope
    in_paper: bool
    unit: str
    format: Format
    definition: str
    per_model: bool = True
    optimizers: tuple[Optimizer, ...] = ("adamw", "muon")
    page_cache: PageCache | None = None
    machine: Machine | None = None


class RowSpec(Frozen):
    candidate: str
    section: SectionName


class ColumnSpec(Frozen):
    label: str
    measure: Measure
    role: str | None
    unit: str
    format: Format


class TableSpec(Frozen):
    name: str
    definition: str
    rows: list[RowSpec]
    columns: list[ColumnSpec]


class ReportSpec(Frozen):
    source: str
    conventions: list[str]
    keys: list[KeySpec]
    tables: list[TableSpec]


def load_spec(path: Path = SPEC_FILE) -> ReportSpec:
    """The specification, checked against the functions that compute it: every key has one, of its scope."""
    spec = ReportSpec.model_validate_json(path.read_bytes())
    keys = [k.key for k in spec.keys]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path}: duplicate keys")
    computed = {
        **{k: "global" for k in GLOBAL},
        **{k: "pooled" for k in POOLED},
        **{k: "run" for k in RUN},
        **{k: "vision" for k in VISION},
    }
    declared = {k.key: k.scope for k in spec.keys}
    if computed != declared:
        diff = sorted(set(computed.items()) ^ set(declared.items()))
        raise ValueError(f"{path}: keys and scopes differ from the ones report.py computes: {diff}")
    return spec


# --- exact values and the one formatter ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Diverged:
    """A lossy resume whose loss turned NaN or infinite at `step`; `before` is the largest difference over the steps
    before it, `None` when it diverged at its first step."""

    step: int
    before: Fraction | None


Exact = Fraction | float | str | bool | Diverged


@dataclass(frozen=True)
class Value:
    """An unrounded value, the formula it follows, and the result file fields it is computed from."""

    exact: Exact
    formula: str
    fields: tuple[str, ...]


def _decimal(x: Fraction | float) -> Decimal:
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError(f"not a finite number: {x}")
        return Decimal(x)
    if isinstance(x, int):
        return Decimal(x)
    with localcontext() as ctx:
        ctx.prec = PRECISION
        return Decimal(x.numerator) / Decimal(x.denominator)


def _number(x: Exact) -> Fraction | float:
    if isinstance(x, bool) or not isinstance(x, (Fraction, int, float)):
        raise TypeError(f"expected a number, got {x!r}")
    return x


def latex_text(s: str) -> str:
    """`s` with the characters LaTeX treats specially escaped, so it typesets as written."""
    special = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(special.get(c, c) for c in s)


def _sci2(x: Fraction | float) -> str:
    d = _decimal(x)
    if d == 0:
        return "0"
    exponent = d.adjusted()
    with localcontext() as ctx:
        ctx.prec = PRECISION  # scaleb rounds to the context's precision; this keeps it exact
        mantissa = d.scaleb(-exponent).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    if abs(mantissa) >= 10:  # 9.96e-5 rounds to 10.0e-5, which is 1.0e-4
        mantissa, exponent = Decimal("1.0") * (1 if mantissa > 0 else -1), exponent + 1
    return f"${mantissa}{{\\times}}10^{{{exponent}}}$"


def _round_two_significant(d: Decimal) -> Decimal:
    """`d` rounded half up to two significant digits."""
    with localcontext() as ctx:
        ctx.prec = PRECISION
        q = d.quantize(Decimal(1).scaleb(d.adjusted() - 1), rounding=ROUND_HALF_UP)
        if q.adjusted() > d.adjusted():  # 0.00995 rounds to 0.0100, which is 0.010
            q = q.quantize(Decimal(1).scaleb(q.adjusted() - 1), rounding=ROUND_HALF_UP)
    return q


def _two_significant(d: Decimal) -> str:
    """`d` rounded half up to two significant digits, in positional notation: 0.043, 0.0072, 0.010."""
    return format(_round_two_significant(d), "f")


def _loss(x: Fraction | float) -> str:
    """A loss difference to two significant digits, positional from 1 up (59, 1.2, 12,000) and `_sci2` below 1. The
    rounded value picks the form, so 0.999 prints as 1.0 and 9.95 as 10."""
    d = _decimal(x)
    if d == 0:
        return "0"
    q = _round_two_significant(d)
    return format(q, ",f") if q.adjusted() >= 0 else _sci2(x)


def _rounded(d: Decimal, fmt: Literal["decimal1", "integer"]) -> Decimal:
    return d.quantize(Decimal("0.1") if fmt == "decimal1" else Decimal(1), rounding=ROUND_HALF_UP)


def two_significant_digits(x: Exact, fmt: Format) -> bool:
    """Whether `format_value` prints `x` with two significant digits instead of `fmt`: `x` is not zero, and `fmt`
    (`decimal1` or `integer`) would print it as zero."""
    if fmt not in ("decimal1", "integer") or not isinstance(x, (Fraction, int, float)) or isinstance(x, bool):
        return False
    d = _decimal(x)
    return d != 0 and _rounded(d, fmt) == 0


def format_value(x: Exact, fmt: Format) -> str:
    """The one place a value is rounded: `decimal1` to one decimal place, `integer` to a whole number, both half up,
    `sci2` to two significant digits as `$3.1{\\times}10^{-4}$` (exactly zero is `0`), `loss` the same below 1 and in
    positional notation from 1 up (59, 1.2, 12,000), `count` exactly; `integer`, `count`
    and `loss` from 1 up with thousands separators (the paper's checker reads only key names, `&` and `\\\\`). A value that is not
    zero but that `decimal1` or `integer` would print as zero is printed with two significant digits instead
    (`two_significant_digits`), such as 0.043; exactly zero prints as `0.0` and `0`. `loss` for a
    divergence is 'diverged at step N' and the largest difference before it. `text` is escaped for LaTeX. Raises
    `ValueError` for NaN or infinity and `TypeError` for a value the format does not take."""
    if fmt == "text":
        if not isinstance(x, str):
            raise TypeError(f"text: expected a string, got {x!r}")
        return latex_text(x)
    if fmt == "yesno":
        if not isinstance(x, bool):
            raise TypeError(f"yesno: expected a bool, got {x!r}")
        return "yes" if x else "no"
    if fmt == "count":
        if isinstance(x, bool) or not isinstance(x, int):
            raise TypeError(f"count: expected an integer, got {x!r}")
        return f"{x:,}"
    if fmt == "loss" and isinstance(x, Diverged):
        if x.before is None:
            return f"diverged at step {x.step}"
        return f"diverged at step {x.step}, after differing by at most {_loss(x.before)}"
    number = _number(x)
    if fmt in ("decimal1", "integer"):
        d = _decimal(number)
        if two_significant_digits(number, fmt):
            return _two_significant(d)
        rounded = _rounded(d, "decimal1" if fmt == "decimal1" else "integer")
        return str(rounded) if fmt == "decimal1" else f"{int(rounded):,}"
    return _loss(number) if fmt == "loss" else _sci2(number)


@dataclass(frozen=True)
class Words:
    """How the text keys put their parts into words in one language. Model names, optimizer names, dtype names and
    CPU models stay as they are in every language."""

    join: Callable[[list[str]], str]
    model: str
    random_init: str
    roles: dict[str, str]
    dtype: Callable[[str, str], str]
    cpu: str
    allocator: dict[str, str]
    removed: str


def _join(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _ja(*pieces: str) -> str:
    """`pieces` joined as Japanese text is written: a space between a Latin letter or digit and a Japanese character,
    none between two Japanese characters."""
    out = pieces[0]
    for piece in pieces[1:]:
        latin = out[-1].isascii() and out[-1].isalnum(), piece[0].isascii() and piece[0].isalnum()
        out += (" " if latin[0] != latin[1] else "") + piece
    return out


def _join_ja(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else _ja("、".join(parts[:-1]), "と", parts[-1])


ENGLISH = Words(
    join=_join,
    model="{name} ({millions}M parameters{init})",
    random_init=", random init",
    roles=ROLE_PHRASES,
    dtype=lambda dtypes, role: f"{dtypes} {role}",
    cpu="{model} ({count} logical CPUs)",
    allocator={
        "glibc": "glibc {version} malloc, default settings",
        "macOS": "macOS {version} system allocator, default settings",
        "unknown": "the allocator of an unknown C library",
    },
    removed=" ({names} removed from the environment)",
)
JAPANESE = Words(
    join=_join_ja,
    model="{name}（パラメータ数 {millions}M{init}）",
    random_init="、ランダム初期化",
    roles=ROLE_PHRASES_JA,
    dtype=lambda dtypes, role: _ja(dtypes, "の", role),
    cpu="{model}（論理 CPU {count} 個）",
    allocator={
        "glibc": "glibc {version} の malloc、既定の設定",
        "macOS": "macOS {version} のシステムアロケータ、既定の設定",
        "unknown": "不明な C ライブラリのアロケータ",
    },
    removed="（環境変数 {names} を除去）",
)


# --- the runs ------------------------------------------------------------------------------------------------------


class RunDirs(Frozen):
    """The result directories of one run. A run that lists no `resume` or no `overhead` directory declares that it
    has no such stage; a listed stage must have its result."""

    train: Path = Field(description="Directory of the run's train.json.")
    compare: Path = Field(description="Directory of its compare.json.")
    resume: Path | None = Field(default=None, description="Directory of its resume.json; omit for no resume stage.")
    overhead: Path | None = Field(
        default=None, description="Directory of its overhead.json; omit for no overhead stage."
    )

    def stages(self) -> tuple[Stage, ...]:
        """The stages this run declares, in pipeline order."""
        return tuple(s for s in MODELS if getattr(self, s) is not None)


class VisionDirs(Frozen):
    """The result directories of the vision run: its train and compare stages, the two the vision pipeline has."""

    train: Path = Field(description="Directory of the vision run's train.json.")
    compare: Path = Field(description="Directory of its compare.json.")


class ReportConfig(Frozen):
    runs: list[RunDirs] = Field(
        min_length=1,
        description="The result directories of every training run the paper reports. The first run's model is the "
        "primary model: it needs one AdamW and one Muon run, each with all four stages. Another model needs at most "
        "one run per optimizer, and each of its runs may list only train and compare.",
    )
    vision: VisionDirs | None = Field(
        default=None,
        description="The vision run (train and compare directories), for the vision-* keys only: it enters no "
        "language-model table or pooled key. Omit it for a report without vision keys.",
    )
    quant_resume_codec: str = Field(description="The lossy codec of quant-resume-codec and quant-resume-loss-diff.")
    page_cache: list[PageCache] = Field(
        min_length=1, description="Page cache states every overhead.json must hold load samples of, no more, no fewer."
    )
    out_dir: Path = Field(description="Directory the report writes.")

    @field_validator("page_cache")
    @classmethod
    def _warm(cls, value: list[PageCache]) -> list[PageCache]:
        if "warm" not in value:
            raise ValueError("must list warm: load-seconds-plain and load-seconds-jabara are the warm page cache")
        return value

    @field_validator("quant_resume_codec")
    @classmethod
    def _a_quantizer(cls, value: str) -> str:
        if value not in QUANTIZERS:
            raise ValueError(f"{value} is not one of {list(QUANTIZERS)}")
        return value


@dataclass(frozen=True)
class Run:
    """The validated results of one training run: the result files of the stages it declares (`resume` and `overhead`
    are `None` for a stage it does not), their paths as the report config gives them (for messages) and relative to
    the report's output directory (`shown`, for the files it writes), their SHA-256, and the committed config file
    each result's config equals (filled in by `load_runs` once the results agree on their commit)."""

    name: str
    paths: dict[Stage, Path]
    shown: dict[Stage, str]
    sha256: dict[Stage, str]
    train: TrainResult
    compare: CompareResult
    resume: ResumeResult | None
    overhead: OverheadResult | None
    configs: dict[Stage, str] | None = None

    def result(self, stage: Stage) -> RunResult:
        result: RunResult = getattr(self, stage)
        return result

    @property
    def resumed(self) -> ResumeResult:
        """The resume result, for a key that `compute_keys` computes only for runs that have one."""
        assert self.resume is not None
        return self.resume

    @property
    def measured(self) -> OverheadResult:
        """The overhead result, for a key that `compute_keys` computes only for runs that have one."""
        assert self.overhead is not None
        return self.overhead

    @property
    def optimizer(self) -> Optimizer:
        return self.train.config.optimizer

    @property
    def model(self) -> str:
        """What tells two models apart: the model, its revision, and the random init."""
        cfg = self.train.config
        return json.dumps([cfg.model, cfg.revision, cfg.random_init], sort_keys=True)

    @property
    def model_name(self) -> str:
        return self.train.config.model.rstrip("/").rsplit("/", 1)[-1]

    @property
    def model_slug(self) -> str:
        return re.sub(r"[^a-z0-9]+", "-", self.model_name.lower()).strip("-")


class Compared(Protocol):
    """What the keys and cells that read a `compare.json` need of a run: a language-model `Run` or the `VisionRun`."""

    @property
    def name(self) -> str: ...

    @property
    def paths(self) -> dict[Stage, Path]: ...

    @property
    def shown(self) -> dict[Stage, str]: ...

    @property
    def compare(self) -> CompareResult: ...

    def result(self, stage: Stage) -> RunResult: ...


@dataclass(frozen=True)
class VisionRun:
    """The validated results of the vision run, as `Run` holds those of a training run, with `train` and `compare`
    only."""

    name: str
    paths: dict[Stage, Path]
    shown: dict[Stage, str]
    sha256: dict[Stage, str]
    train: VisionTrainResult
    compare: CompareResult
    configs: dict[Stage, str] | None = None

    def result(self, stage: Stage) -> RunResult:
        result: RunResult = getattr(self, stage)
        return result


@dataclass(frozen=True)
class Loaded:
    """Every run of a report config, validated: the language-model runs in the order the config lists them, and the
    vision run when it names one."""

    runs: list[Run]
    vision: VisionRun | None = None


def _compare_failures(result: CompareResult) -> list[str]:
    return [b for ckpt in result.checkpoints for b in compare.failures(ckpt)]


FAILURES: dict[Stage, Callable[[Any], list[str]]] = {
    "compare": _compare_failures,
    "resume": resume.failures,
    "overhead": overhead.failures,
}
MODELS: dict[Stage, type[RunResult]] = {
    "train": TrainResult,
    "compare": CompareResult,
    "resume": ResumeResult,
    "overhead": OverheadResult,
}
STAGE_CONFIGS: dict[Stage, type[BaseModel]] = {
    "train": TrainConfig,
    "compare": CompareConfig,
    "resume": ResumeConfig,
    "overhead": OverheadConfig,
}
VISION_CONFIGS: dict[Stage, type[BaseModel]] = {"train": VisionTrainConfig, "compare": CompareConfig}


def _read(
    stage: Stage, directory: Path, problems: list[str], model: type[RunResult] | None = None
) -> RunResult | None:
    """The validated result of `stage` in `directory`, as `model` (the stage's model unless the caller names the
    vision train result); `None`, with a problem, when it is missing, failed, invalid, or stale."""
    model = model or MODELS[stage]
    path, failed = directory / f"{stage}.json", directory / f"{stage}.failed.json"
    if failed.exists():
        problems.append(f"{failed}: the {stage} stage failed; {path.name} must exist and {failed.name} must not")
        return None
    if not path.is_file():
        problems.append(f"{path}: missing")
        return None
    try:
        result = read_result(path, model)
    except ValidationError as e:
        problems.append(f"{path}: does not validate as {model.__name__}: {e.errors()[0]['msg']}")
        return None
    except StaleResultError as e:
        changed = "; ".join(str(e).splitlines()[1:])
        problems.append(f"{path}: stale, a file it covers changed since it was written: {changed}")
        return None
    if stage in FAILURES and (bad := FAILURES[stage](result)):
        problems.append(f"{path}: failed: " + "; ".join(bad))
    if result.environment.git_dirty:
        problems.append(f"{path}: measured on a dirty tree (environment.git_dirty) at {result.environment.git_commit}")
    return result


def _reads_train(stage: Stage, directory: Path, result: RunResult, train_dir: Path, problems: list[str]) -> None:
    """A problem when the result of `stage` read another train.json than the run's."""
    assert isinstance(result, (CompareResult, ResumeResult, OverheadResult))
    train_path = train_dir / "train.json"
    if result.config.train_result.resolve() != train_path.resolve():
        problems.append(f"{directory / f'{stage}.json'}: reads {result.config.train_result}, not {train_path}")


def _chain(run_dirs: RunDirs, results: dict[Stage, RunResult], problems: list[str]) -> None:
    """Each declared stage read this run's train.json, as it is now, and the resume stage ran the configured codecs."""
    for stage in run_dirs.stages()[1:]:
        _reads_train(stage, getattr(run_dirs, stage), results[stage], run_dirs.train, problems)
    if run_dirs.resume is None:
        return
    resumed = results["resume"]
    assert isinstance(resumed, ResumeResult)
    optimizer = resumed.train.config.optimizer
    cfg = resumed.config
    if cfg.lossy_codecs != list(QUANTIZERS) or cfg.lossy_roles != LOSSY_ROLES[optimizer]:
        problems.append(
            f"{run_dirs.resume / 'resume.json'}: lossy_codecs {cfg.lossy_codecs} and lossy_roles {cfg.lossy_roles}; "
            f"the report needs {list(QUANTIZERS)} and {LOSSY_ROLES[optimizer]} for {optimizer}"
        )


def relative_to_output(path: Path, cfg: ReportConfig) -> str:
    """`path` relative to the report's output directory: how the files the report writes name a path, so they hold
    no absolute path."""
    return os.path.relpath(os.path.abspath(path), os.path.abspath(cfg.out_dir))


def _location_problems(cfg: ReportConfig) -> list[str]:
    """A run directory whose path relative to the output directory names the user or the home directory, which
    numbers.json and summary.md would print."""
    private = {getpass.getuser(), Path.home().name}
    problems = []
    directories = [getattr(run_dirs, stage) for run_dirs in cfg.runs for stage in run_dirs.stages()]
    if cfg.vision is not None:
        directories += [cfg.vision.train, cfg.vision.compare]
    for directory in directories:
        shown = relative_to_output(directory, cfg)
        if private & set(Path(shown).parts):
            problems.append(
                f"{directory}: relative to out_dir {cfg.out_dir} it is {shown}, which names your user or home "
                "directory, and numbers.json and summary.md would print it; put the result directories and "
                "out_dir under one directory, such as data/outputs of the repository"
            )
    return problems


def _load_vision(cfg: ReportConfig, problems: list[str]) -> VisionRun | None:
    """The vision run `cfg` names, read as every other run is; `None` when it names none or a file has a problem."""
    dirs = cfg.vision
    if dirs is None:
        return None
    train = _read("train", dirs.train, problems, VisionTrainResult)
    compared = _read("compare", dirs.compare, problems)
    if train is None or compared is None:
        return None
    assert isinstance(train, VisionTrainResult) and isinstance(compared, CompareResult)
    _reads_train("compare", dirs.compare, compared, dirs.train, problems)
    paths: dict[Stage, Path] = {"train": dirs.train / "train.json", "compare": dirs.compare / "compare.json"}
    return VisionRun(
        name=f"vision/{dirs.train.name}",  # a language-model run may have the same directory name, as the smoke runs do
        paths=paths,
        shown={s: relative_to_output(p, cfg) for s, p in paths.items()},
        sha256={s: sha256_file(p) for s, p in paths.items()},
        train=train,
        compare=compared,
    )


def load_runs(cfg: ReportConfig) -> Loaded:
    """Every run of `cfg`, validated. Raises `ReportRefused` naming every file that is missing, failed, does not
    validate, is stale, was measured on a dirty tree, or disagrees with its run or with the run list."""
    problems = _location_problems(cfg)
    runs = []
    for run_dirs in cfg.runs:
        stages = run_dirs.stages()
        results = {stage: _read(stage, getattr(run_dirs, stage), problems) for stage in stages}
        if any(r is None for r in results.values()):
            continue
        done = {stage: r for stage, r in results.items() if r is not None}
        _chain(run_dirs, done, problems)
        paths: dict[Stage, Path] = {s: getattr(run_dirs, s) / f"{s}.json" for s in stages}
        train, compared = done["train"], done["compare"]
        resumed, measured = done.get("resume"), done.get("overhead")
        assert isinstance(train, TrainResult) and isinstance(compared, CompareResult)
        assert resumed is None or isinstance(resumed, ResumeResult)
        assert measured is None or isinstance(measured, OverheadResult)
        runs.append(
            Run(
                name=run_dirs.train.name,
                paths=paths,
                shown={s: relative_to_output(p, cfg) for s, p in paths.items()},
                sha256={s: sha256_file(p) for s, p in paths.items()},
                train=train,
                compare=compared,
                resume=resumed,
                overhead=measured,
            )
        )
    vision = _load_vision(cfg, problems)
    if not problems:
        problems += _run_list_problems(cfg, runs)
    if not problems:
        problems += _commit_problems(runs, vision)
    if not problems:
        runs, vision = _with_configs(runs, vision, problems)
    if problems:
        raise ReportRefused("the report refuses to write anything:\n" + "\n".join(f"- {p}" for p in problems))
    return Loaded(runs, vision)


def _run_list_problems(cfg: ReportConfig, runs: list[Run]) -> list[str]:
    problems = []
    names = [r.name for r in runs]
    if len(set(names)) != len(names):
        problems.append(f"report config: two runs share a train directory name: {names}")
    primary = runs[0].model
    for model, of_model in _by_model(runs).items():
        optimizers = sorted(r.optimizer for r in of_model)
        paths = [str(r.paths["train"]) for r in of_model]
        if model == primary and optimizers != ["adamw", "muon"]:
            problems.append(
                f"report config: model {model} has runs {paths} with optimizers {optimizers}; the primary model (the "
                "first run's) needs one adamw run and one muon run"
            )
        elif len(set(optimizers)) != len(optimizers):
            problems.append(
                f"report config: model {model} has runs {paths} with optimizers {optimizers}; a model needs at most "
                "one run per optimizer"
            )
        if model == primary:
            problems += [
                f"report config: the run {r.paths['train']} of the primary model lists no {stage} directory; the "
                "primary model's runs need all four stages"
                for r in of_model
                for stage in ("resume", "overhead")
                if stage not in r.paths
            ]
    slugs = {r.model_slug: r.model for r in runs}
    if len(slugs) != len(_by_model(runs)):
        problems.append(f"report config: two models share a name: {sorted(slugs)}")
    for r in (r for r in runs if r.overhead is not None):
        states = sorted({s.page_cache for s in r.measured.loads})
        if states != sorted(cfg.page_cache):
            problems.append(
                f"{r.paths['overhead']}: load samples in the page cache states {states}; the report config declares "
                f"{sorted(cfg.page_cache)}"
            )
    return problems


def _commit_problems(runs: list[Run], vision: VisionRun | None) -> list[str]:
    """Every result of every run, the vision run's included, records one commit, which the repository has: the commit
    the report cites, and the commit whose extension table it reads."""
    by_commit: dict[str, list[str]] = {}
    everyone: list[Run | VisionRun] = [*runs, *([vision] if vision else [])]
    for r in everyone:
        for stage in r.paths:
            by_commit.setdefault(r.result(stage).environment.git_commit, []).append(str(r.paths[stage]))
    if len(by_commit) > 1:
        detail = "; ".join(f"{commit} in {', '.join(paths)}" for commit, paths in by_commit.items())
        message = (
            f"the results come from {len(by_commit)} commits: {detail}. A report reads the results of one commit, "
            "each measured on a clean tree. A stage whose result file exists does not run again at a newer commit "
            "(the commit is not part of its run key), so run every stage of every run at one commit into empty "
            "output directories, then run the report again"
        )
        return [message]
    (commit,) = by_commit
    if _git("cat-file", "-e", f"{commit}^{{commit}}") is None:
        message = (
            f"{REPO}: the repository has no commit {commit}, the commit of every result; fetch it, or run the report "
            "in the clone that ran the stages"
        )
        return [message]
    return []


def config_dir(stage: Stage, pipeline: Pipeline = "llm") -> str:
    script = "vision_train" if (pipeline, stage) == ("vision", "train") else stage
    return f"config/{pipeline}/{stage}/run_{script}/"


def committed_configs(stage: Stage, commit: str, pipeline: Pipeline = "llm") -> dict[str, BaseModel | str]:
    """Every config file of `stage` of `pipeline` committed at `commit`, by its path in the repository, validated as
    the stage's script validates it (environment variables in `work_dir` expanded here), or the reason it does not
    validate."""
    models = STAGE_CONFIGS if pipeline == "llm" else VISION_CONFIGS
    out: dict[str, BaseModel | str] = {}
    for path in (_git("ls-tree", "--name-only", commit, config_dir(stage, pipeline)) or b"").decode().splitlines():
        try:
            out[path] = models[stage].model_validate(json.loads(committed_file(commit, path)))
        except ValidationError as e:
            out[path] = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
        except ValueError as e:  # not JSON
            out[path] = str(e)
    return out


def _matched_configs(
    r: Compared,
    commit: str,
    committed: dict[Stage, dict[str, BaseModel | str]],
    pipeline: Pipeline,
    problems: list[str],
) -> dict[Stage, str]:
    """The committed config file each result of `r` equals; a problem for each result whose config equals none: the
    paper's numbers must be reproducible from committed configs."""
    matched: dict[Stage, str] = {}
    for stage in r.paths:
        result = r.result(stage)
        assert isinstance(result, (TrainResult, VisionTrainResult, CompareResult, ResumeResult, OverheadResult))
        recorded = result.config.model_dump(mode="json")
        files = {p: c.model_dump(mode="json") for p, c in committed[stage].items() if isinstance(c, BaseModel)}
        same = sorted(p for p, c in files.items() if c == recorded)
        if same:
            matched[stage] = same[0]
            continue
        message = f"{r.paths[stage]}: run {r.name}: its {stage} config matches no config committed at {commit} in "
        message += config_dir(stage, pipeline)
        if files:
            closest = min(files, key=lambda p: (len(_differing(recorded, files[p])), p))
            diffs = ", ".join(
                f"{f} (recorded {json.dumps(recorded[f])}, committed {json.dumps(files[closest][f])})"
                for f in _differing(recorded, files[closest])
            )
            message += f"; the closest, {closest}, differs in {diffs}"
        invalid = [f"{p} ({c})" for p, c in committed[stage].items() if isinstance(c, str)]
        if invalid:
            message += f"; these do not validate here: {', '.join(invalid)}"
        problems.append(
            message + ". The paper's numbers must be reproducible from committed configs: commit the config the "
            "run used, or run the stage again with a committed config and no command-line overrides"
        )
    return matched


def _with_configs(
    runs: list[Run], vision: VisionRun | None, problems: list[str]
) -> tuple[list[Run], VisionRun | None]:
    """`runs` and `vision` with the committed config file each result's config equals, read at the commit the
    results record (not at the checkout's commit): the paper's numbers must be reproducible from committed configs."""
    commit = measured_commit(runs)
    committed = {stage: committed_configs(stage, commit) for stage in MODELS}
    out = [replace(r, configs=_matched_configs(r, commit, committed, "llm", problems)) for r in runs]
    if vision is None:
        return out, None
    committed_vision = {stage: committed_configs(stage, commit, "vision") for stage in VISION_CONFIGS}
    matched = _matched_configs(vision, commit, committed_vision, "vision", problems)
    return out, replace(vision, configs=matched)


def _differing(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    return [f for f in a if a[f] != b.get(f)]


def measured_commit(runs: Sequence[Run]) -> str:
    """The commit of every result, which `load_runs` checked is one."""
    return runs[0].train.environment.git_commit


def _git(*args: str) -> bytes | None:
    """The output of `git *args` in the repository, `None` when git fails."""
    done = subprocess.run(["git", *args], cwd=REPO, capture_output=True, check=False)
    return done.stdout if done.returncode == 0 else None


def committed_file(commit: str, path: str) -> bytes:
    """The bytes of `path` (relative to the repository root) at `commit`."""
    content = _git("show", f"{commit}:{path}")
    if content is None:
        raise ReportRefused(f"{REPO}: commit {commit} has no file {path}")
    return content


def _by_model(runs: Sequence[Run]) -> dict[str, list[Run]]:
    out: dict[str, list[Run]] = {}
    for r in runs:
        out.setdefault(r.model, []).append(r)
    return out


# --- what the keys and cells are computed from ---------------------------------------------------------------------


@dataclass(frozen=True)
class Context:
    """What a global key reads: the runs, the report config, and the vision run when the config names one (which
    only the keys of the measurement conditions and the commit read)."""

    runs: list[Run]
    config: ReportConfig
    vision: VisionRun | None = None

    @property
    def compared(self) -> list[Compared]:
        """Every run with a compare.json, the vision run last: the comparisons that share one set of conditions."""
        return [*self.runs, *([self.vision] if self.vision else [])]


T = TypeVar("T")


def one(values: Iterable[tuple[T, str]], what: str) -> T:
    """The value every `(value, source)` pair has; `ReportRefused` naming each source and its value when they
    differ."""
    pairs = list(values)
    distinct = {repr(v) for v, _ in pairs}
    if len(distinct) != 1:
        seen: dict[str, list[str]] = {}
        for v, source in pairs:
            seen.setdefault(repr(v), []).append(source)
        detail = "; ".join(f"{v} in {', '.join(sorted(set(s)))}" for v, s in seen.items())
        raise ReportRefused(f"{what} differ across the results, so they cannot be pooled: {detail}")
    return pairs[0][0]


def _rows(runs: Sequence[Compared], section: str, candidate: str, role: str | None = None) -> list[BenchRow]:
    rows = [
        row
        for run in runs
        for ckpt in run.compare.checkpoints
        for s in ckpt.sections
        if s.name == section
        for row in s.report.rows
        if row.candidate == candidate and (role is None or row.role == role)
    ]
    if not rows:
        files = ", ".join(str(r.paths["compare"]) for r in runs)
        raise ReportRefused(f"{files}: no {section} row of {candidate}{f' role {role}' if role else ''}")
    return rows


def _row_fields(
    runs: Sequence[Compared], section: str, candidate: str, role: str | None, names: str
) -> tuple[str, ...]:
    where = f"candidate={candidate}" + (f",role={role}" if role else "")
    return tuple(
        f"{r.shown['compare']}: checkpoints[*].sections[name={section}].report.rows[{where}].{names}" for r in runs
    )


def _size(rows: Sequence[BenchRow]) -> Fraction:
    return Fraction(100 * sum(r.stored_bytes for r in rows), sum(r.raw_bytes for r in rows))


def _seconds(row: BenchRow, kind: Literal["encode", "decode"]) -> float | None:
    """The best of the row's timed passes: `encode_seconds` (or `decode_seconds`), which `BenchRow` checks is the
    smallest of `encode_seconds_all`."""
    return row.encode_seconds if kind == "encode" else row.decode_seconds


def _mb_per_s(rows: Sequence[BenchRow], kind: Literal["encode", "decode"], what: str) -> Fraction:
    seconds = [_seconds(r, kind) for r in rows]
    if any(s is None for s in seconds):
        raise ReportRefused(f"{what}: a row has no {kind} time (its decode failed)")
    return Fraction(sum(r.raw_bytes for r in rows)) / sum(Fraction(s) for s in seconds if s is not None) / 10**6


def cell(runs: Sequence[Compared], row: RowSpec, column: ColumnSpec) -> Value:
    """One table cell over every checkpoint of `runs`."""
    rows = _rows(runs, row.section, row.candidate, column.role)
    what = f"table cell {row.candidate} / {column.label}"
    if row.section.startswith("delta") and any(r.fallback_tensors for r in rows):
        raise ReportRefused(
            f"{what}: a delta row coded {sum(r.fallback_tensors for r in rows)} tensors without a base"
        )
    scope = f"role {column.role}" if column.role else "every role"
    if column.measure == "size":
        fields = _row_fields(runs, row.section, row.candidate, column.role, "{stored_bytes,raw_bytes}")
        return Value(_size(rows), f"100 * sum(stored_bytes) / sum(raw_bytes), {scope}", fields)
    if column.measure == "max_abs_err":
        errors = [r.max_abs_err for r in rows]
        if any(e is None for e in errors):
            raise ReportRefused(f"{what}: a row has no max_abs_err (its decode failed)")
        fields = _row_fields(runs, row.section, row.candidate, column.role, "max_abs_err")
        return Value(max(Fraction(e) for e in errors if e is not None), f"max(max_abs_err), {scope}", fields)
    kind: Literal["encode", "decode"] = "encode" if column.measure == "encode_mb_per_s" else "decode"
    fields = _row_fields(runs, row.section, row.candidate, column.role, f"{{raw_bytes,{kind}_seconds}}")
    formula = f"sum(raw_bytes) / sum({kind}_seconds) / 1e6, {scope}; {kind}_seconds is the best of the repeats"
    return Value(_mb_per_s(rows, kind, what), formula, fields)


# Pooled keys: over every run, or every run of one model.


def _models_text(runs: list[Run], words: Words = ENGLISH) -> Value:
    parts = []
    for of_model in _by_model(runs).values():
        params = one(((r.train.parameters, str(r.paths["train"])) for r in of_model), "parameters of one model")
        millions = format_value(Fraction(params, 10**6), "decimal1")
        init = words.random_init if of_model[0].train.config.random_init is not None else ""
        parts.append(words.model.format(name=of_model[0].model_name, millions=millions, init=init))
    fields = tuple(f"{r.shown['train']}: config.model, config.random_init, parameters" for r in runs)
    return Value(words.join(parts), "model name (parameters / 1e6)", fields)


def _optimizers_text(runs: list[Run], words: Words = ENGLISH) -> Value:
    names = list(dict.fromkeys(OPTIMIZER_NAMES[r.optimizer] for r in runs))
    fields = tuple(f"{r.shown['train']}: config.optimizer" for r in runs)
    return Value(words.join(names), "TrainConfig.optimizer", fields)


def _dtypes_text(runs: list[Run], words: Words = ENGLISH) -> Value:
    phrases: dict[str, set[str]] = {}
    for r in runs:
        for ckpt in r.compare.checkpoints:
            for role, dtypes in ckpt.dtypes.items():
                if role not in words.roles:
                    raise ReportRefused(f"{r.paths['compare']}: role {role} has no phrase in ROLE_PHRASES")
                phrases.setdefault(words.roles[role], set()).update(dtypes)
    order = list(dict.fromkeys(words.roles.values()))
    parts = [
        words.dtype("/".join(sorted(DTYPE_NAMES.get(d, d.upper()) for d in phrases[p])), p)
        for p in order
        if p in phrases
    ]
    fields = tuple(f"{r.shown['compare']}: checkpoints[*].dtypes" for r in runs)
    return Value(words.join(parts), "dtypes per role, as stored", fields)


def _raw_gb(runs: list[Run]) -> Value:
    for r in runs:
        for ckpt in r.compare.checkpoints:
            (section,) = (s for s in ckpt.sections if s.name == "lossless")
            for role in {row.role for row in section.report.rows}:
                one(
                    ((row.raw_bytes, row.candidate) for row in section.report.rows if row.role == role),
                    f"{r.paths['compare']} step {ckpt.step} role {role}: raw_bytes of the lossless candidates",
                )
    rows = _rows(runs, "lossless", "zstd/1")
    fields = _row_fields(runs, "lossless", "zstd/1", None, "raw_bytes")
    return Value(Fraction(sum(r.raw_bytes for r in rows), 10**9), "sum(raw_bytes) / 1e9", fields)


def _best_codec(runs: Sequence[Compared]) -> str:
    sizes = {c: _size(_rows(runs, "lossless", c)) for c in NO_BASE}
    best = min(sizes.values())
    winners = [c for c, s in sizes.items() if s == best]
    if len(winners) != 1:
        raise ReportRefused(f"ratio-whole-best-codec: {winners} tie at {float(best)}%")
    return winners[0]


def _best_codec_value(runs: Sequence[Compared]) -> Value:
    fields = sum((_row_fields(runs, "lossless", c, None, "{stored_bytes,raw_bytes}") for c in NO_BASE), ())
    return Value(_best_codec(runs), f"argmin over {list(NO_BASE)} of sum(stored_bytes) / sum(raw_bytes)", fields)


def _whole(runs: Sequence[Compared], candidate: str | None) -> Value:
    codec = candidate or _best_codec(runs)
    return cell(runs, RowSpec(candidate=codec, section="lossless"), _ALL_SIZE)


_ALL_SIZE = ColumnSpec(label="all %", measure="size", role=None, unit="% of raw", format="decimal1")


def _delta_interval(runs: list[Run]) -> Value:
    intervals = [
        (ckpt.step - s.base_step, f"{r.paths['compare']} step {ckpt.step}")
        for r in runs
        for ckpt in r.compare.checkpoints
        for s in ckpt.sections
        if s.name == "delta_prev" and s.base_step is not None
    ]
    if not intervals:
        raise ReportRefused(f"{', '.join(str(r.paths['compare']) for r in runs)}: no delta_prev section")
    fields = tuple(f"{r.shown['compare']}: checkpoints[*].{{step,sections[name=delta_prev].base_step}}" for r in runs)
    return Value(one(intervals, "delta intervals"), "step - base_step", fields)


def _weight_delta(runs: list[Run]) -> Value:
    column = ColumnSpec(label="weight %", measure="size", role="weight", unit="% of raw", format="decimal1")
    return cell(runs, RowSpec(candidate="xor-delta/1", section="delta_prev"), column)


def _archive_sum(runs: list[Run], field: Literal["identical", "tensors"]) -> Value:
    total = sum(getattr(a, field) for r in runs for ckpt in r.compare.checkpoints for a in ckpt.archive_checks)
    fields = tuple(f"{r.shown['compare']}: checkpoints[*].archive_checks[*].{field}" for r in runs)
    return Value(total, f"sum({field})", fields)


def _num_checkpoints(runs: Sequence[Compared]) -> Value:
    return Value(
        sum(len(r.compare.checkpoints) for r in runs),
        "sum(len(checkpoints))",
        tuple(f"{r.shown['compare']}: checkpoints" for r in runs),
    )


# The pooled keys that read nothing but compare.json, so they are also computed for the vision run alone.
COMPARED: dict[str, Callable[[Sequence[Compared]], Value]] = {
    "setup-num-checkpoints": _num_checkpoints,
    "ratio-whole-best-codec": _best_codec_value,
    "ratio-whole-best": partial(_whole, candidate=None),
    "ratio-whole-zstd": partial(_whole, candidate="zstd/1"),
}

POOLED: dict[str, Callable[[list[Run]], Value]] = {
    "setup-models": _models_text,
    "setup-optimizers": _optimizers_text,
    "setup-num-runs": lambda runs: Value(len(runs), "number of runs", ("report config: runs",)),
    "setup-num-checkpoints": COMPARED["setup-num-checkpoints"],
    "setup-dtypes": _dtypes_text,
    "setup-raw-gb": _raw_gb,
    "ratio-whole-best-codec": COMPARED["ratio-whole-best-codec"],
    "ratio-whole-best": COMPARED["ratio-whole-best"],
    "ratio-whole-zstd": COMPARED["ratio-whole-zstd"],
    "delta-interval": _delta_interval,
    "ratio-weight-delta": _weight_delta,
    "exact-tensors": partial(_archive_sum, field="identical"),
    "total-tensors": partial(_archive_sum, field="tensors"),
}


# Vision keys: the pooled keys of a comparison, computed over the vision run alone with the same functions, so a
# vision key and its language-model twin cannot differ in definition.
VISION_TWINS = {
    "vision-num-checkpoints": "setup-num-checkpoints",
    "vision-ratio-whole-best-codec": "ratio-whole-best-codec",
    "vision-ratio-whole-best": "ratio-whole-best",
    "vision-ratio-whole-zstd": "ratio-whole-zstd",
}


def _of_vision(twin: str) -> Callable[[VisionRun], Value]:
    def compute(vision: VisionRun) -> Value:
        return COMPARED[twin]([vision])

    return compute


VISION: dict[str, Callable[[VisionRun], Value]] = {key: _of_vision(twin) for key, twin in VISION_TWINS.items()}


# Run keys: one run, the AdamW run of the primary model or its Muon run.


def _diff(run: Run, framework: Literal["hf", "lightning"], name: str) -> LossDiff:
    found = [d for d in getattr(run.resumed, framework).diffs if d.run == name]
    if len(found) != 1:
        raise ReportRefused(f"{run.paths['resume']}: {framework}.diffs has {len(found)} entries for run {name}")
    return found[0]


def _lossless(
    run: Run, framework: Literal["hf", "lightning"], name: str, field: Literal["max_abs", "final_abs"]
) -> Value:
    d = _diff(run, framework, name)
    value = getattr(d, field)
    if value is None:
        raise ReportRefused(
            f"{run.paths['resume']}: {framework} run {name} diverged at step {d.diverged_at_step}; a resume without a "
            "lossy codec must not"
        )
    path = f"{run.shown['resume']}: {framework}.diffs[run={name}].{field}"
    return Value(Fraction(value), f"{field} of run {name} against {d.against}", (path,))


def _baseline(run: Run, field: Literal["max_abs", "final_abs"]) -> Value:
    values = [_lossless(run, fw, "original_b", field) for fw in ("hf", "lightning")]
    return Value(
        max(Fraction(_number(v.exact)) for v in values),
        f"max over hf and lightning of {field} of run original_b",
        sum((v.fields for v in values), ()),
    )


def _lossy(run: Run, codec: str, field: Literal["max_abs", "final_abs"]) -> Value:
    d = _diff(run, "hf", codec)
    path = f"{run.shown['resume']}: hf.diffs[run={codec}]"
    if d.diverged_at_step is not None:
        before = None if d.max_abs_before_divergence is None else Fraction(d.max_abs_before_divergence)
        fields = (f"{path}.diverged_at_step", f"{path}.max_abs_before_divergence")
        return Value(Diverged(d.diverged_at_step, before), "diverged_at_step, max_abs_before_divergence", fields)
    value = getattr(d, field)
    assert value is not None  # LossDiff gives max_abs and final_abs exactly when the run did not diverge
    return Value(Fraction(value), f"{field} of run {codec} against {d.against}", (f"{path}.{field}",))


def _restored(run: Run, framework: Literal["hf", "lightning"], field: Literal["identical", "tensors"]) -> Value:
    found = [r for r in getattr(run.resumed, framework).runs if r.name == "jabara"]
    if len(found) != 1:
        raise ReportRefused(f"{run.paths['resume']}: {framework}.runs has {len(found)} runs named jabara")
    restored = found[0].restored_state
    path = f"{run.shown['resume']}: {framework}.runs[name=jabara].restored_state.{field}"
    return Value(getattr(restored, field), f"restored_state.{field}", (path,))


def _archive_error(run: Run, codec: str, role: str) -> Value:
    (ckpt,) = (c for c in run.resumed.hf.checkpoints if c.arm == codec)
    errors = [a.max_abs_err for a in ckpt.archives if a.role == role]
    if len(errors) != 1 or errors[0] is None:
        raise ReportRefused(f"{run.paths['resume']}: hf checkpoint {codec} records no error for role {role}")
    path = f"{run.shown['resume']}: hf.checkpoints[arm={codec}].archives[role={role}].max_abs_err"
    return Value(Fraction(errors[0]), "max_abs_err the archive recorded", (path,))


def _mean(run: Run, field: str, samples: list[float]) -> Value:
    return Value(
        Fraction(sum(Fraction(s) for s in samples), len(samples)),
        "mean of the samples",
        (f"{run.shown['overhead']}: {field}.samples",),
    )


def _save(run: Run, arm: Literal["plain", "jabara"], durable: bool) -> Value:
    field = "save_durable_seconds" if durable else "save_blocking_seconds"
    return _mean(run, f"{field}.{arm}", getattr(run.measured, field)[arm].samples)


def _load(run: Run, arm: Literal["plain", "jabara"], state: PageCache) -> Value:
    return _mean(run, f"load_seconds.{state}.{arm}", run.measured.load_seconds[state][arm].samples)


def _quant_codec(run: Run, field: Literal["max_abs", "final_abs"], cfg: ReportConfig) -> Value:
    return _lossy(run, cfg.quant_resume_codec, field)


RUN: dict[str, Callable[..., Value]] = {
    "resume-steps": lambda run: Value(
        run.resumed.config.resume_steps, "config.resume_steps", (f"{run.shown['resume']}: config.resume_steps",)
    ),
    "resume-maxdiff-hf": partial(_lossless, framework="hf", name="jabara", field="max_abs"),
    "resume-maxdiff-lightning": partial(_lossless, framework="lightning", name="jabara", field="max_abs"),
    "resume-maxdiff-baseline": partial(_baseline, field="max_abs"),
    "resume-maxdiff-baseline-hf": partial(_lossless, framework="hf", name="original_b", field="max_abs"),
    "resume-maxdiff-baseline-lightning": partial(_lossless, framework="lightning", name="original_b", field="max_abs"),
    "resume-finaldiff-hf": partial(_lossless, framework="hf", name="jabara", field="final_abs"),
    "resume-finaldiff-lightning": partial(_lossless, framework="lightning", name="jabara", field="final_abs"),
    "resume-finaldiff-baseline": partial(_baseline, field="final_abs"),
    "resume-restored-identical-hf": partial(_restored, framework="hf", field="identical"),
    "resume-restored-identical-lightning": partial(_restored, framework="lightning", field="identical"),
    "resume-restored-tensors-hf": partial(_restored, framework="hf", field="tensors"),
    "resume-restored-tensors-lightning": partial(_restored, framework="lightning", field="tensors"),
    "quant-resume-loss-diff": partial(_quant_codec, field="max_abs"),
    "quant-resume-loss-finaldiff": partial(_quant_codec, field="final_abs"),
    "quant-resume-maxdiff-linear": partial(_lossy, codec="quant8-linear/1", field="max_abs"),
    "quant-resume-maxdiff-log": partial(_lossy, codec="quant8-log/1", field="max_abs"),
    "quant-resume-finaldiff-linear": partial(_lossy, codec="quant8-linear/1", field="final_abs"),
    "quant-resume-finaldiff-log": partial(_lossy, codec="quant8-log/1", field="final_abs"),
    "quant-resume-err-adam-m-linear": partial(_archive_error, codec="quant8-linear/1", role="adam_m"),
    "quant-resume-err-adam-v-linear": partial(_archive_error, codec="quant8-linear/1", role="adam_v"),
    "quant-resume-err-momentum-linear": partial(_archive_error, codec="quant8-linear/1", role="momentum"),
    "quant-resume-err-adam-m-log": partial(_archive_error, codec="quant8-log/1", role="adam_m"),
    "quant-resume-err-adam-v-log": partial(_archive_error, codec="quant8-log/1", role="adam_v"),
    "quant-resume-err-momentum-log": partial(_archive_error, codec="quant8-log/1", role="momentum"),
    "save-checkpoint-gb": lambda run: Value(
        Fraction(run.measured.raw_tensor_bytes, 10**9),
        "raw_tensor_bytes / 1e9",
        (f"{run.shown['overhead']}: raw_tensor_bytes",),
    ),
    "save-seconds-plain": partial(_save, arm="plain", durable=False),
    "save-seconds-jabara": partial(_save, arm="jabara", durable=False),
    "save-seconds-plain-durable": partial(_save, arm="plain", durable=True),
    "save-seconds-jabara-durable": partial(_save, arm="jabara", durable=True),
    "load-seconds-plain": partial(_load, arm="plain", state="warm"),
    "load-seconds-jabara": partial(_load, arm="jabara", state="warm"),
    "load-seconds-plain-cold": partial(_load, arm="plain", state="cold"),
    "load-seconds-jabara-cold": partial(_load, arm="jabara", state="cold"),
}


# The stage whose result a run key is computed from; a run without that stage has no such key.
def _run_stage(key: str) -> Stage:
    if key.startswith(("save-", "load-")):
        return "overhead"
    if key.startswith(("resume-", "quant-resume-")):
        return "resume"
    raise ValueError(f"run key {key} starts with none of save-, load-, resume-, quant-resume-: name its stage")


RUN_STAGE: dict[str, Stage] = {k: _run_stage(k) for k in RUN}
# Run keys that also read the report config.
NEEDS_CONFIG = {"quant-resume-loss-diff", "quant-resume-loss-finaldiff"}


# Global keys: the measurement conditions, the config, the repository.


def _sections(ctx: Context) -> list[tuple[Any, str]]:
    return [
        (s.report.environment, f"{r.paths['compare']} step {ckpt.step} {s.name}")
        for r in ctx.compared
        for ckpt in r.compare.checkpoints
        for s in ckpt.sections
    ]


def _with_overhead(ctx: Context) -> list[Run]:
    """The runs that have an overhead result: the overhead machine's keys read these only."""
    return [r for r in ctx.runs if r.overhead is not None]


def _threads(ctx: Context) -> Value:
    values = [(env.threads, where) for env, where in _sections(ctx)]
    values += [(r.compare.config.threads, f"{r.paths['compare']} config") for r in ctx.compared]
    values += [(r.measured.config.threads, f"{r.paths['overhead']} config") for r in _with_overhead(ctx)]
    fields = sum(
        (
            (
                f"{r.shown['compare']}: checkpoints[*].sections[*].report.environment.threads",
                f"{r.shown['compare']}: config.threads",
                *((f"{r.shown['overhead']}: config.threads",) if "overhead" in r.paths else ()),
            )
            for r in ctx.compared
        ),
        (),
    )
    return Value(one(values, "thread counts"), "the one value of every thread count", fields)


def _repeats(ctx: Context) -> Value:
    values = [(env.repeats, where) for env, where in _sections(ctx)]
    fields = tuple(
        f"{r.shown['compare']}: checkpoints[*].sections[*].report.environment.repeats" for r in ctx.compared
    )
    return Value(one(values, "repeats"), "the one value of every repeats", fields)


def _spin(ctx: Context) -> Value:
    values = [(env.spin_seconds, where) for env, where in _sections(ctx)]
    fields = tuple(
        f"{r.shown['compare']}: checkpoints[*].sections[*].report.environment.spin_seconds" for r in ctx.compared
    )
    return Value(Fraction(one(values, "spin lengths")) * 1000, "spin_seconds * 1000", fields)


def _isolation(ctx: Context) -> Value:
    values = [(r.compare.isolation.candidates_per_process, str(r.paths["compare"])) for r in ctx.compared]
    fields = tuple(f"{r.shown['compare']}: isolation.candidates_per_process" for r in ctx.compared)
    return Value(one(values, "candidates per process"), "the one value of every candidates_per_process", fields)


def _allocator(ctx: Context, words: Words = ENGLISH) -> Value:
    values = [
        ((r.compare.isolation.allocator, r.compare.isolation.removed_variables), str(r.paths["compare"]))
        for r in ctx.compared
    ]
    allocator, removed = one(values, "allocators")
    text = words.allocator[allocator.libc].format(version=allocator.version)
    if removed:
        text += words.removed.format(names=words.join(removed))
    fields = tuple(f"{r.shown['compare']}: isolation.{{allocator,removed_variables}}" for r in ctx.compared)
    return Value(text, "the allocator's words for isolation.allocator, and isolation.removed_variables", fields)


def _cpu(ctx: Context, words: Words = ENGLISH) -> Value:
    values = [((env.cpu_model, env.cpu_count), where) for env, where in _sections(ctx)]
    values += [
        ((r.compare.environment.cpu_model, r.compare.environment.cpu_count), str(r.paths["compare"]))
        for r in ctx.compared
    ]
    model, count = one(values, "CPU models and counts")
    if model is None or count is None:
        raise ReportRefused(
            f"{', '.join(str(r.paths['compare']) for r in ctx.compared)}: the CPU model or count is unknown"
        )
    fields = sum(
        (
            (
                f"{r.shown['compare']}: environment.{{cpu_model,cpu_count}}",
                f"{r.shown['compare']}: checkpoints[*].sections[*].report.environment.{{cpu_model,cpu_count}}",
            )
            for r in ctx.compared
        ),
        (),
    )
    return Value(words.cpu.format(model=model, count=count), "cpu_model (cpu_count logical CPUs)", fields)


def _overhead_cpu(ctx: Context) -> Value:
    values = [
        ((r.measured.environment.cpu_model, r.measured.environment.cpu_count), str(r.paths["overhead"]))
        for r in _with_overhead(ctx)
    ]
    model, count = one(values, "CPU models and counts of the overhead measurements")
    if model is None or count is None:
        raise ReportRefused(
            f"{', '.join(str(r.paths['overhead']) for r in _with_overhead(ctx))}: the CPU model or count is unknown"
        )
    fields = tuple(f"{r.shown['overhead']}: environment.{{cpu_model,cpu_count}}" for r in _with_overhead(ctx))
    return Value(f"{model} ({count} logical CPUs)", "cpu_model (cpu_count logical CPUs)", fields)


def _overhead_device(ctx: Context) -> Value:
    values = [
        ((r.measured.environment.device, r.measured.environment.device_name), str(r.paths["overhead"]))
        for r in _with_overhead(ctx)
    ]
    device, name = one(values, "devices of the overhead measurements")
    fields = tuple(f"{r.shown['overhead']}: environment.{{device,device_name}}" for r in _with_overhead(ctx))
    return Value(device if name is None else f"{device} ({name})", "device (device_name)", fields)


def _overhead_filesystem(ctx: Context) -> Value:
    values = [(r.measured.storage.filesystem, str(r.paths["overhead"])) for r in _with_overhead(ctx)]
    fields = tuple(f"{r.shown['overhead']}: storage.filesystem" for r in _with_overhead(ctx))
    return Value(one(values, "file systems of the overhead measurements"), "storage.filesystem", fields)


def _commit(ctx: Context) -> Value:
    fields = tuple(f"{r.shown[s]}: environment.git_commit" for r in ctx.compared for s in r.paths)
    return Value(measured_commit(ctx.runs), "the one git commit of every result", fields)


def extension_lines(text: str) -> dict[str, int]:
    """The checked table of examples/extend/README.md: non-blank lines per example file."""
    table = text.split("<!-- extension-lines -->")[1].split("<!-- /extension-lines -->")[0]
    return {m[1]: int(m[3]) for m in re.finditer(r"^\| `(\w+\.py)` \| (.+?) \| (\d+) \|$", table, re.MULTILINE)}


def _loc(ctx: Context, file: str) -> Value:
    commit = measured_commit(ctx.runs)
    lines = extension_lines(committed_file(commit, EXTEND_README).decode("utf-8"))
    if file not in lines:
        raise ReportRefused(f"{EXTEND_README} at {commit}: the extension-lines table has no row {file}")
    where = f"{EXTEND_README}: extension-lines table, row {file}, column Non-blank lines, at {commit}"
    return Value(lines[file], "the table's count", (where,))


GLOBAL: dict[str, Callable[[Context], Value]] = {
    "setup-threads": _threads,
    "setup-repeats": _repeats,
    "setup-cpu": _cpu,
    "setup-spin-ms": _spin,
    "setup-candidates-per-process": _isolation,
    "setup-allocator": _allocator,
    "setup-commit": _commit,
    "overhead-cpu": _overhead_cpu,
    "overhead-device": _overhead_device,
    "overhead-filesystem": _overhead_filesystem,
    "quant-resume-codec": lambda ctx: Value(
        ctx.config.quant_resume_codec, "report config", ("report config: quant_resume_codec",)
    ),
    "loc-codec": partial(_loc, file="codec_with_params.py"),
    "loc-schema": partial(_loc, file="custom_schema.py"),
    "loc-assigner": partial(_loc, file="custom_assigner.py"),
}


# The paper keys whose value is an English phrase, and setup-allocator, rendered in Japanese from the same data for
# numbers-ja.tex.
JAPANESE_KEYS: dict[str, Callable[[Context], Value]] = {
    "setup-models": lambda ctx: _models_text(ctx.runs, JAPANESE),
    "setup-optimizers": lambda ctx: _optimizers_text(ctx.runs, JAPANESE),
    "setup-dtypes": lambda ctx: _dtypes_text(ctx.runs, JAPANESE),
    "setup-cpu": partial(_cpu, words=JAPANESE),
    "setup-allocator": partial(_allocator, words=JAPANESE),
}


# --- the report ----------------------------------------------------------------------------------------------------


class Key(BaseModel, frozen=True):
    """One emitted key of numbers.json. `number` is the unrounded value as a float (`null` for text, yes/no, and a
    divergence, whose `value` says where it diverged). `machine` is `KeySpec.machine`. `two_significant_digits` is
    true when `value` has two significant digits because the key's format would print the value as zero. `value_ja`
    is the value in Japanese, written to numbers-ja.tex, for a key of `JAPANESE_KEYS`. `diverged` is true when `value`
    is a divergence marker, not a number."""

    key: str
    value: str
    value_ja: str | None
    number: float | None
    unit: str
    format: Format
    in_paper: bool
    file: str
    machine: Machine | None
    two_significant_digits: bool
    diverged: bool
    definition: str
    formula: str
    fields: list[str]


class Cell(BaseModel, frozen=True):
    """One table cell. `machine` is `comparison` for a throughput, `null` for a size or an error.
    `two_significant_digits` as for `Key`."""

    row: str
    column: str
    value: str
    number: float
    unit: str
    format: Format
    machine: Machine | None
    two_significant_digits: bool
    formula: str
    fields: list[str]


class Table(BaseModel, frozen=True):
    name: str
    file: str
    definition: str
    columns: list[str]
    rows: list[list[Cell]]


class Source(BaseModel, frozen=True):
    """A file the report read. `config_file` is the committed config file the result's config equals."""

    path: str
    stage: str
    run: str
    config_file: str | None
    sha256: str
    git_commit: str
    git_dirty: bool
    device: str
    cpu_model: str | None
    started_at: str


class ConfigRecord(BaseModel, frozen=True):
    """The report config as numbers.json records it: the run directories relative to the output directory."""

    runs: list[dict[str, str]]
    vision: dict[str, str] | None
    quant_resume_codec: str
    page_cache: list[PageCache]


class Report(BaseModel, frozen=True):
    """numbers.json."""

    report: Literal[1] = 1
    spec: str
    conventions: list[str]
    config: ConfigRecord
    sources: list[Source]
    keys: list[Key]
    tables: list[Table]


def _float(x: Exact) -> float | None:
    return None if isinstance(x, (str, bool, Diverged)) else float(x)


def _key(spec: KeySpec, name: str, value: Value, note: str, japanese: Value | None = None) -> Key:
    return Key(
        key=name,
        value=format_value(value.exact, spec.format),
        value_ja=None if japanese is None else format_value(japanese.exact, spec.format),
        number=_float(value.exact),
        unit=spec.unit,
        format=spec.format,
        in_paper=spec.in_paper and name == spec.key,
        file=NUMBERS_TEX if spec.in_paper and name == spec.key else EXTRA_TEX,
        machine=spec.machine,
        two_significant_digits=two_significant_digits(value.exact, spec.format),
        diverged=isinstance(value.exact, Diverged),
        definition=spec.definition + note,
        formula=value.formula,
        fields=list(value.fields),
    )


def compute_keys(spec: ReportSpec, runs: list[Run], cfg: ReportConfig, vision: VisionRun | None = None) -> list[Key]:
    """Every key the spec lists, with its copies: `-muon` for the Muon run of a run key and, when the runs cover
    several models, `-<model>` for each model's runs. The `vision-*` keys are computed from `vision` alone, and exist
    only when there is one."""
    ctx = Context(runs=runs, config=cfg, vision=vision)
    models = _by_model(runs)
    primary = models[runs[0].model]
    several = len(models) > 1
    out = []
    for k in spec.keys:
        if k.page_cache is not None and k.page_cache not in cfg.page_cache:
            continue
        if k.scope == "vision":
            if vision is not None:
                out.append(_key(k, k.key, VISION[k.key](vision), ""))
            continue
        japanese = JAPANESE_KEYS[k.key](ctx) if k.key in JAPANESE_KEYS else None
        if k.scope == "global":
            out.append(_key(k, k.key, GLOBAL[k.key](ctx), "", japanese))
        elif k.scope == "pooled":
            out.append(_key(k, k.key, POOLED[k.key](runs), "", japanese))
            if several and k.per_model:
                for of_model in models.values():
                    note = f" Over the runs of {of_model[0].model_name} only."
                    out.append(_key(k, f"{k.key}-{of_model[0].model_slug}", POOLED[k.key](of_model), note))
        else:
            compute = RUN[k.key]
            stage = RUN_STAGE[k.key]
            extra = {"cfg": cfg} if k.key in NEEDS_CONFIG else {}
            for optimizer in k.optimizers:
                name = k.key if optimizer == "adamw" else f"{k.key}-muon"
                (run,) = (r for r in primary if r.optimizer == optimizer)
                note = "" if optimizer == "adamw" else " From the Muon run instead of the AdamW run."
                if several:
                    note = f" From the {OPTIMIZER_NAMES[optimizer]} run of {run.model_name}, the primary model."
                out.append(_key(k, name, compute(run, **extra), note))
                if several:
                    for of_model in models.values():
                        # A model without a run of this optimizer, or whose run lacks the key's stage, has no copy.
                        found = [r for r in of_model if r.optimizer == optimizer and stage in r.paths]
                        if not found:
                            continue
                        (run,) = found
                        model_note = f" From the {OPTIMIZER_NAMES[optimizer]} run of {run.model_name}."
                        out.append(_key(k, f"{name}-{run.model_slug}", compute(run, **extra), model_note))
    names = [k.key for k in out]
    if len(set(names)) != len(names):
        twice = sorted({n for n in names if names.count(n) > 1})
        raise ReportRefused(f"report config: a model's name makes keys that already exist: {twice}")
    return out


def compute_tables(spec: ReportSpec, runs: list[Run]) -> list[Table]:
    tables = []
    for t in spec.tables:
        rows = []
        for row in t.rows:
            cells = []
            for column in t.columns:
                value = cell(runs, row, column)
                cells.append(
                    Cell(
                        row=row.candidate,
                        column=column.label,
                        value=format_value(value.exact, column.format),
                        number=float(_number(value.exact)),
                        unit=column.unit,
                        format=column.format,
                        machine="comparison" if column.measure.endswith("_mb_per_s") else None,
                        two_significant_digits=two_significant_digits(value.exact, column.format),
                        formula=value.formula,
                        fields=list(value.fields),
                    )
                )
            rows.append(cells)
        tables.append(
            Table(
                name=t.name,
                file=f"table-{t.name}.tex",
                definition=t.definition,
                columns=[c.label for c in t.columns],
                rows=rows,
            )
        )
    return tables


def _sources(runs: list[Run], vision: VisionRun | None) -> list[Source]:
    out = []
    everyone: list[Run | VisionRun] = [*runs, *([vision] if vision else [])]
    for r in everyone:
        for stage in r.paths:
            result = r.result(stage)
            env = result.environment
            out.append(
                Source(
                    path=str(r.shown[stage]),
                    stage=stage,
                    run=r.name,
                    config_file=(r.configs or {}).get(stage),
                    sha256=r.sha256[stage],
                    git_commit=env.git_commit,
                    git_dirty=env.git_dirty,
                    device=env.device,
                    cpu_model=env.cpu_model,
                    started_at=env.started_at,
                )
            )
    commit = measured_commit(runs)
    out.append(
        Source(
            path=EXTEND_README,
            stage="examples",
            run="",
            config_file=None,
            sha256=hashlib.sha256(committed_file(commit, EXTEND_README)).hexdigest(),
            git_commit=commit,
            git_dirty=False,
            device="",
            cpu_model=None,
            started_at="",
        )
    )
    return out


def build(cfg: ReportConfig, spec: ReportSpec | None = None) -> tuple[Report, Loaded]:
    """numbers.json for `cfg` and the runs it read, computed in memory. Raises `ReportRefused` as `load_runs` and the
    keys say."""
    spec = spec or load_spec()
    loaded = load_runs(cfg)
    runs, vision = loaded.runs, loaded.vision
    return Report(
        spec=spec.source,
        conventions=spec.conventions,
        config=ConfigRecord(
            runs=[{s: relative_to_output(getattr(d, s), cfg) for s in d.stages()} for d in cfg.runs],
            vision=None
            if cfg.vision is None
            else {s: relative_to_output(getattr(cfg.vision, s), cfg) for s in ("train", "compare")},
            quant_resume_codec=cfg.quant_resume_codec,
            page_cache=cfg.page_cache,
        ),
        sources=_sources(runs, vision),
        keys=compute_keys(spec, runs, cfg, vision),
        tables=compute_tables(spec, runs),
    ), loaded


# --- the files -----------------------------------------------------------------------------------------------------


def _tex_value(k: Key) -> str:
    """A cited key whose value is a divergence marker is red and bold in the PDF, as the paper shows a missing key in
    red, so that the sentence around it cannot pass as written for a number. `numbers.json` keeps the plain text."""
    return f"\\textcolor{{red}}{{\\textbf{{{k.value}}}}}" if k.in_paper and k.diverged else k.value


def numbers_tex(keys: Iterable[Key], file: str) -> str:
    header = "% Generated by scripts/llm/report/run_report.py; every value and its source is in numbers.json.\n"
    return header + "".join(f"\\jbrset{{{k.key}}}{{{_tex_value(k)}}}\n" for k in keys if k.file == file)


def numbers_ja_tex(keys: Iterable[Key]) -> str:
    """The keys of `JAPANESE_KEYS` with their Japanese values, for main_ja.tex to read after
    numbers.tex."""
    header = "% Generated by scripts/llm/report/run_report.py; read after numbers.tex by the Japanese paper.\n"
    return header + "".join(f"\\jbrset{{{k.key}}}{{{k.value_ja}}}\n" for k in keys if k.value_ja is not None)


def table_tex(table: Table) -> str:
    """Body rows only: the paper's checker reads every non-blank line of a table file as a row."""
    lines = [" & ".join([f"\\texttt{{{row[0].row}}}", *(c.value for c in row)]) + " \\\\" for row in table.rows]
    return "\n".join(lines) + "\n"


def _md(value: str) -> str:
    return value.replace("|", "\\|")


def divergence_warnings(report: Report) -> list[str]:
    """One line per key whose value is a divergence marker, not a number. A key the paper cites says so first: the
    paper's sentence was written for a number, so its author must reword it."""
    return [
        (
            f"THE PAPER CITES `{k.key}` AND ITS VALUE IS NOT A NUMBER: {k.value}. A lossy resume diverged; the "
            "sentence that uses the key must be reworded."
            if k.in_paper
            else f"`{k.key}` (not cited by the paper): {k.value}."
        )
        for k in report.keys
        if k.diverged
    ]


def summary_md(report: Report, loaded: Loaded) -> str:
    runs, vision = loaded.runs, loaded.vision
    lines = [
        "# Paper numbers",
        "",
        (
            "Generated by `scripts/llm/report/run_report.py`. `numbers.json` holds every value with the result fields "
            "and the formula it comes from. Do not edit."
        ),
        "",
    ]
    if warnings := divergence_warnings(report):
        lines += ["## Warnings", "", *(f"- **{w}**" for w in warnings), ""]
    lines += [
        "## Runs",
        "",
        "| run | model | optimizer | checkpoints | device | commit |",
        "|---|---|---|---|---|---|",
    ]
    for r in runs:
        lines.append(
            f"| {r.name} | {r.model_name} | {OPTIMIZER_NAMES[r.optimizer]} | {len(r.compare.checkpoints)} | "
            f"{r.train.environment.device} | {r.compare.environment.git_commit[:12]} |"
        )
    if vision is not None:
        lines += [
            "",
            "## Vision run",
            "",
            "Read by the `vision-*` keys only; it is in no table and no other key.",
            "",
            "| run | optimizer | checkpoints | device | commit |",
            "|---|---|---|---|---|",
            (
                f"| {vision.name} | SGD | {len(vision.compare.checkpoints)} | {vision.train.environment.device} | "
                f"{vision.compare.environment.git_commit[:12]} |"
            ),
        ]
    lines += ["", "## Keys", "", "| key | value | unit | file | definition |", "|---|---|---|---|---|"]
    for k in report.keys:
        lines.append(f"| `{k.key}` | `{_md(k.value)}` | {k.unit} | {k.file} | {_md(k.definition)} |")
    for t in report.tables:
        lines += ["", f"## {t.file}", "", t.definition, "", "| codec | " + " | ".join(t.columns) + " |"]
        lines.append("|---" * (len(t.columns) + 1) + "|")
        for row in t.rows:
            lines.append(f"| `{row[0].row}` | " + " | ".join(f"`{_md(c.value)}`" for c in row) + " |")
    lines += ["", "## Sources", "", "| file | stage | SHA-256 |", "|---|---|---|"]
    lines += [f"| {s.path} | {s.stage} | {s.sha256} |" for s in report.sources]
    return "\n".join(lines) + "\n"


def site_files(runs: list[Run]) -> dict[str, str]:
    """`site/data/` for the results page: every BenchReport of every language-model compare.json (the results page
    shows the language-model runs the tables cover, so the vision run has no file here), unchanged, and a manifest that
    labels each one measured and says where and how it was measured. These files are published, so they hold no
    path: the run's directory name and the SHA-256 of its compare.json name the source, and a model loaded from a
    local directory (no Hub revision) is named by the directory's name only."""
    files: dict[str, str] = {}
    entries = []
    for r in runs:
        env, cfg = r.compare.environment, r.train.config
        model = cfg.model if cfg.revision is not None else r.model_name
        init = ", random init" if cfg.random_init is not None else ""
        for ckpt in r.compare.checkpoints:
            for s in ckpt.sections:
                name = f"{r.name}-step-{ckpt.step:06d}-{s.name}.json"
                files[name] = s.report.model_dump_json(indent=2) + "\n"
                base = f", base step {s.base_step}" if s.base_step is not None else ""
                b = s.report.environment
                entries.append(
                    {
                        "file": name,
                        "title": f"{r.model_name}, {OPTIMIZER_NAMES[r.optimizer]}, step {ckpt.step}: "
                        f"{SECTION_TITLES[s.name]}",
                        "synthetic": False,
                        "note": f"Measured, not synthetic: section {s.name} of checkpoint step {ckpt.step}{base} in "
                        f"compare.json of run {r.name} ({model}{init}, {cfg.optimizer}, {cfg.steps} steps, "
                        f"seed {cfg.seed}, trained on {r.train.environment.device}). {b.cpu_model}, {b.threads} "
                        f"threads, best of {b.repeats}; jabara commit {env.git_commit}, clean tree; compare.json "
                        f"SHA-256 {r.sha256['compare']}.",
                    }
                )
    files["manifest.json"] = json.dumps({"reports": entries}, indent=2) + "\n"
    return files


def outputs(report: Report, loaded: Loaded) -> dict[str, str]:
    """Every file of the report, by its path under `out_dir`."""
    out = {
        f"generated/{NUMBERS_TEX}": numbers_tex(report.keys, NUMBERS_TEX),
        f"generated/{EXTRA_TEX}": numbers_tex(report.keys, EXTRA_TEX),
        f"generated/{JA_TEX}": numbers_ja_tex(report.keys),
        **{f"generated/{t.file}": table_tex(t) for t in report.tables},
        "numbers.json": report.model_dump_json(indent=1) + "\n",
        "summary.md": summary_md(report, loaded),
    }
    out.update({f"site/data/{name}": text for name, text in site_files(loaded.runs).items()})
    return out


# What the report writes at the top of out_dir.
OUTPUT_ENTRIES = frozenset({"numbers.json", "summary.md", "generated", "site"})


def _owned(out_dir: Path) -> bool:
    """Whether the report may replace or remove `out_dir`: it does not exist, is empty, or holds a report's output
    and nothing else (a report's numbers.json, and no entry the report does not write)."""
    if out_dir.is_symlink() or (out_dir.exists() and not out_dir.is_dir()):
        return False
    entries = {p.name for p in out_dir.iterdir()} if out_dir.exists() else set()
    if not entries:
        return True
    if "numbers.json" not in entries or not entries <= OUTPUT_ENTRIES:
        return False
    try:
        data = json.loads((out_dir / "numbers.json").read_bytes())
    except ValueError:
        return False
    return isinstance(data, dict) and data.get("report") == 1


def run_report(cfg: ReportConfig) -> Report:
    """Compute everything in memory, write every file into a new directory beside `cfg.out_dir`, and put it in the
    place of `cfg.out_dir`, so `out_dir` holds exactly the files of this report. When the report refuses or fails
    before that, it removes `out_dir`, so no file of an earlier report can be taken for this one. It refuses to touch
    an `out_dir` that is a symbolic link or holds anything but a report's output."""
    out_dir = cfg.out_dir
    if not _owned(out_dir):
        raise ReportRefused(
            f"{out_dir}: exists and is not the output of a report (a report's numbers.json and only "
            f"{', '.join(sorted(OUTPUT_ENTRIES))}), or is a symbolic link; the report replaces its output directory as "
            "a whole, so give it a directory of its own"
        )
    new = out_dir.with_name(f".{out_dir.name}.new-{os.getpid()}")
    old = out_dir.with_name(f".{out_dir.name}.old-{os.getpid()}")
    for leftover in (new, old):
        shutil.rmtree(leftover, ignore_errors=True)
    try:
        report, loaded = build(cfg)
        files = outputs(report, loaded)
        for name, text in files.items():
            path = new / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    except Exception:
        shutil.rmtree(new, ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
    try:
        if out_dir.exists():
            out_dir.rename(old)
        new.rename(out_dir)
    finally:
        shutil.rmtree(new, ignore_errors=True)
        shutil.rmtree(old, ignore_errors=True)
    logger.info("wrote %d files under %s", len(files), out_dir)
    for warning in divergence_warnings(report):
        logger.warning("%s", warning)
    return report


# --- documentation -------------------------------------------------------------------------------------------------


def key_table_markdown(spec: ReportSpec | None = None) -> str:
    """The key and cell tables of scripts/llm/README.md and README_JA.md, generated from the spec."""
    spec = spec or load_spec()
    lines = ["| key | file | scope | unit | format | definition |", "|---|---|---|---|---|---|"]
    for k in spec.keys:
        file = NUMBERS_TEX if k.in_paper else EXTRA_TEX
        scope = k.scope + ("" if k.optimizers == ("adamw", "muon") else f" ({', '.join(k.optimizers)} only)")
        scope += f", {k.page_cache} page cache" if k.page_cache else ""
        scope += f", {k.machine} machine" if k.machine else ""
        lines.append(f"| `{k.key}` | `{file}` | {scope} | {k.unit} | `{k.format}` | {k.definition} |")
    for t in spec.tables:
        lines += ["", f"`table-{t.name}.tex`: {t.definition}", ""]
        lines += ["| column | rows | measure | role | unit | format |", "|---|---|---|---|---|---|"]
        rows = ", ".join(f"`{r.candidate}` ({r.section})" for r in t.rows)
        for c in t.columns:
            lines.append(
                f"| {c.label} | {rows} | `{c.measure}` | {c.role or 'every role'} | {c.unit} | `{c.format}` |"
            )
    return "\n".join(lines) + "\n"
