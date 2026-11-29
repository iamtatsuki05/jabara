"""The runs a report config lists: every result file read, validated, and checked against its run, the run list, one
commit, and the configs committed there (`load_runs`)."""

from __future__ import annotations

import getpass
import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field, ValidationError, field_validator

from jabara_experiments.common.config import Frozen
from jabara_experiments.common.environment import REPO, git
from jabara_experiments.common.results import RunResult, StaleResultError, read_result, sha256_file
from jabara_experiments.llm import compare, overhead, resume
from jabara_experiments.llm.compare import QUANTIZERS, CompareConfig, CompareResult
from jabara_experiments.llm.overhead import OverheadConfig, OverheadResult, PageCache
from jabara_experiments.llm.report_format import (
    Optimizer,
)
from jabara_experiments.llm.resume import ResumeConfig, ResumeResult
from jabara_experiments.llm.train import TrainConfig, TrainResult
from jabara_experiments.vision.train import VisionTrainConfig, VisionTrainResult

LOSSY_ROLES = {"adamw": ["adam_m", "adam_v"], "muon": ["adam_m", "adam_v", "momentum"]}

Pipeline = Literal["llm", "vision"]
Stage = Literal["train", "compare", "resume", "overhead"]


class ReportRefused(RuntimeError):  # noqa: N818 - names what happened; the docs and tests use the name
    """A result file is missing, failed, does not validate, is stale, was measured on a dirty tree, or disagrees with
    the others. The message names each file and why."""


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
class ResultFile:
    """One validated result file of a run: its path as the report config gives it (for messages) and relative to the
    report's output directory (`shown`, for the files the report writes), its SHA-256, its result, and the committed
    config file the result's config equals (filled in by `load_runs` once the results agree on their commit)."""

    path: Path
    shown: str
    sha256: str
    result: RunResult
    config_file: str | None = None


@dataclass(frozen=True)
class Run:
    """One training run: the result file of each stage it declares, and each result under its own type (`resume` and
    `overhead` are `None` for a stage the run does not declare)."""

    name: str
    files: dict[Stage, ResultFile]
    train: TrainResult
    compare: CompareResult
    resume: ResumeResult | None
    overhead: OverheadResult | None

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
    def files(self) -> dict[Stage, ResultFile]: ...

    @property
    def compare(self) -> CompareResult: ...


@dataclass(frozen=True)
class VisionRun:
    """The validated results of the vision run, as `Run` holds those of a training run, with `train` and `compare`
    only."""

    name: str
    files: dict[Stage, ResultFile]
    train: VisionTrainResult
    compare: CompareResult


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
    stage: Stage, directory: Path, cfg: ReportConfig, problems: list[str], model: type[RunResult] | None = None
) -> ResultFile | None:
    """The result file of `stage` in `directory`, validated as `model` (the stage's model unless the caller names the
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
    return ResultFile(path, relative_to_output(path, cfg), sha256_file(path), result)


def _reads_train(file: ResultFile, train_dir: Path, problems: list[str]) -> None:
    """A problem when the result in `file` read another train.json than the run's."""
    result = file.result
    assert isinstance(result, (CompareResult, ResumeResult, OverheadResult))
    train_path = train_dir / "train.json"
    if result.config.train_result.resolve() != train_path.resolve():
        problems.append(f"{file.path}: reads {result.config.train_result}, not {train_path}")


def _chain(run_dirs: RunDirs, files: dict[Stage, ResultFile], problems: list[str]) -> None:
    """Each declared stage read this run's train.json, as it is now, and the resume stage ran the configured codecs."""
    for stage in run_dirs.stages()[1:]:
        _reads_train(files[stage], run_dirs.train, problems)
    if run_dirs.resume is None:
        return
    resumed = files["resume"].result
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
    train = _read("train", dirs.train, cfg, problems, VisionTrainResult)
    compared = _read("compare", dirs.compare, cfg, problems)
    if train is None or compared is None:
        return None
    assert isinstance(train.result, VisionTrainResult)
    assert isinstance(compared.result, CompareResult)
    _reads_train(compared, dirs.train, problems)
    return VisionRun(
        name=f"vision/{dirs.train.name}",  # a language-model run may have the same directory name, as the smoke runs do
        files={"train": train, "compare": compared},
        train=train.result,
        compare=compared.result,
    )


def load_runs(cfg: ReportConfig) -> Loaded:
    """Every run of `cfg`, validated. Raises `ReportRefused` naming every file that is missing, failed, does not
    validate, is stale, was measured on a dirty tree, or disagrees with its run or with the run list."""
    problems = _location_problems(cfg)
    runs = []
    for run_dirs in cfg.runs:
        read = {stage: _read(stage, getattr(run_dirs, stage), cfg, problems) for stage in run_dirs.stages()}
        files = {stage: file for stage, file in read.items() if file is not None}
        if len(files) != len(read):
            continue
        _chain(run_dirs, files, problems)
        train, compared = files["train"].result, files["compare"].result
        resumed = files["resume"].result if "resume" in files else None
        measured = files["overhead"].result if "overhead" in files else None
        assert isinstance(train, TrainResult)
        assert isinstance(compared, CompareResult)
        assert resumed is None or isinstance(resumed, ResumeResult)
        assert measured is None or isinstance(measured, OverheadResult)
        runs.append(Run(run_dirs.train.name, files, train, compared, resumed, measured))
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
    for model, of_model in by_model(runs).items():
        optimizers = sorted(r.optimizer for r in of_model)
        paths = [str(r.files["train"].path) for r in of_model]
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
                f"report config: the run {r.files['train'].path} of the primary model lists no {stage} directory; the "
                "primary model's runs need all four stages"
                for r in of_model
                for stage in ("resume", "overhead")
                if stage not in r.files
            ]
    slugs = {r.model_slug: r.model for r in runs}
    if len(slugs) != len(by_model(runs)):
        problems.append(f"report config: two models share a name: {sorted(slugs)}")
    for r in (r for r in runs if r.overhead is not None):
        states = sorted({s.page_cache for s in r.measured.loads})
        if states != sorted(cfg.page_cache):
            problems.append(
                f"{r.files['overhead'].path}: load samples in the page cache states {states}; the report config declares "
                f"{sorted(cfg.page_cache)}"
            )
    return problems


def _commit_problems(runs: list[Run], vision: VisionRun | None) -> list[str]:
    """Every result of every run, the vision run's included, records one commit, which the repository has: the commit
    the report cites, and the commit whose extension table it reads."""
    by_commit: dict[str, list[str]] = {}
    everyone: list[Run | VisionRun] = [*runs, *([vision] if vision else [])]
    for r in everyone:
        for file in r.files.values():
            by_commit.setdefault(file.result.environment.git_commit, []).append(str(file.path))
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
    if git("cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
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
    for path in git("ls-tree", "--name-only", commit, config_dir(stage, pipeline)).stdout.decode().splitlines():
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
) -> dict[Stage, ResultFile]:
    """The result files of `r`, each with the committed config file its result's config equals; a problem for each
    result whose config equals none: the paper's numbers must be reproducible from committed configs."""
    matched = dict(r.files)
    for stage, file in r.files.items():
        result = file.result
        assert isinstance(result, (TrainResult, VisionTrainResult, CompareResult, ResumeResult, OverheadResult))
        recorded = result.config.model_dump(mode="json")
        files = {p: c.model_dump(mode="json") for p, c in committed[stage].items() if isinstance(c, BaseModel)}
        same = sorted(p for p, c in files.items() if c == recorded)
        if same:
            matched[stage] = replace(file, config_file=same[0])
            continue
        message = f"{file.path}: run {r.name}: its {stage} config matches no config committed at {commit} in "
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
    out = [replace(r, files=_matched_configs(r, commit, committed, "llm", problems)) for r in runs]
    if vision is None:
        return out, None
    committed_vision = {stage: committed_configs(stage, commit, "vision") for stage in VISION_CONFIGS}
    return out, replace(vision, files=_matched_configs(vision, commit, committed_vision, "vision", problems))


def _differing(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    return [f for f in a if a[f] != b.get(f)]


def measured_commit(runs: Sequence[Run]) -> str:
    """The commit of every result, which `load_runs` checked is one."""
    return runs[0].train.environment.git_commit


def committed_file(commit: str, path: str) -> bytes:
    """The bytes of `path` (relative to the repository root) at `commit`."""
    shown = git("show", f"{commit}:{path}")
    if shown.returncode != 0:
        raise ReportRefused(f"{REPO}: commit {commit} has no file {path}")
    return shown.stdout


def by_model(runs: Sequence[Run]) -> dict[str, list[Run]]:
    """The runs of each model, by model name, in the order `runs` lists them."""
    out: dict[str, list[Run]] = {}
    for r in runs:
        out.setdefault(r.model, []).append(r)
    return out
