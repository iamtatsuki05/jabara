"""Every number the paper prints, computed from the result files of the runs a report config lists.

`report_spec.json` is the paper's specification of its numbers (NUMBERS-NEEDED.md of the paper, amended by the
lead's decisions) as data: each key with its scope, unit, format and definition, and the two tables with their rows
and columns. `run_report` validates every result file (`load_runs`), computes every key and cell exactly (integers
and `Fraction`s of the recorded floats), formats each value once (`format_value`), and writes:

- `generated/numbers.tex`: `\\jbrset{<key>}{<value>}` for every key the paper cites (`in_paper`);
  `generated/numbers-ja.tex` the paper keys whose value is an English phrase, setup-allocator, train-cpu and
  overhead-cpu, in Japanese;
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

import hashlib
import json
import logging
import os
import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from jabara_experiments.llm.overhead import PageCache
from jabara_experiments.llm.report_format import (
    Diverged,
    Exact,
    Format,
    KeySpec,
    Machine,
    ReportSpec,
    Value,
    as_number,
    format_value,
    two_significant_digits,
)
from jabara_experiments.llm.report_keys import (
    EXTEND_README,
    KEYS,
    OPTIMIZER_NAMES,
    Context,
    cell,
)
from jabara_experiments.llm.report_runs import (
    Loaded,
    ReportConfig,
    ReportRefused,
    Run,
    VisionRun,
    by_model,
    committed_file,
    load_runs,
    measured_commit,
    relative_to_output,
)

logger = logging.getLogger(__name__)

SPEC_FILE = Path(__file__).with_name("report_spec.json")
SECTION_TITLES = {
    "lossless": "lossless codecs",
    "quant8": "8-bit quantizers",
    "delta_prev": "delta codecs against the previous checkpoint",
    "delta_first": "delta codecs against the first checkpoint",
}
NUMBERS_TEX = "numbers.tex"
JA_TEX = "numbers-ja.tex"
EXTRA_TEX = "numbers-extra.tex"


def load_spec(path: Path = SPEC_FILE) -> ReportSpec:
    """The specification, checked against the functions that compute it: every key has one, of its scope."""
    spec = ReportSpec.model_validate_json(path.read_bytes())
    keys = [k.key for k in spec.keys]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path}: duplicate keys")
    computed = {k: "run" if d.reads in ("resume", "overhead") else d.reads for k, d in KEYS.items()}
    declared = {k.key: k.scope for k in spec.keys}
    if computed != declared:
        diff = sorted(set(computed.items()) ^ set(declared.items()))
        raise ValueError(f"{path}: keys and scopes differ from the ones report.py computes: {diff}")
    return spec


# --- the report ----------------------------------------------------------------------------------------------------


class Key(BaseModel, frozen=True):
    """One emitted key of numbers.json. `number` is the unrounded value as a float (`null` for text, yes/no, and a
    divergence, whose `value` says where it diverged). `machine` is `KeySpec.machine`. `two_significant_digits` is
    true when `value` has two significant digits because the key's format would print the value as zero. `value_ja`
    is the value in Japanese, written to numbers-ja.tex, for a key with `KeyDef.japanese`. `diverged` is true when `value`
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
    models = by_model(runs)
    primary = models[runs[0].model]
    several = len(models) > 1
    out = []
    for k in spec.keys:
        if k.page_cache is not None and k.page_cache not in cfg.page_cache:
            continue
        d = KEYS[k.key]
        if k.scope == "vision":
            if vision is not None:
                out.append(_key(k, k.key, d.compute([vision]), ""))
            continue
        japanese = d.japanese(ctx) if d.japanese else None
        if k.scope == "global":
            out.append(_key(k, k.key, d.compute(ctx), "", japanese))
        elif k.scope == "pooled":
            out.append(_key(k, k.key, d.compute(runs), "", japanese))
            if several and k.per_model:
                for of_model in models.values():
                    note = f" Over the runs of {of_model[0].model_name} only."
                    out.append(_key(k, f"{k.key}-{of_model[0].model_slug}", d.compute(of_model), note))
        else:
            extra = {"cfg": cfg} if d.config else {}
            for optimizer in k.optimizers:
                name = k.key if optimizer == "adamw" else f"{k.key}-muon"
                (run,) = (r for r in primary if r.optimizer == optimizer)
                note = "" if optimizer == "adamw" else " From the Muon run instead of the AdamW run."
                if several:
                    note = f" From the {OPTIMIZER_NAMES[optimizer]} run of {run.model_name}, the primary model."
                out.append(_key(k, name, d.compute(run, **extra), note))
                if several:
                    for of_model in models.values():
                        # A model without a run of this optimizer, or whose run lacks the key's stage, has no copy.
                        found = [r for r in of_model if r.optimizer == optimizer and d.reads in r.files]
                        if not found:
                            continue
                        (run,) = found
                        model_note = f" From the {OPTIMIZER_NAMES[optimizer]} run of {run.model_name}."
                        out.append(_key(k, f"{name}-{run.model_slug}", d.compute(run, **extra), model_note))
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
                        number=float(as_number(value.exact)),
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
        for stage, file in r.files.items():
            env = file.result.environment
            out.append(
                Source(
                    path=file.shown,
                    stage=stage,
                    run=r.name,
                    config_file=file.config_file,
                    sha256=file.sha256,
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
    """The keys with `KeyDef.japanese`, with their Japanese values, for main_ja.tex to read after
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
                        f"compare.json of run {r.name} ({model}{init}, {OPTIMIZER_NAMES[r.optimizer]}, {cfg.steps} steps, "
                        f"seed {cfg.seed}, trained on {r.train.environment.device.upper()}). {b.cpu_model}, {b.threads} "
                        f"threads, best of {b.repeats}; jabara commit {env.git_commit}, clean tree; compare.json "
                        f"SHA-256 {r.files['compare'].sha256}.",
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
