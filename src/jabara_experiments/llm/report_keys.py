"""How each key and table cell of the report is computed from the runs: `KEYS` and `cell`."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import partial
from typing import Any, Literal, TypeVar

from jabara.bench import BenchRow
from jabara_experiments.llm.compare import TIMED_ZSTD_LEVEL
from jabara_experiments.llm.overhead import ORIGINALS, PageCache
from jabara_experiments.llm.report_format import (
    ENGLISH,
    JAPANESE,
    ColumnSpec,
    Diverged,
    RowSpec,
    Value,
    Words,
    as_number,
    format_value,
)
from jabara_experiments.llm.report_runs import (
    Compared,
    ReportConfig,
    ReportRefused,
    ResultFile,
    Run,
    VisionRun,
    by_model,
    committed_file,
    measured_commit,
)
from jabara_experiments.llm.resume import LossDiff

EXTEND_README = "examples/extend/README.md"
NO_BASE = ("zstd/1", "bytegroup-zstd/1", "zipnn/1")
OPTIMIZER_NAMES = {"adamw": "AdamW", "muon": "Muon"}
DTYPE_NAMES = {"float32": "FP32", "float16": "FP16", "bfloat16": "BF16", "float64": "FP64"}


@dataclass(frozen=True)
class Context:
    """What a global key reads: the runs, the report config, and the vision run when the config names one (which
    only the keys of the measurement conditions, the machines and software of every result, and the commit read)."""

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
        files = ", ".join(str(r.files["compare"].path) for r in runs)
        raise ReportRefused(f"{files}: no {section} row of {candidate}{f' role {role}' if role else ''}")
    return rows


def _row_fields(
    runs: Sequence[Compared], section: str, candidate: str, role: str | None, names: str
) -> tuple[str, ...]:
    where = f"candidate={candidate}" + (f",role={role}" if role else "")
    return tuple(
        f"{r.files['compare'].shown}: checkpoints[*].sections[name={section}].report.rows[{where}].{names}"
        for r in runs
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
    for of_model in by_model(runs).values():
        params = one(((r.train.parameters, str(r.files["train"].path)) for r in of_model), "parameters of one model")
        millions = format_value(Fraction(params, 10**6), "decimal1")
        init = words.random_init if of_model[0].train.config.random_init is not None else ""
        parts.append(words.model.format(name=of_model[0].model_name, millions=millions, init=init))
    fields = tuple(f"{r.files['train'].shown}: config.model, config.random_init, parameters" for r in runs)
    return Value(words.join(parts), "model name (parameters / 1e6)", fields)


def _optimizers_text(runs: list[Run], words: Words = ENGLISH) -> Value:
    names = list(dict.fromkeys(OPTIMIZER_NAMES[r.optimizer] for r in runs))
    fields = tuple(f"{r.files['train'].shown}: config.optimizer" for r in runs)
    return Value(words.join(names), "TrainConfig.optimizer", fields)


def _dtypes_text(runs: list[Run], words: Words = ENGLISH) -> Value:
    phrases: dict[str, set[str]] = {}
    for r in runs:
        for ckpt in r.compare.checkpoints:
            for role, dtypes in ckpt.dtypes.items():
                if role not in words.roles:
                    raise ReportRefused(f"{r.files['compare'].path}: role {role} has no phrase in ROLE_PHRASES")
                phrases.setdefault(words.roles[role], set()).update(dtypes)
    order = list(dict.fromkeys(words.roles.values()))
    parts = [
        words.dtype("/".join(sorted(DTYPE_NAMES.get(d, d.upper()) for d in phrases[p])), p)
        for p in order
        if p in phrases
    ]
    fields = tuple(f"{r.files['compare'].shown}: checkpoints[*].dtypes" for r in runs)
    return Value(words.join(parts), "dtypes per role, as stored", fields)


def _raw_gb(runs: list[Run]) -> Value:
    for r in runs:
        for ckpt in r.compare.checkpoints:
            (section,) = (s for s in ckpt.sections if s.name == "lossless")
            for role in {row.role for row in section.report.rows}:
                one(
                    ((row.raw_bytes, row.candidate) for row in section.report.rows if row.role == role),
                    f"{r.files['compare'].path} step {ckpt.step} role {role}: raw_bytes of the lossless candidates",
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
        (ckpt.step - s.base_step, f"{r.files['compare'].path} step {ckpt.step}")
        for r in runs
        for ckpt in r.compare.checkpoints
        for s in ckpt.sections
        if s.name == "delta_prev" and s.base_step is not None
    ]
    if not intervals:
        raise ReportRefused(f"{', '.join(str(r.files['compare'].path) for r in runs)}: no delta_prev section")
    fields = tuple(
        f"{r.files['compare'].shown}: checkpoints[*].{{step,sections[name=delta_prev].base_step}}" for r in runs
    )
    return Value(one(intervals, "delta intervals"), "step - base_step", fields)


def _weight_delta(runs: list[Run]) -> Value:
    column = ColumnSpec(label="weight %", measure="size", role="weight", unit="% of raw", format="decimal1")
    return cell(runs, RowSpec(candidate="xor-delta/1", section="delta_prev"), column)


def _archive_sum(runs: list[Run], field: Literal["identical", "tensors"]) -> Value:
    total = sum(getattr(a, field) for r in runs for ckpt in r.compare.checkpoints for a in ckpt.archive_checks)
    fields = tuple(f"{r.files['compare'].shown}: checkpoints[*].archive_checks[*].{field}" for r in runs)
    return Value(total, f"sum({field})", fields)


def _train_steps(runs: list[Run]) -> Value:
    values = [(r.train.config.steps, str(r.files["train"].path)) for r in runs]
    fields = tuple(f"{r.files['train'].shown}: config.steps" for r in runs)
    return Value(one(values, "training steps"), "the one value of every TrainConfig.steps", fields)


def _dataset(runs: list[Run]) -> Value:
    values = [
        (
            (r.train.config.dataset_path.parent.name, r.train.config.dataset_url, r.train.config.dataset_sha256),
            str(r.files["train"].path),
        )
        for r in runs
    ]
    name, _, _ = one(values, "datasets")
    if not name:
        raise ReportRefused(f"{runs[0].files['train'].path}: dataset_path has no directory to name the dataset by")
    fields = tuple(f"{r.files['train'].shown}: config.{{dataset_path,dataset_url,dataset_sha256}}" for r in runs)
    return Value(name, "the name of the directory that holds dataset_path", fields)


def _tar_zstd(runs: list[Run]) -> Value:
    level = TIMED_ZSTD_LEVEL
    found = []
    for r in runs:
        for ckpt in r.compare.checkpoints:
            entries = [t for t in ckpt.tar_zstd if t.level == level]
            if len(entries) != 1:
                raise ReportRefused(
                    f"{r.files['compare'].path} step {ckpt.step}: {len(entries)} tar_zstd entries of level {level}"
                )
            found += entries
    fields = tuple(
        f"{r.files['compare'].shown}: checkpoints[*].tar_zstd[level={level}].{{stored_bytes,files_bytes}}"
        for r in runs
    )
    size = Fraction(100 * sum(t.stored_bytes for t in found), sum(t.files_bytes for t in found))
    return Value(size, f"100 * sum(stored_bytes) / sum(files_bytes), level {level}", fields)


def _num_checkpoints(runs: Sequence[Compared]) -> Value:
    return Value(
        sum(len(r.compare.checkpoints) for r in runs),
        "sum(len(checkpoints))",
        tuple(f"{r.files['compare'].shown}: checkpoints" for r in runs),
    )


# Run keys: one run, the AdamW run of the primary model or its Muon run.


def _diff(run: Run, framework: Literal["hf", "lightning"], name: str) -> LossDiff:
    resumed = run.resumed.hf if framework == "hf" else run.resumed.lightning
    found = [d for d in resumed.diffs if d.run == name]
    if len(found) != 1:
        raise ReportRefused(f"{run.files['resume'].path}: {framework}.diffs has {len(found)} entries for run {name}")
    return found[0]


def _lossless(
    run: Run, framework: Literal["hf", "lightning"], name: str, field: Literal["max_abs", "final_abs"]
) -> Value:
    d = _diff(run, framework, name)
    value = getattr(d, field)
    if value is None:
        raise ReportRefused(
            f"{run.files['resume'].path}: {framework} run {name} diverged at step {d.diverged_at_step}; a resume without a "
            "lossy codec must not"
        )
    path = f"{run.files['resume'].shown}: {framework}.diffs[run={name}].{field}"
    return Value(Fraction(value), f"{field} of run {name} against {d.against}", (path,))


def _baseline(run: Run, field: Literal["max_abs", "final_abs"]) -> Value:
    values = [_lossless(run, fw, "original_b", field) for fw in ("hf", "lightning")]
    return Value(
        max(Fraction(as_number(v.exact)) for v in values),
        f"max over hf and lightning of {field} of run original_b",
        sum((v.fields for v in values), ()),
    )


def _lossy(run: Run, codec: str, field: Literal["max_abs", "final_abs"]) -> Value:
    d = _diff(run, "hf", codec)
    path = f"{run.files['resume'].shown}: hf.diffs[run={codec}]"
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
        raise ReportRefused(f"{run.files['resume'].path}: {framework}.runs has {len(found)} runs named jabara")
    restored = found[0].restored_state
    path = f"{run.files['resume'].shown}: {framework}.runs[name=jabara].restored_state.{field}"
    return Value(getattr(restored, field), f"restored_state.{field}", (path,))


def _archive_error(run: Run, codec: str, role: str) -> Value:
    (ckpt,) = (c for c in run.resumed.hf.checkpoints if c.arm == codec)
    errors = [a.max_abs_err for a in ckpt.archives if a.role == role]
    if len(errors) != 1 or errors[0] is None:
        raise ReportRefused(f"{run.files['resume'].path}: hf checkpoint {codec} records no error for role {role}")
    path = f"{run.files['resume'].shown}: hf.checkpoints[arm={codec}].archives[role={role}].max_abs_err"
    return Value(Fraction(errors[0]), "max_abs_err the archive recorded", (path,))


def _mean(run: Run, field: str, samples: list[float]) -> Value:
    return Value(
        Fraction(sum(Fraction(s) for s in samples), len(samples)),
        "mean of the samples",
        (f"{run.files['overhead'].shown}: {field}.samples",),
    )


def _save(run: Run, arm: Literal["plain", "jabara"], *, durable: bool) -> Value:
    field = "save_durable_seconds" if durable else "save_blocking_seconds"
    return _mean(run, f"{field}.{arm}", getattr(run.measured, field)[arm].samples)


def _stored_percent(run: Run) -> Value:
    path = run.files["overhead"].path
    archives = one(
        (
            (sum(s.files[f"{n}.jbr"] for n in ORIGINALS), f"{path} save {s.order}")
            for s in run.measured.saves
            if s.arm == "jabara"
        ),
        "archive sizes of the jabara saves",
    )
    originals = one(
        (
            (sum(s.files[n] for n in ORIGINALS), f"{path} save {s.order}")
            for s in run.measured.saves
            if s.arm == "plain"
        ),
        "sizes of the originals of the plain saves",
    )
    formula = f"100 * sum of {', '.join(f'{n}.jbr' for n in ORIGINALS)} of a jabara save / sum of {', '.join(ORIGINALS)} of a plain save"
    return Value(Fraction(100 * archives, originals), formula, (f"{run.files['overhead'].shown}: saves[*].files",))


def _load(run: Run, arm: Literal["plain", "jabara"], state: PageCache) -> Value:
    return _mean(run, f"load_seconds.{state}.{arm}", run.measured.load_seconds[state][arm].samples)


def _quant_codec(run: Run, field: Literal["max_abs", "final_abs"], cfg: ReportConfig) -> Value:
    return _lossy(run, cfg.quant_resume_codec, field)


# Global keys: the measurement conditions, the config, the repository.


def _sections(ctx: Context) -> list[tuple[Any, str]]:
    return [
        (s.report.environment, f"{r.files['compare'].path} step {ckpt.step} {s.name}")
        for r in ctx.compared
        for ckpt in r.compare.checkpoints
        for s in ckpt.sections
    ]


def _with_overhead(ctx: Context) -> list[Run]:
    """The runs that have an overhead result: the overhead machine's keys read these only."""
    return [r for r in ctx.runs if r.overhead is not None]


def _threads(ctx: Context) -> Value:
    values = [(env.threads, where) for env, where in _sections(ctx)]
    values += [(r.compare.config.threads, f"{r.files['compare'].path} config") for r in ctx.compared]
    values += [(r.measured.config.threads, f"{r.files['overhead'].path} config") for r in _with_overhead(ctx)]
    fields = sum(
        (
            (
                f"{r.files['compare'].shown}: checkpoints[*].sections[*].report.environment.threads",
                f"{r.files['compare'].shown}: config.threads",
                *((f"{r.files['overhead'].shown}: config.threads",) if "overhead" in r.files else ()),
            )
            for r in ctx.compared
        ),
        (),
    )
    return Value(one(values, "thread counts"), "the one value of every thread count", fields)


def _repeats(ctx: Context) -> Value:
    values = [(env.repeats, where) for env, where in _sections(ctx)]
    fields = tuple(
        f"{r.files['compare'].shown}: checkpoints[*].sections[*].report.environment.repeats" for r in ctx.compared
    )
    return Value(one(values, "repeats"), "the one value of every repeats", fields)


def _spin(ctx: Context) -> Value:
    values = [(env.spin_seconds, where) for env, where in _sections(ctx)]
    fields = tuple(
        f"{r.files['compare'].shown}: checkpoints[*].sections[*].report.environment.spin_seconds" for r in ctx.compared
    )
    return Value(Fraction(one(values, "spin lengths")) * 1000, "spin_seconds * 1000", fields)


def _isolation(ctx: Context) -> Value:
    values = [(r.compare.isolation.candidates_per_process, str(r.files["compare"].path)) for r in ctx.compared]
    fields = tuple(f"{r.files['compare'].shown}: isolation.candidates_per_process" for r in ctx.compared)
    return Value(one(values, "candidates per process"), "the one value of every candidates_per_process", fields)


def _allocator(ctx: Context, words: Words = ENGLISH) -> Value:
    values = [
        ((r.compare.isolation.allocator, r.compare.isolation.removed_variables), str(r.files["compare"].path))
        for r in ctx.compared
    ]
    allocator, removed = one(values, "allocators")
    text = words.allocator[allocator.libc].format(version=allocator.version)
    if removed:
        text += words.removed.format(names=words.join(removed))
    fields = tuple(f"{r.files['compare'].shown}: isolation.{{allocator,removed_variables}}" for r in ctx.compared)
    return Value(text, "the allocator's words for isolation.allocator, and isolation.removed_variables", fields)


def _cpu(ctx: Context, words: Words = ENGLISH) -> Value:
    values = [((env.cpu_model, env.cpu_count), where) for env, where in _sections(ctx)]
    values += [
        ((r.compare.environment.cpu_model, r.compare.environment.cpu_count), str(r.files["compare"].path))
        for r in ctx.compared
    ]
    model, count = one(values, "CPU models and counts")
    if model is None or count is None:
        raise ReportRefused(
            f"{', '.join(str(r.files['compare'].path) for r in ctx.compared)}: the CPU model or count is unknown"
        )
    fields = sum(
        (
            (
                f"{r.files['compare'].shown}: environment.{{cpu_model,cpu_count}}",
                f"{r.files['compare'].shown}: checkpoints[*].sections[*].report.environment.{{cpu_model,cpu_count}}",
            )
            for r in ctx.compared
        ),
        (),
    )
    return Value(words.cpu.format(model=model, count=count), "cpu_model (cpu_count logical CPUs)", fields)


def _overhead_files(ctx: Context) -> list[ResultFile]:
    return [r.files["overhead"] for r in _with_overhead(ctx)]


def _training_files(ctx: Context) -> list[ResultFile]:
    """The train.json and resume.json of every run, the vision run's train.json included: the training machine's keys
    read these only."""
    return [f for r in ctx.compared for stage, f in r.files.items() if stage in ("train", "resume")]


def _machine_cpu(files: list[ResultFile], what: str, words: Words) -> Value:
    values = [((f.result.environment.cpu_model, f.result.environment.cpu_count), str(f.path)) for f in files]
    model, count = one(values, f"CPU models and counts of {what}")
    if model is None or count is None:
        raise ReportRefused(f"{', '.join(str(f.path) for f in files)}: the CPU model or count is unknown")
    fields = tuple(f"{f.shown}: environment.{{cpu_model,cpu_count}}" for f in files)
    return Value(words.cpu.format(model=model, count=count), "cpu_model (cpu_count logical CPUs)", fields)


def _machine_gpu(files: list[ResultFile], what: str) -> Value:
    values = [((f.result.environment.device, f.result.environment.device_name), str(f.path)) for f in files]
    device, name = one(values, f"devices of {what}")
    if device == "cuda" and name is None:
        raise ReportRefused(f"{', '.join(str(f.path) for f in files)}: a cuda run records no GPU name")
    fields = tuple(f"{f.shown}: environment.{{device,device_name}}" for f in files)
    return Value(name if name is not None else "none", "device_name; none for cpu and mps", fields)


def _overhead_device(ctx: Context) -> Value:
    values = [
        ((r.measured.environment.device, r.measured.environment.device_name), str(r.files["overhead"].path))
        for r in _with_overhead(ctx)
    ]
    device, name = one(values, "devices of the overhead measurements")
    fields = tuple(f"{r.files['overhead'].shown}: environment.{{device,device_name}}" for r in _with_overhead(ctx))
    return Value(device if name is None else f"{device} ({name})", "device (device_name)", fields)


def _overhead_filesystem(ctx: Context) -> Value:
    values = [(r.measured.storage.filesystem, str(r.files["overhead"].path)) for r in _with_overhead(ctx)]
    fields = tuple(f"{r.files['overhead'].shown}: storage.filesystem" for r in _with_overhead(ctx))
    return Value(one(values, "file systems of the overhead measurements"), "storage.filesystem", fields)


def _result_files(ctx: Context) -> list[ResultFile]:
    """Every result file of every run, the vision run's included."""
    return [f for r in ctx.compared for f in r.files.values()]


def _section_fields(ctx: Context, names: str) -> tuple[str, ...]:
    return tuple(
        f"{r.files['compare'].shown}: checkpoints[*].sections[*].report.environment.{names}" for r in ctx.compared
    )


def _python(ctx: Context) -> Value:
    files = _result_files(ctx)
    values = [(f.result.environment.python, str(f.path)) for f in files]
    values += [(env.python, where) for env, where in _sections(ctx)]
    fields = (*(f"{f.shown}: environment.python" for f in files), *_section_fields(ctx, "python"))
    return Value(one(values, "Python versions"), "the one value of every python", fields)


def _os_name(platform: str, machine: str, where: str) -> str:
    """'Linux 6.8.0 (x86_64, glibc 2.39)' from `platform.platform()` 'Linux-6.8.0-151-generic-x86_64-with-glibc2.39'
    and the machine: the system, its release up to the first '-' (a Linux distribution's kernel build after it differs
    between machines of one cluster), the machine, and the C library when the platform names one."""
    system, _, rest = platform.partition("-")
    release = rest.split("-")[0]
    if not system or not release:
        raise ReportRefused(f"{where}: platform {platform!r} is not <system>-<release>[-...]")
    libc = re.search(r"-with-([a-z]+)([\d.]+)$", platform)
    return f"{system} {release} ({machine}" + (f", {libc[1]} {libc[2]}" if libc else "") + ")"


def _os(ctx: Context) -> Value:
    files = _result_files(ctx)
    values = [
        (_os_name(f.result.environment.platform, f.result.environment.machine, str(f.path)), str(f.path))
        for f in files
    ]
    values += [(_os_name(env.platform, env.machine, where), where) for env, where in _sections(ctx)]
    fields = (
        *(f"{f.shown}: environment.{{platform,machine}}" for f in files),
        *_section_fields(ctx, "{platform,machine}"),
    )
    formula = "system release (machine, C library) of every platform, the release up to its first '-'"
    return Value(one(values, "operating systems"), formula, fields)


def _torch(ctx: Context) -> Value:
    """The release without the PEP 440 local label: the label names the build (+cu132 on a GPU machine, +cpu on a CPU
    machine), which differs between the stages' machines while the release is the same."""
    files = _result_files(ctx)
    values = [(f.result.environment.packages["torch"].split("+")[0], str(f.path)) for f in files]
    values += [
        (env.optional_packages["torch"].split("+")[0], where)
        for env, where in _sections(ctx)
        if "torch" in env.optional_packages
    ]
    fields = (
        *(f"{f.shown}: environment.packages.torch" for f in files),
        *_section_fields(ctx, "optional_packages.torch"),
    )
    return Value(
        one(values, "torch versions"), "the one torch version of every result, without its local label", fields
    )


def _commit(ctx: Context) -> Value:
    fields = tuple(f"{file.shown}: environment.git_commit" for r in ctx.compared for file in r.files.values())
    return Value(measured_commit(ctx.runs), "the one git commit of every result", fields)


def extension_lines(text: str) -> dict[str, int]:
    """The checked table of examples/extend/README.md: non-blank lines per example file."""
    table = text.split("<!-- extension-lines -->")[1].split("<!-- /extension-lines -->", maxsplit=1)[0]
    return {m[1]: int(m[3]) for m in re.finditer(r"^\| `(\w+\.py)` \| (.+?) \| (\d+) \|$", table, re.MULTILINE)}


def _loc(ctx: Context, file: str) -> Value:
    commit = measured_commit(ctx.runs)
    lines = extension_lines(committed_file(commit, EXTEND_README).decode("utf-8"))
    if file not in lines:
        raise ReportRefused(f"{EXTEND_README} at {commit}: the extension-lines table has no row {file}")
    where = f"{EXTEND_README}: extension-lines table, row {file}, column Non-blank lines, at {commit}"
    return Value(lines[file], "the table's count", (where,))


@dataclass(frozen=True)
class KeyDef:
    """How one key of the spec is computed. `reads` names what `compute` takes: `global` the `Context`; `pooled` the
    runs the key is over; `vision` the vision run, as a list of one; `resume` and `overhead` (the spec's scope `run`)
    one run that has that stage, and with `config` the report config as `cfg` too. `japanese` computes the key's value
    in Japanese from the same data, for numbers-ja.tex: the paper keys whose value is an English phrase,
    setup-allocator, train-cpu and overhead-cpu."""

    reads: Literal["global", "pooled", "vision", "resume", "overhead"]
    compute: Callable[..., Value]
    japanese: Callable[[Context], Value] | None = None
    config: bool = False


KEYS: dict[str, KeyDef] = {
    "setup-threads": KeyDef("global", _threads),
    "setup-repeats": KeyDef("global", _repeats),
    "setup-cpu": KeyDef("global", _cpu, japanese=partial(_cpu, words=JAPANESE)),
    "setup-spin-ms": KeyDef("global", _spin),
    "setup-candidates-per-process": KeyDef("global", _isolation),
    "setup-allocator": KeyDef("global", _allocator, japanese=partial(_allocator, words=JAPANESE)),
    "setup-commit": KeyDef("global", _commit),
    "setup-os": KeyDef("global", _os),
    "setup-python": KeyDef("global", _python),
    "setup-torch": KeyDef("global", _torch),
    "train-cpu": KeyDef(
        "global",
        lambda ctx: _machine_cpu(_training_files(ctx), "the train and resume stages", ENGLISH),
        japanese=lambda ctx: _machine_cpu(_training_files(ctx), "the train and resume stages", JAPANESE),
    ),
    "train-gpu": KeyDef("global", lambda ctx: _machine_gpu(_training_files(ctx), "the train and resume stages")),
    "overhead-cpu": KeyDef(
        "global",
        lambda ctx: _machine_cpu(_overhead_files(ctx), "the overhead measurements", ENGLISH),
        japanese=lambda ctx: _machine_cpu(_overhead_files(ctx), "the overhead measurements", JAPANESE),
    ),
    "overhead-gpu": KeyDef("global", lambda ctx: _machine_gpu(_overhead_files(ctx), "the overhead measurements")),
    "overhead-device": KeyDef("global", _overhead_device),
    "overhead-filesystem": KeyDef("global", _overhead_filesystem),
    "quant-resume-codec": KeyDef(
        "global",
        lambda ctx: Value(ctx.config.quant_resume_codec, "report config", ("report config: quant_resume_codec",)),
    ),
    "loc-codec": KeyDef("global", partial(_loc, file="codec_with_params.py")),
    "loc-schema": KeyDef("global", partial(_loc, file="custom_schema.py")),
    "loc-assigner": KeyDef("global", partial(_loc, file="custom_assigner.py")),
    "setup-models": KeyDef("pooled", _models_text, japanese=lambda ctx: _models_text(ctx.runs, JAPANESE)),
    "setup-optimizers": KeyDef("pooled", _optimizers_text, japanese=lambda ctx: _optimizers_text(ctx.runs, JAPANESE)),
    "setup-num-runs": KeyDef("pooled", lambda runs: Value(len(runs), "number of runs", ("report config: runs",))),
    "setup-num-checkpoints": KeyDef("pooled", _num_checkpoints),
    "setup-dtypes": KeyDef("pooled", _dtypes_text, japanese=lambda ctx: _dtypes_text(ctx.runs, JAPANESE)),
    "setup-raw-gb": KeyDef("pooled", _raw_gb),
    "setup-train-steps": KeyDef("pooled", _train_steps),
    "setup-dataset": KeyDef("pooled", _dataset),
    "ratio-whole-tarzstd": KeyDef("pooled", _tar_zstd),
    "ratio-whole-best-codec": KeyDef("pooled", _best_codec_value),
    "ratio-whole-best": KeyDef("pooled", partial(_whole, candidate=None)),
    "ratio-whole-zstd": KeyDef("pooled", partial(_whole, candidate="zstd/1")),
    "delta-interval": KeyDef("pooled", _delta_interval),
    "ratio-weight-delta": KeyDef("pooled", _weight_delta),
    "exact-tensors": KeyDef("pooled", partial(_archive_sum, field="identical")),
    "total-tensors": KeyDef("pooled", partial(_archive_sum, field="tensors")),
    "resume-steps": KeyDef(
        "resume",
        lambda run: Value(
            run.resumed.config.resume_steps,
            "config.resume_steps",
            (f"{run.files['resume'].shown}: config.resume_steps",),
        ),
    ),
    "resume-maxdiff-hf": KeyDef("resume", partial(_lossless, framework="hf", name="jabara", field="max_abs")),
    "resume-maxdiff-lightning": KeyDef(
        "resume", partial(_lossless, framework="lightning", name="jabara", field="max_abs")
    ),
    "resume-maxdiff-baseline": KeyDef("resume", partial(_baseline, field="max_abs")),
    "resume-maxdiff-baseline-hf": KeyDef(
        "resume", partial(_lossless, framework="hf", name="original_b", field="max_abs")
    ),
    "resume-maxdiff-baseline-lightning": KeyDef(
        "resume", partial(_lossless, framework="lightning", name="original_b", field="max_abs")
    ),
    "resume-finaldiff-hf": KeyDef("resume", partial(_lossless, framework="hf", name="jabara", field="final_abs")),
    "resume-finaldiff-lightning": KeyDef(
        "resume", partial(_lossless, framework="lightning", name="jabara", field="final_abs")
    ),
    "resume-finaldiff-baseline": KeyDef("resume", partial(_baseline, field="final_abs")),
    "resume-restored-identical-hf": KeyDef("resume", partial(_restored, framework="hf", field="identical")),
    "resume-restored-identical-lightning": KeyDef(
        "resume", partial(_restored, framework="lightning", field="identical")
    ),
    "resume-restored-tensors-hf": KeyDef("resume", partial(_restored, framework="hf", field="tensors")),
    "resume-restored-tensors-lightning": KeyDef("resume", partial(_restored, framework="lightning", field="tensors")),
    "quant-resume-loss-diff": KeyDef("resume", partial(_quant_codec, field="max_abs"), config=True),
    "quant-resume-loss-finaldiff": KeyDef("resume", partial(_quant_codec, field="final_abs"), config=True),
    "quant-resume-maxdiff-linear": KeyDef("resume", partial(_lossy, codec="quant8-linear/1", field="max_abs")),
    "quant-resume-maxdiff-log": KeyDef("resume", partial(_lossy, codec="quant8-log/1", field="max_abs")),
    "quant-resume-finaldiff-linear": KeyDef("resume", partial(_lossy, codec="quant8-linear/1", field="final_abs")),
    "quant-resume-finaldiff-log": KeyDef("resume", partial(_lossy, codec="quant8-log/1", field="final_abs")),
    "quant-resume-err-adam-m-linear": KeyDef(
        "resume", partial(_archive_error, codec="quant8-linear/1", role="adam_m")
    ),
    "quant-resume-err-adam-v-linear": KeyDef(
        "resume", partial(_archive_error, codec="quant8-linear/1", role="adam_v")
    ),
    "quant-resume-err-momentum-linear": KeyDef(
        "resume", partial(_archive_error, codec="quant8-linear/1", role="momentum")
    ),
    "quant-resume-err-adam-m-log": KeyDef("resume", partial(_archive_error, codec="quant8-log/1", role="adam_m")),
    "quant-resume-err-adam-v-log": KeyDef("resume", partial(_archive_error, codec="quant8-log/1", role="adam_v")),
    "quant-resume-err-momentum-log": KeyDef("resume", partial(_archive_error, codec="quant8-log/1", role="momentum")),
    "save-checkpoint-gb": KeyDef(
        "overhead",
        lambda run: Value(
            Fraction(run.measured.raw_tensor_bytes, 10**9),
            "raw_tensor_bytes / 1e9",
            (f"{run.files['overhead'].shown}: raw_tensor_bytes",),
        ),
    ),
    "save-stored-percent": KeyDef("overhead", _stored_percent),
    "save-seconds-plain": KeyDef("overhead", partial(_save, arm="plain", durable=False)),
    "save-seconds-jabara": KeyDef("overhead", partial(_save, arm="jabara", durable=False)),
    "save-seconds-plain-durable": KeyDef("overhead", partial(_save, arm="plain", durable=True)),
    "save-seconds-jabara-durable": KeyDef("overhead", partial(_save, arm="jabara", durable=True)),
    "load-seconds-plain": KeyDef("overhead", partial(_load, arm="plain", state="warm")),
    "load-seconds-jabara": KeyDef("overhead", partial(_load, arm="jabara", state="warm")),
    "load-seconds-plain-cold": KeyDef("overhead", partial(_load, arm="plain", state="cold")),
    "load-seconds-jabara-cold": KeyDef("overhead", partial(_load, arm="jabara", state="cold")),
}

# Vision keys: the pooled keys of a comparison, computed over the vision run alone with the same functions, so a
# vision key and its language-model twin cannot differ in definition.
VISION_TWINS = {
    "vision-num-checkpoints": "setup-num-checkpoints",
    "vision-ratio-whole-best-codec": "ratio-whole-best-codec",
    "vision-ratio-whole-best": "ratio-whole-best",
    "vision-ratio-whole-zstd": "ratio-whole-zstd",
}
KEYS.update({key: replace(KEYS[twin], reads="vision") for key, twin in VISION_TWINS.items()})
