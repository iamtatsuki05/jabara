"""Time candidates in fresh processes, one candidate and one timed pass per process, and merge the processes'
reports into one `BenchReport` (see `Isolation`). Run as `python -m jabara_experiments.llm.isolation`, it is one
such process."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Literal, NoReturn

import numpy as np
from pydantic import TypeAdapter, ValidationError

import jabara
from jabara.bench import OPTIONAL_PACKAGES, SPIN_SECONDS, WARMUP_PASSES, BenchReport, BenchRow, candidates_for, compare
from jabara.container import CHUNK_SIZE
from jabara.types import TensorMeta, TensorRecord, as_memoryview
from jabara_experiments.common.config import Frozen

TIMINGS = {"encode_seconds", "encode_seconds_all", "decode_seconds", "decode_seconds_all"}
METAS: TypeAdapter[list[TensorMeta]] = TypeAdapter(list[TensorMeta])


class Allocator(Frozen):
    """The C library whose memory allocator the isolated processes ran with, as each of them reports it: `glibc` with
    the version `platform.libc_ver()` reports on Linux; `macOS` with the macOS version `platform.mac_ver()` reports,
    whose allocator is the system allocator of libSystem (`platform.libc_ver()` names no C library there); `unknown`
    with an empty version on any other system."""

    libc: Literal["glibc", "macOS", "unknown"]
    version: str


class Isolation(Frozen):
    """How the seconds of the sections were taken. Each timed pass ran in a fresh process of its own, started with the
    interpreter that runs the stage: one `jabara.bench.compare` call with one candidate (`candidates_per_process`) and
    `repeats=1`, on the checkpoint's tensors that the process reads into memory of its own from a file the stage
    writes. No candidate shares a process, a heap, or a thread pool with another. A section's processes run one at a
    time in `repeats` rounds; a round runs every candidate once, in the section's order in even rounds and reversed in
    odd rounds, as `jabara.bench.compare` orders its timed rounds, so a drift in the machine's speed spreads over the
    candidates. `allocator` is the allocator every process reported. It runs with its default settings: the processes
    get no variable that glibc's or the macOS allocator reads (`MALLOC_*`, `GLIBC_TUNABLES`, `Malloc*`) and no preload
    variable (`LD_PRELOAD`, `DYLD_INSERT_LIBRARIES`), whose library could replace the allocator; `removed_variables`
    names those that were set where the stage ran. The stage refuses to run when `/etc/ld.so.preload` lists a library,
    which the loader would preload into every process."""

    candidates_per_process: Literal[1]
    allocator: Allocator
    removed_variables: list[str]


class _Measurement(Frozen):
    """What one isolated process measures: `candidate` alone on the tensors in `records`, against those in `base`, as
    the timed pass of round `round`."""

    records: Path
    base: Path | None
    candidate: str
    threads: int
    round: int


class _Measured(Frozen):
    """What an isolated process prints: the `_Measurement` it read, the candidates its one `compare` call ran, the
    allocator it ran with, and the report of that call."""

    job: _Measurement
    candidates: list[str]
    allocator: Allocator
    report: BenchReport


def write_records(path: Path, records: list[TensorRecord]) -> Path:
    """The bytes of `records` one after another in `path`, and their metadata in `path` with the suffix `.json`."""
    path.with_suffix(".json").write_text(METAS.dump_json([r.meta for r in records]).decode())
    with path.open("wb") as f:
        for r in records:
            f.write(as_memoryview(r.data))
    return path


def read_records(path: Path) -> list[TensorRecord]:
    """The records `write_records` wrote, each read into a new array of this process."""
    out = []
    with path.open("rb") as f:
        for meta in METAS.validate_json(path.with_suffix(".json").read_bytes()):
            data = np.empty(meta.nbytes, dtype=np.uint8)
            if f.readinto(data.data) != meta.nbytes:
                raise ValueError(f"{path}: {meta.name} is truncated")
            out.append(TensorRecord(meta, data))
    return out


def _measure_alone() -> None:
    """The body of an isolated process: read a `_Measurement` on stdin, print a `_Measured` on stdout."""
    job = _Measurement.model_validate_json(sys.stdin.read())
    base = None if job.base is None else read_records(job.base)
    candidates = candidates_for([job.candidate])
    report = compare(read_records(job.records), candidates, base=base, threads=job.threads, repeats=1)
    sys.stdout.write(
        _Measured(job=job, candidates=list(candidates), allocator=allocator(), report=report).model_dump_json()
    )


# The variables glibc's allocator (`MALLOC_*`, `GLIBC_TUNABLES`) and the macOS allocator (`Malloc*`) read.
ALLOCATOR_VARIABLES = ("MALLOC_", "GLIBC_TUNABLES", "Malloc")
PRELOAD_VARIABLES = ("LD_PRELOAD", "DYLD_INSERT_LIBRARIES")
LD_SO_PRELOAD = Path("/etc/ld.so.preload")


def allocator() -> Allocator:
    lib, version = platform.libc_ver()
    if lib == "glibc":
        return Allocator(libc="glibc", version=version)
    if sys.platform == "darwin":
        return Allocator(libc="macOS", version=platform.mac_ver()[0])
    return Allocator(libc="unknown", version="")


def _refuse_ld_so_preload() -> None:
    if LD_SO_PRELOAD.is_file() and (listed := LD_SO_PRELOAD.read_text().split()):
        raise RuntimeError(
            f"{LD_SO_PRELOAD} lists {' '.join(listed)}: the loader preloads it into every isolated process, where it "
            "can replace the memory allocator they are timed with, and the result would name the C library's "
            "allocator; remove it and run again"
        )


# What an isolated process gets of this process's environment, nothing else (no token, no allocator or preload
# variable): PATH
# (`jabara.bench` runs `sysctl` to name the CPU on macOS), TMPDIR (Python's temporary directory), PYTHONPATH and
# LD_LIBRARY_PATH (where this interpreter finds its modules and shared libraries, so the process runs the same code),
# and the variables that size and place the thread pools of OpenMP, MKL, OpenBLAS, Accelerate, and numexpr. It also
# gets PYTHONUTF8=1, so what it prints is UTF-8 whatever the locale.
CHILD_VARIABLES = ("PATH", "TMPDIR", "PYTHONPATH", "LD_LIBRARY_PATH")
THREAD_VARIABLES = ("OMP_", "KMP_", "MKL_", "OPENBLAS_", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_")


def child_environment() -> dict[str, str]:
    _refuse_ld_so_preload()
    passed = {k: v for k, v in os.environ.items() if k in CHILD_VARIABLES or k.startswith(THREAD_VARIABLES)}
    return {**passed, "PYTHONUTF8": "1"}


def isolation() -> Isolation:
    _refuse_ld_so_preload()
    removed = sorted(k for k in os.environ if k.startswith(ALLOCATOR_VARIABLES) or k in PRELOAD_VARIABLES)
    return Isolation(candidates_per_process=1, allocator=allocator(), removed_variables=removed)


def expected_environment(threads: int) -> dict[str, object]:
    """The `BenchEnvironment` fields every process must report as this process computes them: the same code, the same
    interpreter and packages, one timed pass after the warm-up, and the spin and chunks of this `jabara.bench`."""
    return {
        "jabara": jabara.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "threads": threads,
        "repeats": 1,
        "warmup_passes": WARMUP_PASSES,
        "spin_seconds": SPIN_SECONDS,
        "chunk_size": CHUNK_SIZE,
        "numpy": metadata.version("numpy"),
        "zstandard": metadata.version("zstandard"),
    }


# The other fields: `cpu_model` must be the same in every process (the OS reports it, so this process does not compute
# it); each process reads its own `load_average_1m`, and loads the optional packages its candidate needs, whose
# versions must be the installed ones.
SAME_IN_EVERY_PROCESS = {"cpu_model"}
PER_PROCESS = {"load_average_1m", "optional_packages"}


def check_measured(measured: _Measured, job: _Measurement, roles: dict[str, int], where: str) -> None:
    """Refuse a process's report that is not what `job` asked for: another job, a `compare` call or rows of a candidate
    other than `job.candidate` alone, roles other than those of `roles` in their order, raw bytes other than those
    `roles` maps them to, more or fewer than one timed pass per row, another allocator than this process's, an
    environment field other than `expected_environment`, or an optional package of another version than the installed
    one. `where` names the process in the message."""

    def refuse(field: str, got: object, expected: object) -> NoReturn:
        raise RuntimeError(f"{where}: {field} is {got!r}, expected {expected!r}")

    for field, expected in job.model_dump().items():
        if getattr(measured.job, field) != getattr(job, field):
            refuse(f"job.{field}", getattr(measured.job, field), expected)
    env = measured.report.environment.model_dump()
    for field, expected in expected_environment(job.threads).items():
        if env[field] != expected:
            refuse(f"environment.{field}", env[field], expected)
    for package, got in env["optional_packages"].items():
        expected = metadata.version(package) if package in OPTIONAL_PACKAGES else None
        if got != expected:
            refuse(f"environment.optional_packages.{package}", got, expected)
    if measured.allocator != (expected_allocator := allocator()):
        refuse("allocator", measured.allocator, expected_allocator)
    if measured.candidates != [job.candidate]:
        refuse("candidates", measured.candidates, [job.candidate])
    rows = measured.report.rows
    if (candidates := list(dict.fromkeys(r.candidate for r in rows))) != [job.candidate]:
        refuse("rows[*].candidate", candidates, [job.candidate])
    if (got_roles := [r.role for r in rows]) != list(roles):
        refuse("rows[*].role", got_roles, list(roles))
    for row in rows:
        if row.raw_bytes != roles[row.role]:
            refuse(f"rows[{row.role}].raw_bytes", row.raw_bytes, roles[row.role])
        for field in ("encode_seconds_all", "decode_seconds_all"):
            samples = getattr(row, field)
            if samples is not None and len(samples) != 1:
                raise RuntimeError(f"{where}: rows[{row.role}].{field} has {len(samples)} entries, expected 1")


CHILD = [sys.executable, "-m", __name__]
# A process reads its tensors once and codes them about five times. Ten minutes for its start, plus two seconds per MB
# (0.5 MB/s, far below any codec), is long enough on a loaded machine; a process that takes longer has hung.
TIMEOUT_START_SECONDS = 600.0
TIMEOUT_SECONDS_PER_BYTE = 2e-6


def child_timeout(nbytes: int) -> float:
    """How long a process that reads `nbytes` of tensors may run."""
    return TIMEOUT_START_SECONDS + nbytes * TIMEOUT_SECONDS_PER_BYTE


def _run_child(job: _Measurement, where: str) -> str:
    """What the isolated process that measures `job` prints. It is killed when it runs longer than `child_timeout`
    allows, and when this process stops on an exception, `SIGINT` and `SIGTERM` included (`compare.run_compare`)."""
    nbytes = sum(p.stat().st_size for p in (job.records, job.base) if p is not None)
    timeout = child_timeout(nbytes)
    try:
        done = subprocess.run(
            CHILD,
            input=job.model_dump_json(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=child_environment(),
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(
            f"{where}: no report after {timeout:.0f} s, the limit for {nbytes} bytes of tensors "
            f"({TIMEOUT_START_SECONDS:.0f} s + {TIMEOUT_SECONDS_PER_BYTE} s per byte); the process was killed"
        ) from e
    if done.returncode:
        raise RuntimeError(f"{where}: the isolated process exited with {done.returncode}:\n{done.stderr}")
    return done.stdout


def compare_isolated(
    records: Path, base: Path | None, candidates: list[str], threads: int, repeats: int
) -> BenchReport:
    """`candidates` on the records in the file `records` (written by `write_records`), each timed pass in a fresh
    process of its own, in the rounds `Isolation` describes, merged into one report. Each process's report is checked
    against what it was asked for (`check_measured`) before the merge."""
    roles: dict[str, int] = {}
    for meta in METAS.validate_json(records.with_suffix(".json").read_bytes()):
        roles[meta.role] = roles.get(meta.role, 0) + meta.nbytes
    jobs = [
        _Measurement(records=records, base=base, candidate=candidate, threads=threads, round=k)
        for k in range(repeats)
        for candidate in (candidates[::-1] if k % 2 else candidates)
    ]
    children = []
    for i, job in enumerate(jobs, 1):
        where = f"{job.candidate}, round {job.round} (process {i} of {len(jobs)})"
        out = _run_child(job, where)
        try:
            measured = _Measured.model_validate_json(out)
        except ValidationError as e:
            raise RuntimeError(f"{where}: the isolated process printed no valid report: {e}") from e
        check_measured(measured, job, roles, where)
        children.append(measured)
    return merge(children, candidates, repeats)


def merge(children: list[_Measured], candidates: list[str], repeats: int) -> BenchReport:
    """One report from the checked reports of the processes, in run order, as `compare.Section` says. Refuses processes
    that disagree on a field other than the timings and the per-process environment fields, and a row that does not
    hold exactly one timed pass from each of the `repeats` rounds of its candidate."""
    first = children[0].report.environment
    for i, child in enumerate(children[1:], 2):
        env = child.report.environment
        for field in sorted(SAME_IN_EVERY_PROCESS):
            if getattr(env, field) != getattr(first, field):
                raise RuntimeError(
                    f"{child.job.candidate}, round {child.job.round} (process {i} of {len(children)}): "
                    f"environment.{field} is {getattr(env, field)!r}, expected {getattr(first, field)!r} as in "
                    "process 1"
                )
    runs: dict[tuple[str, str], list[tuple[int, int, BenchRow]]] = {}
    for i, child in enumerate(children, 1):
        for row in child.report.rows:
            runs.setdefault((row.candidate, row.role), []).append((i, child.job.round, row))
    roles = [row.role for row in children[0].report.rows]
    rows = []
    for candidate, role in ((c, role) for c in candidates for role in roles):
        samples = runs.pop((candidate, role), [])
        rounds = sorted(k for _, k, _ in samples)
        if rounds != list(range(repeats)):
            raise RuntimeError(
                f"{candidate} {role}: timed passes from rounds {rounds}, expected one from each of rounds 0 to "
                f"{repeats - 1}"
            )
        i0, _, same = samples[0]
        expected = same.model_dump(exclude=TIMINGS)
        for i, k, row in samples[1:]:
            got = row.model_dump(exclude=TIMINGS)
            for field in (f for f in expected if got[f] != expected[f]):
                raise RuntimeError(
                    f"{candidate}, round {k} (process {i} of {len(children)}): rows[{role}].{field} is {got[field]!r}, "
                    f"expected {expected[field]!r} as in process {i0}"
                )
        encode = [row.encode_seconds for _, _, row in samples]
        decode = None if same.decode_seconds is None else [row.decode_seconds for _, _, row in samples]
        timings = {
            "encode_seconds": min(encode),
            "encode_seconds_all": encode,
            "decode_seconds": None if decode is None else min(d for d in decode if d is not None),
            "decode_seconds_all": decode,
        }
        rows.append(BenchRow.model_validate({**same.model_dump(), **timings}))
    if runs:
        raise RuntimeError(f"rows of no requested candidate and role: {sorted(runs)}")
    packages = {k: v for child in children for k, v in child.report.environment.optional_packages.items()}
    environment = first.model_copy(update={"repeats": repeats, "optional_packages": packages})
    return BenchReport(bench=1, environment=environment, rows=rows)


if __name__ == "__main__":
    _measure_alone()
