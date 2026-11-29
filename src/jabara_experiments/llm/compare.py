"""Compare every registered codec on every checkpoint of a training run, plus `tar | zstd` on the files as saved.

Each section of a checkpoint measures its candidates on the same tensors with `jabara.bench.compare`, one candidate per
fresh process and one timed pass per process (see `Isolation`), and embeds the processes' reports merged into one:

- `lossless`: every registered lossless codec that needs no reference, on every float tensor.
- `quant8`: `quant8-linear/1` and `quant8-log/1` on every float tensor, weights and optimizer state.
- `delta_prev`, `delta_first`: `xor-delta/1` and `sub-delta/1` against the previous and against the first
  checkpoint. The first checkpoint has neither; the second has only `delta_prev`, because its previous checkpoint
  is the first.

`archive_checks` writes the checkpoint with each lossless codec through `write_archive` and reads every tensor back
with `Archive.read`, the file path a real save and load take. Apart from the sections, `bf16_cast` is a lossy
transformation: the weights cast to bfloat16, then coded by each lossless codec. Its rows carry the cast's error, say
`lossless: false`, and hold no `BenchReport`, so no lossless row describes them. The bfloat16 cast and the errors over
the trained parameters keep sizes and errors only, and run in this process.
"""

from __future__ import annotations

import filecmp
import logging
import math
import os
import platform
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from importlib import metadata
from pathlib import Path
from typing import Literal, NoReturn

import numpy as np
from pydantic import (
    Field,
    PositiveInt,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    ValidationError,
    model_serializer,
    model_validator,
)

import jabara
from jabara.assign import Assigner
from jabara.bench import OPTIONAL_PACKAGES, SPIN_SECONDS, WARMUP_PASSES, BenchReport, BenchRow, candidates_for, compare
from jabara.container import CHUNK_SIZE, Archive, write_archive
from jabara.errors import JabaraError
from jabara.formats.safetensors import read_safetensors
from jabara.schemas import MuonSchema, OptimizerSchema
from jabara.types import TensorMeta, TensorRecord, as_memoryview
from jabara_experiments.common.config import Frozen
from jabara_experiments.common.environment import run_environment
from jabara_experiments.common.results import (
    RunResult,
    StaleResultError,
    finished,
    read_result,
    run_key,
    sha256_file,
    write_result,
)
from jabara_experiments.llm.train import MODEL_FILE, OPTIMIZER_FILE, TrainResult, checkpoint_dir
from jabara_experiments.vision.train import VisionTrainResult

logger = logging.getLogger(__name__)

RESULT_FILE = "compare.json"
FAILED_FILE = "compare.failed.json"
QUANTIZERS = ("quant8-linear/1", "quant8-log/1")
DELTAS = ("xor-delta/1", "sub-delta/1")
# zstd -19 runs once per checkpoint: its size is the point, and one run takes minutes on a 1.6 GB checkpoint.
ZSTD_LEVELS = (3, 19)
TIMED_ZSTD_LEVEL = 3

# What a training stage writes and this stage reads: it needs `config.out_dir`, `config.optimizer`, `checkpoints`, and
# `covered_files()`, and the layout of `jabara_experiments.llm.train` (`model.safetensors`, `optimizer.pt`).
TrainRun = TrainResult | VisionTrainResult
TRAIN_RUN: TypeAdapter[TrainRun] = TypeAdapter(TrainRun)

SectionName = Literal["lossless", "quant8", "delta_prev", "delta_first"]
CAST_PREFIX = "bf16-cast+"


class CompareConfig(Frozen):
    train_result: Path = Field(description="train.json of the training run whose checkpoints are compared.")
    out_dir: Path = Field(description="Directory of compare.json.")
    threads: PositiveInt = Field(description="Thread pool size of jabara.bench.compare and zstd -T.")
    repeats: PositiveInt = Field(description="Timed encode and decode passes per row, and per tar | zstd -3 run.")
    zstd: str = Field(description="zstd command line tool for the tar | zstd baseline.")


def mb_per_s(raw_bytes: int, seconds: float) -> float:
    """Throughput as the paper defines it: `raw_bytes / seconds / 1e6`, MB being 10^6 bytes as the jabara CLI prints.
    Summed over several rows or checkpoints, both arguments are sums: `mb_per_s(sum(raw), sum(seconds))`."""
    return raw_bytes / seconds / 1e6


class Totals(Frozen):
    """One candidate of one section over all of its roles, one `BenchRow` per role.

    `encode_seconds` is the sum over the rows of each row's `encode_seconds`: the best of `repeats` timed passes of
    the codec's encode over every chunk of the role's tensors, from memory, on the thread pool of `threads` threads.
    It leaves out what `jabara.bench.BenchRow` says a row leaves out (input CRC-32, base decode, check decode, file
    I/O). `encode_mb_per_s` is `mb_per_s(raw_bytes, encode_seconds)`. The decode fields are the same for the codec's
    decode plus the chunk length and CRC-32 checks, and `None` when a row's decode failed. `max_abs_err` is the
    largest of the rows' `max_abs_err` (`None` when a row's decode failed)."""

    candidate: str
    raw_bytes: int
    stored_bytes: int
    encode_seconds: float
    decode_seconds: float | None
    encode_mb_per_s: float
    decode_mb_per_s: float | None
    lossless: bool
    bit_exact: bool
    max_abs_err: float | None

    @model_validator(mode="after")
    def _throughput_follows_its_definition(self) -> Totals:
        decode = None if self.decode_seconds is None else mb_per_s(self.raw_bytes, self.decode_seconds)
        if self.encode_mb_per_s != mb_per_s(self.raw_bytes, self.encode_seconds) or self.decode_mb_per_s != decode:
            raise ValueError(f"{self.candidate}: MB/s differs from mb_per_s(raw_bytes, seconds)")
        return self

    @classmethod
    def of(cls, candidate: str, rows: list[BenchRow]) -> Totals:
        raw = sum(r.raw_bytes for r in rows)
        encode = sum(r.encode_seconds for r in rows)
        decodes = [r.decode_seconds for r in rows]
        decode = None if None in decodes else sum(d for d in decodes if d is not None)
        errors = [r.max_abs_err for r in rows]
        return cls(
            candidate=candidate,
            raw_bytes=raw,
            stored_bytes=sum(r.stored_bytes for r in rows),
            encode_seconds=encode,
            decode_seconds=decode,
            encode_mb_per_s=mb_per_s(raw, encode),
            decode_mb_per_s=None if decode is None else mb_per_s(raw, decode),
            lossless=all(r.lossless for r in rows),
            bit_exact=all(r.bit_exact for r in rows),
            max_abs_err=None if None in errors else max(e for e in errors if e is not None),
        )


class Section(Frozen):
    """`report` merges the reports of the section's processes (see `Isolation`): one row per candidate and role, whose
    `encode_seconds_all` and `decode_seconds_all` hold the timed pass of each process of that candidate in run order,
    and whose other fields every process reported alike (the merge refuses otherwise). Its `environment` is that of the
    processes, which agree on every field but three: `repeats` is the number of processes per candidate, the timed
    passes of each row; `load_average_1m` is that of the first process, read before any candidate ran; and
    `optional_packages` holds every package loaded in any of them."""

    name: SectionName
    base_step: int | None
    report: BenchReport
    totals: list[Totals]


class CastTotals(Frozen):
    """Lossy: the float32 weights cast to bfloat16 (round to nearest even), then coded by the lossless codec named in
    `label`. `raw_bytes` are the bytes of the float32 weights, so `stored_bytes / raw_bytes` compares with the
    quantizer rows. `max_abs_err` is the largest `|bfloat16(w) - w|` over every weight element, in the weights' own
    units: the error of every candidate here, because the coding after the cast is exact (`coding_bit_exact`)."""

    candidate: str
    label: str
    raw_bytes: int
    stored_bytes: int
    lossless: Literal[False]
    max_abs_err: float
    coding_bit_exact: bool


class CastSection(Frozen):
    """One `CastTotals` per lossless codec, measured with `jabara.bench.compare` on the bfloat16 tensors. The
    `BenchReport` of that call is not kept: its rows say `lossless: true` about bytes that are not the weights."""

    totals: list[CastTotals]


class TarZstd(Frozen):
    """`tar` of the two checkpoint files as saved, with modification time, owner, and group zeroed and the members in
    the fixed order `model.safetensors`, `optimizer.pt`, so its bytes depend only on the names and contents of the files.
    It goes through the zstd tool as `tar | zstd` would run it: the tar is a temporary file given to zstd on stdin, so
    zstd sees a stream of unknown size, and zstd writes to a temporary file on stdout. `encode_process_seconds_all`
    holds the wall time of each `zstd -<level> -T<threads>` process from start to exit, `decode_process_seconds_all`
    that of each `zstd -d` (one thread); both files are in the page cache. These
    seconds include starting the process and reading and writing the files, unlike the codec seconds of the sections.
    `bit_exact` is true when every decompressed output equals the tar."""

    level: int
    threads: int
    files_bytes: int
    tar_bytes: int
    stored_bytes: int
    encode_process_seconds_all: list[float]
    decode_process_seconds_all: list[float]
    bit_exact: bool


class ArchiveCheck(Frozen):
    """The checkpoint written with one lossless candidate through `write_archive` and read back with `Archive.read`,
    tensor by tensor. `identical` counts the tensors whose bytes read back equal the original. `errors` names every
    other tensor and why: different bytes, or the error a read raised. A `write_archive` that raised leaves no
    tensor identical. `base_step` is the checkpoint a delta archive refers to (written as a full archive with the
    default assigner)."""

    candidate: str
    base_step: int | None
    tensors: int
    identical: int
    errors: list[str]


class ParameterErrors(Frozen):
    """The largest error of the lossy `weight` rows over the trained parameters alone, for a run whose `weight` role
    also holds tensors that gradients do not train (a vision run: BatchNorm running statistics and step counters). The
    same code as the rows computes it, on the parameters' tensors only: `jabara.bench.compare` with the quantizers
    for `quant8`, and `bf16_cast` for the bfloat16 cast. `quant8` maps each quantizer to the `max_abs_err` of its
    `weight` row restricted to those tensors; `bf16_cast` is the cast's `max_abs_err` over them."""

    tensors: int
    elements: int
    quant8: dict[str, float]
    bf16_cast: float


class CheckpointComparison(Frozen):
    """`dtypes` maps each role to the dtypes of its tensors as stored in the checkpoint files. `weight_parameters` is
    present for a vision run and left out of the JSON otherwise."""

    step: int
    dtypes: dict[str, list[str]]
    sections: list[Section]
    archive_checks: list[ArchiveCheck]
    bf16_cast: CastSection
    tar_zstd: list[TarZstd]
    weight_parameters: ParameterErrors | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_parameters(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        # A language-model comparison keeps the exact JSON it had before this field existed.
        out: dict[str, object] = handler(self)
        if out.get("weight_parameters") is None:
            out.pop("weight_parameters", None)
        return out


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


class CompareResult(RunResult):
    """`train` is the `train.json` it compared (a language-model or a vision run), whose bytes had the SHA-256 `train_sha256`. `zstd_version` is what
    `zstd --version` printed and `zstd_sha256` the SHA-256 of the executable it ran."""

    config: CompareConfig
    train: TrainRun
    train_sha256: str
    zstd_version: str
    zstd_sha256: str
    isolation: Isolation
    checkpoints: list[CheckpointComparison]

    def covered_files(self) -> dict[Path, str]:
        return {self.config.train_result: self.train_sha256, **self.train.covered_files()}


def checkpoint_records(src: Path, optimizer: str) -> list[TensorRecord]:
    """The tensors of a checkpoint directory, named `<file>/<name in file>` as `jabara.files.load_records` names them.
    Weights have the role `weight`; optimizer state takes its role from the optimizer's schema."""
    import torch

    from jabara.torch import tensor_records

    def prefixed(file: str, records: list[TensorRecord]) -> list[TensorRecord]:
        return [TensorRecord(r.meta.model_copy(update={"name": f"{file}/{r.meta.name}"}), r.data) for r in records]

    state = torch.load(src / OPTIMIZER_FILE, map_location="cpu", weights_only=True)
    schema = MuonSchema() if optimizer == "muon" else OptimizerSchema()
    weights = read_safetensors(src / MODEL_FILE)[1]
    return prefixed(MODEL_FILE, weights) + prefixed(OPTIMIZER_FILE, tensor_records(state, schema))


def bf16_cast(weights: list[TensorRecord]) -> tuple[list[TensorRecord], float]:
    """FP32 weights cast to bfloat16 (round to nearest even), role `weight_bf16_cast`, and the largest absolute error
    of the cast over every element."""
    import torch

    out = []
    max_abs_err = 0.0
    for r in weights:
        if r.meta.dtype != "float32":
            raise ValueError(f"{r.meta.name}: expected float32, got {r.meta.dtype}")
        w = torch.from_numpy(np.frombuffer(r.data, dtype="<f4").copy())
        cast = w.to(torch.bfloat16)
        max_abs_err = max(max_abs_err, float((cast.float() - w).abs().max()))
        meta = TensorMeta(name=r.meta.name, dtype="bfloat16", shape=r.meta.shape, role="weight_bf16_cast")
        out.append(TensorRecord(meta, cast.view(torch.int16).numpy()))
    return out, max_abs_err


def cast_section(weights: list[TensorRecord], cfg: CompareConfig) -> CastSection:
    cast, max_abs_err = bf16_cast(weights)
    candidates = {f"{CAST_PREFIX}{codec}": assigner for codec, assigner in candidates_for().items()}
    # One timed pass: the result keeps sizes and exactness, not the seconds.
    report = compare(cast, candidates, threads=cfg.threads, repeats=1)
    out = []
    for candidate in candidates:
        rows = [r for r in report.rows if r.candidate == candidate]
        out.append(
            CastTotals(
                candidate=candidate,
                label=f"cast to bfloat16, then {candidate.removeprefix(CAST_PREFIX)}",
                raw_bytes=sum(r.meta.nbytes for r in weights),
                stored_bytes=sum(r.stored_bytes for r in rows),
                lossless=False,
                max_abs_err=max_abs_err,
                coding_bit_exact=all(r.bit_exact for r in rows),
            )
        )
    logger.info("  bf16_cast done")
    return CastSection(totals=out)


def totals(report: BenchReport) -> list[Totals]:
    candidates = dict.fromkeys(r.candidate for r in report.rows)
    return [Totals.of(c, [r for r in report.rows if r.candidate == c]) for c in candidates]


def _zstd(cmd: list[str], src: Path, out: Path) -> float:
    with src.open("rb") as stdin, out.open("wb") as stdout:
        start = time.perf_counter()
        subprocess.run(cmd, stdin=stdin, stdout=stdout, check=True)
        return time.perf_counter() - start


def _normalised(info: tarfile.TarInfo) -> tarfile.TarInfo:
    # Modification time and owner would make the baseline's size depend on when and by whom the stage ran.
    info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
    return info


def tar_zstd(src: Path, cfg: CompareConfig) -> list[TarZstd]:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cfg.out_dir, prefix=".tar-zstd-") as tmp_dir:
        tmp = Path(tmp_dir)
        tar, payload, other = tmp / "checkpoint.tar", tmp / "checkpoint.tar.zst", tmp / "out"
        with tarfile.open(tar, mode="w", format=tarfile.PAX_FORMAT) as archive:
            for name in (MODEL_FILE, OPTIMIZER_FILE):
                archive.add(src / name, arcname=f"{src.name}/{name}", filter=_normalised)
        rows = []
        for level in ZSTD_LEVELS:
            runs = cfg.repeats if level == TIMED_ZSTD_LEVEL else 1
            compress = [cfg.zstd, f"-{level}", f"-T{cfg.threads}", "-q", "-c"]
            encode = [_zstd(compress, tar, payload)]
            for _ in range(runs - 1):
                encode.append(_zstd(compress, tar, other))
                if not filecmp.cmp(payload, other, shallow=False):
                    raise RuntimeError(f"{src}: zstd -{level} output differs between runs")
            decode, exact = [], True
            for _ in range(runs):
                decode.append(_zstd([cfg.zstd, "-d", "-q", "-c"], payload, other))
                exact = exact and filecmp.cmp(tar, other, shallow=False)
            rows.append(
                TarZstd(
                    level=level,
                    threads=cfg.threads,
                    files_bytes=sum((src / n).stat().st_size for n in (MODEL_FILE, OPTIMIZER_FILE)),
                    tar_bytes=tar.stat().st_size,
                    stored_bytes=payload.stat().st_size,
                    encode_process_seconds_all=encode,
                    decode_process_seconds_all=decode,
                    bit_exact=exact,
                )
            )
    logger.info("  tar_zstd done")
    return rows


def _section(name: SectionName, base_step: int | None, report: BenchReport) -> Section:
    logger.info("  %s done", name)
    return Section(name=name, base_step=base_step, report=report, totals=totals(report))


def archive_checks(
    records: list[TensorRecord],
    base: list[TensorRecord] | None,
    base_step: int | None,
    candidates: dict[str, Assigner],
    tmp: Path,
    threads: int | None = None,
) -> list[ArchiveCheck]:
    """Write `records` with each candidate through `write_archive` in the directory `tmp`, read every tensor back with
    `Archive.read`, and count the tensors whose bytes are unchanged. With `base`, each archive refers to a full archive
    of `base` written with the default assigner."""
    base_path, path = tmp / "base.jbr", tmp / "candidate.jbr"
    out = []
    with ExitStack() as stack:
        base_archive = None
        if base is not None:
            write_archive(base_path, base, threads=threads)
            base_archive = stack.enter_context(Archive.open(base_path))
        for candidate, assigner in candidates.items():
            errors = []
            try:
                write_archive(path, records, assign=assigner, threads=threads, base=base_archive)
            except (JabaraError, ValueError) as e:  # what write_archive documents; counted as not identical
                errors = [f"{r.meta.name}: write_archive raised {type(e).__name__}: {e}" for r in records]
            else:
                with Archive.open(path, base=base_archive) as archive:
                    for r in records:
                        try:
                            if archive.read(r.meta.name, threads=threads) != as_memoryview(r.data):
                                errors.append(f"{r.meta.name}: bytes differ")
                        except (JabaraError, KeyError) as e:  # what Archive.read documents; not identical
                            errors.append(f"{r.meta.name}: {type(e).__name__}: {e}")
                path.unlink()
            out.append(
                ArchiveCheck(
                    candidate=candidate,
                    base_step=base_step,
                    tensors=len(records),
                    identical=len(records) - len(errors),
                    errors=errors,
                )
            )
    base_path.unlink(missing_ok=True)
    return out


def trained_parameter_names(train: TrainRun) -> set[str] | None:
    """The `model.safetensors` tensor names that gradients train, for a run whose `weight` role holds more than that;
    `None` for a language-model run, whose weights are all parameters."""
    if not isinstance(train, VisionTrainResult):
        return None
    from jabara_experiments.vision.train import build_model

    return {f"{MODEL_FILE}/{name}" for name, _ in build_model().named_parameters()}


def parameter_errors(records: list[TensorRecord], names: set[str], cfg: CompareConfig) -> ParameterErrors:
    """The lossy `weight` errors of `records` restricted to the tensors named in `names`."""
    chosen = [r for r in records if r.meta.role == "weight" and r.meta.name in names]
    if len(chosen) != len(names):
        raise ValueError(f"{len(names) - len(chosen)} trained parameters are not float32 weights of the checkpoint")
    report = compare(chosen, candidates_for(QUANTIZERS), threads=cfg.threads, repeats=1)
    return ParameterErrors(
        tensors=len(chosen),
        elements=sum(math.prod(r.meta.shape) for r in chosen),
        quant8={r.candidate: _error(r) for r in report.rows},
        bf16_cast=bf16_cast(chosen)[1],
    )


def _error(row: BenchRow) -> float:
    if row.max_abs_err is None:
        raise RuntimeError(f"{row.candidate} {row.role}: {row.decode_error}")
    return row.max_abs_err


TIMINGS = {"encode_seconds", "encode_seconds_all", "decode_seconds", "decode_seconds_all"}
METAS: TypeAdapter[list[TensorMeta]] = TypeAdapter(list[TensorMeta])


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
    allows, and when this process stops on an exception, `SIGINT` and `SIGTERM` included (`run_compare`)."""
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
    """One report from the checked reports of the processes, in run order, as `Section` says. Refuses processes that
    disagree on a field other than the timings and the per-process environment fields, and a row that does not hold
    exactly one timed pass from each of the `repeats` rounds of its candidate."""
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
    return BenchReport.model_validate({"bench": 1, "environment": environment.model_dump(), "rows": rows})


def compare_checkpoint(train: TrainRun, index: int, cfg: CompareConfig) -> CheckpointComparison:
    """All sections, archive checks, the bfloat16 cast, and the tar | zstd baseline for checkpoint `index` of `train`.
    This process holds no tensor while an isolated process runs: it writes the checkpoint's tensors (and a section's
    base) to files, frees them, and reads them back for the work it does itself. At most the checkpoint's tensors and
    one base checkpoint's tensors are in its memory at once."""
    out_dir, optimizer = train.config.out_dir, train.config.optimizer
    steps = [c.step for c in train.checkpoints]
    src = checkpoint_dir(out_dir, steps[index])
    logger.info("step %d", steps[index])
    records = checkpoint_records(src, optimizer)
    dtypes: dict[str, set[str]] = {}
    for meta in [r.meta for r in records]:
        dtypes.setdefault(meta.role, set()).add(meta.dtype)
    # (section, candidates, index of the base checkpoint)
    plan: list[tuple[SectionName, dict[str, Assigner], int | None]] = [
        ("lossless", candidates_for(), None),
        ("quant8", candidates_for(QUANTIZERS), None),
    ]
    if index >= 1:
        plan.append(("delta_prev", candidates_for(DELTAS), index - 1))
    if index >= 2:
        plan.append(("delta_first", candidates_for(DELTAS), 0))
    sections, checks = [], []
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cfg.out_dir, prefix=".archives-") as tmp:
        records_file = write_records(Path(tmp) / "records", records)
        del records
        for name, candidates, base_index in plan:
            base_step = None if base_index is None else steps[base_index]
            base_file = None
            if base_step is not None:
                base_file = write_records(
                    Path(tmp) / "base", checkpoint_records(checkpoint_dir(out_dir, base_step), optimizer)
                )
            report = compare_isolated(records_file, base_file, list(candidates), cfg.threads, cfg.repeats)
            sections.append(_section(name, base_step, report))
            if name in ("lossless", "delta_prev"):
                base = None if base_file is None else read_records(base_file)
                checks += archive_checks(
                    read_records(records_file), base, base_step, candidates, Path(tmp), cfg.threads
                )
                del base
                logger.info("  %s archive checks done", name)
        records = read_records(records_file)
    # The bfloat16 cast is defined for float32 only: a vision checkpoint's integer `num_batches_tracked` counters
    # (role `weight`, as safetensors names them) are not cast.
    cast = cast_section([r for r in records if r.meta.role == "weight" and r.meta.dtype == "float32"], cfg)
    parameters = trained_parameter_names(train)
    weight_parameters = None if parameters is None else parameter_errors(records, parameters, cfg)
    del records
    return CheckpointComparison(
        step=steps[index],
        dtypes={role: sorted(d) for role, d in sorted(dtypes.items())},
        sections=sections,
        archive_checks=checks,
        bf16_cast=cast,
        tar_zstd=tar_zstd(src, cfg),
        weight_parameters=weight_parameters,
    )


def failures(ckpt: CheckpointComparison) -> list[str]:
    """What makes a comparison unusable: a lossless row that is not bit-exact, a failed decode, a delta tensor that
    fell back to a non-delta codec, a bfloat16 cast whose coding changed the cast bytes, a tar | zstd round trip that
    changed the bytes, or a tensor that did not read back identical from its archive."""
    rows: list[tuple[str, BenchRow]] = [(s.name, r) for s in ckpt.sections for r in s.report.rows]
    bad = [
        f"step {ckpt.step} {s} {r.candidate} {r.role}: not bit-exact"
        for s, r in rows
        if r.lossless and not r.bit_exact
    ]
    bad += [f"step {ckpt.step} {s} {r.candidate} {r.role}: {r.decode_error}" for s, r in rows if r.decode_error]
    bad += [
        f"step {ckpt.step} {s} {r.candidate} {r.role}: {r.fallback_tensors} fallback tensors"
        for s, r in rows
        if r.fallback_tensors
    ]
    bad += [
        f"step {ckpt.step} {t.candidate}: coding not bit-exact"
        for t in ckpt.bf16_cast.totals
        if not t.coding_bit_exact
    ]
    bad += [f"step {ckpt.step} tar | zstd -{t.level}: round trip differs" for t in ckpt.tar_zstd if not t.bit_exact]
    bad += [f"step {ckpt.step} archive {a.candidate}: {e}" for a in ckpt.archive_checks for e in a.errors]
    return bad


def _which(command: str) -> Path:
    found = shutil.which(command)
    if found is None:
        raise FileNotFoundError(f"{command}: not found on PATH")
    return Path(found).resolve()


@contextmanager
def _signals_raise() -> Iterator[None]:
    """`SIGINT` raises `KeyboardInterrupt` and `SIGTERM` raises `SystemExit(143)` in this process, so that a signal
    unwinds like any error: `subprocess.run` kills the running isolated process and the temporary directories with
    the records files are removed. Without this, `SIGTERM` would end this process alone."""

    def stop(signum: int, frame: object) -> None:
        raise KeyboardInterrupt if signum == signal.SIGINT else SystemExit(128 + signum)

    previous = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)


def run_compare(cfg: CompareConfig) -> CompareResult:
    """Compare every checkpoint of `cfg.train_result` and write `compare.json` in `cfg.out_dir`. Skipped when that file
    records the same run key (config, environment identity, the SHA-256 of `train.json`, and the zstd tool) and its
    covered files are unchanged; otherwise `compare.json` and `compare.failed.json` are deleted before the run. The
    checkpoint files are checked against `train.json` before and after the measurement. When `failures` finds
    anything, it writes `compare.failed.json` instead of `compare.json` and raises `RuntimeError`."""
    path, failed = cfg.out_dir / RESULT_FILE, cfg.out_dir / FAILED_FILE
    train_sha256 = sha256_file(cfg.train_result)
    train = read_result(cfg.train_result, TRAIN_RUN)
    environment = run_environment("cpu", None)
    zstd_version = subprocess.run([cfg.zstd, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    zstd_sha256 = sha256_file(_which(cfg.zstd))
    key = run_key(cfg, environment, train_sha256, zstd_version, zstd_sha256)
    done = finished(path, CompareResult, key)
    if done is not None:
        return done
    failed.unlink(missing_ok=True)
    isolated = isolation()
    with _signals_raise():
        checkpoints = [compare_checkpoint(train, i, cfg) for i in range(len(train.checkpoints))]
    result = CompareResult(
        run_key=key,
        environment=environment,
        config=cfg,
        train=train,
        train_sha256=train_sha256,
        zstd_version=zstd_version,
        zstd_sha256=zstd_sha256,
        isolation=isolated,
        checkpoints=checkpoints,
    )
    if stale := result.stale_files():
        raise StaleResultError("inputs changed during the comparison:\n" + "\n".join(stale))
    bad = [b for c in result.checkpoints for b in failures(c)]
    if bad:
        write_result(failed, result)
        raise RuntimeError("compare failed:\n" + "\n".join(bad))
    write_result(path, result)
    return result


if __name__ == "__main__":
    _measure_alone()
