"""Compare every registered codec on every checkpoint of a training run, plus `tar | zstd` on the files as saved.

Each section of a checkpoint is one `jabara.bench.compare` call on the same in-memory tensors, embedded unchanged:

- `lossless`: every registered lossless codec that needs no reference, on every float tensor.
- `quant8`: `quant8-linear/1` and `quant8-log/1` on the optimizer state (every tensor of `optimizer.pt`).
- `delta_prev`, `delta_first`: `xor-delta/1` and `sub-delta/1` against the previous and against the first
  checkpoint. The first checkpoint has neither; the second has only `delta_prev`, because its previous checkpoint
  is the first.
- `bf16_cast`: the lossless codecs on the weights cast to bfloat16 (role `weight_bf16_cast`). It is a cast of the
  saved weights, not a file the training run saved.
"""

from __future__ import annotations

import io
import logging
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field, PositiveInt

from jabara.assign import Assigner
from jabara.bench import BenchReport, candidates_for, compare
from jabara.formats.safetensors import read_safetensors
from jabara.schemas import MuonSchema, OptimizerSchema
from jabara.types import TensorMeta, TensorRecord
from jabara_experiments.common.config import Frozen
from jabara_experiments.common.environment import run_environment
from jabara_experiments.common.results import RunResult, finished, read_result, run_key, write_result
from jabara_experiments.llm.train import MODEL_FILE, OPTIMIZER_FILE, TrainResult, checkpoint_dir, sha256_file

logger = logging.getLogger(__name__)

RESULT_FILE = "compare.json"
FAILED_FILE = "compare.failed.json"
QUANTIZERS = ("quant8-linear/1", "quant8-log/1")
DELTAS = ("xor-delta/1", "sub-delta/1")
# zstd -19 runs once per checkpoint: its size is the point, and one run takes minutes on a 1.6 GB checkpoint.
ZSTD_LEVELS = (3, 19)
TIMED_ZSTD_LEVEL = 3

SectionName = Literal["lossless", "quant8", "delta_prev", "delta_first", "bf16_cast"]


class CompareConfig(Frozen):
    train_result: Path = Field(description="train.json of the training run whose checkpoints are compared.")
    out_dir: Path = Field(description="Directory of compare.json.")
    threads: PositiveInt = Field(description="Thread pool size of jabara.bench.compare and zstd -T.")
    repeats: PositiveInt = Field(description="Timed encode and decode passes per row, and per tar | zstd -3 run.")
    zstd: str = Field(description="zstd command line tool for the tar | zstd baseline.")


class Totals(Frozen):
    """One candidate of one section over all of its roles. Each entry of `encode_seconds_all` is the sum, over the
    roles, of that repeat's seconds; `decode_seconds_all` likewise, `None` when a role's decode failed."""

    candidate: str
    raw_bytes: int
    stored_bytes: int
    encode_seconds_all: list[float]
    decode_seconds_all: list[float] | None
    lossless: bool
    bit_exact: bool


class Section(Frozen):
    name: SectionName
    base_step: int | None
    report: BenchReport
    totals: list[Totals]


class TarZstd(Frozen):
    """`tar` of the two checkpoint files as saved, piped through the zstd tool. Seconds are wall time of the zstd
    process on the in-memory tar stream, pipes in and out included, one entry per run. `threads` is the `-T` of the
    compression; decompression runs on one thread."""

    level: int
    threads: int
    files_bytes: int
    tar_bytes: int
    stored_bytes: int
    encode_seconds_all: list[float]
    decode_seconds_all: list[float]
    bit_exact: bool


class CheckpointComparison(Frozen):
    step: int
    sections: list[Section]
    tar_zstd: list[TarZstd]


class CompareResult(RunResult):
    """`zstd_version` is what `zstd --version` printed and `zstd_sha256` the SHA-256 of the executable it ran."""

    config: CompareConfig
    train: TrainResult
    zstd_version: str
    zstd_sha256: str
    checkpoints: list[CheckpointComparison]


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


def bf16_cast(weights: list[TensorRecord]) -> list[TensorRecord]:
    """FP32 weights cast to bfloat16 (round to nearest even), role `weight_bf16_cast`."""
    import torch

    out = []
    for r in weights:
        if r.meta.dtype != "float32":
            raise ValueError(f"{r.meta.name}: expected float32, got {r.meta.dtype}")
        cast = torch.from_numpy(np.frombuffer(r.data, dtype="<f4").copy()).to(torch.bfloat16)
        meta = TensorMeta(name=r.meta.name, dtype="bfloat16", shape=r.meta.shape, role="weight_bf16_cast")
        out.append(TensorRecord(meta, cast.view(torch.int16).numpy()))
    return out


def totals(report: BenchReport) -> list[Totals]:
    out = []
    for candidate in dict.fromkeys(r.candidate for r in report.rows):
        rows = [r for r in report.rows if r.candidate == candidate]
        decodes = [r.decode_seconds_all for r in rows if r.decode_seconds_all is not None]
        out.append(
            Totals(
                candidate=candidate,
                raw_bytes=sum(r.raw_bytes for r in rows),
                stored_bytes=sum(r.stored_bytes for r in rows),
                encode_seconds_all=[sum(s) for s in zip(*(r.encode_seconds_all for r in rows))],
                decode_seconds_all=[sum(s) for s in zip(*decodes)] if len(decodes) == len(rows) else None,
                lossless=all(r.lossless for r in rows),
                bit_exact=all(r.bit_exact for r in rows),
            )
        )
    return out


def _tar(src: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name in (MODEL_FILE, OPTIMIZER_FILE):
            tar.add(src / name, arcname=f"{src.name}/{name}")
    return buf.getvalue()


def _zstd(cmd: list[str], data: bytes) -> tuple[bytes, float]:
    start = time.perf_counter()
    out = subprocess.run(cmd, input=data, capture_output=True, check=True).stdout
    return out, time.perf_counter() - start


def tar_zstd(src: Path, cfg: CompareConfig) -> list[TarZstd]:
    tar = _tar(src)
    rows = []
    for level in ZSTD_LEVELS:
        runs = cfg.repeats if level == TIMED_ZSTD_LEVEL else 1
        encoded = [_zstd([cfg.zstd, f"-{level}", f"-T{cfg.threads}", "-q", "-c"], tar) for _ in range(runs)]
        payload = encoded[0][0]
        if any(p != payload for p, _ in encoded):
            raise RuntimeError(f"{src}: zstd -{level} output differs between runs")
        decoded = [_zstd([cfg.zstd, "-d", "-q", "-c"], payload) for _ in range(runs)]
        rows.append(
            TarZstd(
                level=level,
                threads=cfg.threads,
                files_bytes=sum((src / n).stat().st_size for n in (MODEL_FILE, OPTIMIZER_FILE)),
                tar_bytes=len(tar),
                stored_bytes=len(payload),
                encode_seconds_all=[s for _, s in encoded],
                decode_seconds_all=[s for _, s in decoded],
                bit_exact=all(out == tar for out, _ in decoded),
            )
        )
    return rows


def _section(name: SectionName, base_step: int | None, report: BenchReport) -> Section:
    logger.info("  %s done", name)
    return Section(name=name, base_step=base_step, report=report, totals=totals(report))


def compare_checkpoint(train: TrainResult, index: int, cfg: CompareConfig) -> CheckpointComparison:
    """All sections and the tar | zstd baseline for checkpoint `index` of `train`."""
    out_dir, optimizer = train.config.out_dir, train.config.optimizer
    steps = [c.step for c in train.checkpoints]
    src = checkpoint_dir(out_dir, steps[index])
    logger.info("step %d", steps[index])
    records = checkpoint_records(src, optimizer)
    weights = [r for r in records if r.meta.role == "weight"]
    # (section, tensors, candidates, index of the base checkpoint)
    plan: list[tuple[SectionName, list[TensorRecord], dict[str, Assigner], int | None]] = [
        ("lossless", records, candidates_for(), None),
        ("quant8", [r for r in records if r.meta.role != "weight"], candidates_for(QUANTIZERS), None),
    ]
    if index >= 1:
        plan.append(("delta_prev", records, candidates_for(DELTAS), index - 1))
    if index >= 2:
        plan.append(("delta_first", records, candidates_for(DELTAS), 0))
    plan.append(("bf16_cast", bf16_cast(weights), candidates_for(), None))
    sections = []
    for name, tensors, candidates, base_index in plan:
        base = (
            None if base_index is None else checkpoint_records(checkpoint_dir(out_dir, steps[base_index]), optimizer)
        )
        report = compare(tensors, candidates, base=base, threads=cfg.threads, repeats=cfg.repeats)
        sections.append(_section(name, None if base_index is None else steps[base_index], report))
    return CheckpointComparison(step=steps[index], sections=sections, tar_zstd=tar_zstd(src, cfg))


def failures(ckpt: CheckpointComparison) -> list[str]:
    """What makes a comparison unusable: a lossless row that is not bit-exact, a failed decode, a delta tensor that
    fell back to a non-delta codec, or a tar | zstd round trip that changed the bytes."""
    rows = [(s.name, r) for s in ckpt.sections for r in s.report.rows]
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
    bad += [f"step {ckpt.step} tar | zstd -{t.level}: round trip differs" for t in ckpt.tar_zstd if not t.bit_exact]
    return bad


def _which(command: str) -> Path:
    found = shutil.which(command)
    if found is None:
        raise FileNotFoundError(f"{command}: not found on PATH")
    return Path(found).resolve()


def _verify_checkpoints(train: TrainResult, train_result: Path) -> None:
    for c in train.checkpoints:
        for f in c.files:
            path = checkpoint_dir(train.config.out_dir, c.step) / f.name
            if sha256_file(path) != f.sha256:
                raise RuntimeError(
                    f"{path}: SHA-256 differs from the one in {train_result}; it changed after training"
                )


def run_compare(cfg: CompareConfig) -> CompareResult:
    """Compare every checkpoint of `cfg.train_result` and write `compare.json` in `cfg.out_dir`. Skipped when that file
    records the same run key: config, code, and the SHA-256 of every checkpoint file. The checkpoint files are checked
    against `train.json` before and after the measurement. When `failures` finds anything, it removes `compare.json`,
    writes `compare.failed.json` instead, and raises `RuntimeError`."""
    train = read_result(cfg.train_result, TrainResult)
    environment = run_environment("cpu", None)
    zstd_version = subprocess.run([cfg.zstd, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    zstd_sha256 = sha256_file(_which(cfg.zstd))
    key = run_key(
        cfg,
        environment,
        sha256_file(cfg.train_result),
        *(f.sha256 for c in train.checkpoints for f in c.files),
        zstd_version,
        zstd_sha256,
    )
    path, failed = cfg.out_dir / RESULT_FILE, cfg.out_dir / FAILED_FILE
    done = finished(path, CompareResult, key)
    if done is not None:
        return done
    _verify_checkpoints(train, cfg.train_result)
    checkpoints = [compare_checkpoint(train, i, cfg) for i in range(len(train.checkpoints))]
    _verify_checkpoints(train, cfg.train_result)
    result = CompareResult(
        run_key=key,
        environment=environment,
        config=cfg,
        train=train,
        zstd_version=zstd_version,
        zstd_sha256=zstd_sha256,
        checkpoints=checkpoints,
    )
    bad = [b for c in result.checkpoints for b in failures(c)]
    if bad:
        path.unlink(missing_ok=True)
        write_result(failed, result)
        raise RuntimeError("compare failed:\n" + "\n".join(bad))
    failed.unlink(missing_ok=True)
    write_result(path, result)
    return result
