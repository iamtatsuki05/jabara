"""What compression costs inside a real Hugging Face `Trainer`: the wall time of its checkpoint save and of a resume's
checkpoint loading, with and without `jabara.hf.attach`.

One `Trainer` trains `train_result`'s config for `train_steps` steps (see `frameworks.py`) and then saves the same
in-memory state `saves` times per arm, in the order plain, jabara, jabara, plain, plain, jabara, ..., into
`work_dir`, the storage measured. A save sample's `blocking_seconds` is the wall time of one
`Trainer._save_checkpoint` call, the method the `Trainer` calls for a checkpoint and `attach` wraps, so the time
training waits: the `Trainer`'s own serialisation of the model, optimizer, scheduler, RNG and trainer state, and with
`attach` also the compression of `model.safetensors` and `optimizer.pt`, the fsync and verification of every
archive, and the deletion of the originals. Its `durable_seconds` runs from the same start to the end of an fsync of
every file of the checkpoint and of its directory, in both arms: the plain `Trainer` returns with its files in the
page cache, while `attach` has already fsynced its archives. Each save writes a new directory (the previous save's
was moved aside), and `os.sync()` before it writes every dirty page to storage, so no sample pays for another's
writeback. One untimed save per arm runs before the samples, so no arm's first sample pays for a first call.

A load sample resumes a fresh `Trainer` from the last checkpoint of its arm and times the two loaders `attach`
wraps, `_load_from_checkpoint` (the weights) and `_load_optimizer_and_scheduler`, with `attach` including the
restore of the originals from the archives and their deletion. Before each sample, `page_cache` sets the state of the
checkpoint's files in the page cache: `warm` reads every file once, `cold` runs `os.sync()` and drops every file's
pages with `posix_fadvise(POSIX_FADV_DONTNEED)` (Linux). `resident_fraction` is the fraction of those pages that
`mincore(2)` then reports in the page cache. `mincore` sees only this node's page cache, so on a network file system
(`NETWORK_FILESYSTEMS`) a server can still serve the pages from its own: there `cold` is refused before anything
runs. On `cuda` every timed call ends with `torch.cuda.synchronize()`.
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, PositiveInt, field_validator, model_validator

from jabara.files import load_records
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
from jabara_experiments.llm.train import TrainResult, _deterministic_cuda, _tokens

if TYPE_CHECKING:
    import torch

    from jabara_experiments.llm.frameworks import HFRun

logger = logging.getLogger(__name__)

RESULT_FILE = "overhead.json"
FAILED_FILE = "overhead.failed.json"
ORIGINALS = ("model.safetensors", "optimizer.pt")

Arm = Literal["plain", "jabara"]
PageCache = Literal["warm", "cold"]
# One untimed save and one untimed load per arm before the samples, so the first sample of neither arm pays for what
# the first call in a process costs (imports, allocator growth, page faults).
WARMUP: list[tuple[None, Arm]] = [(None, "plain"), (None, "jabara")]
# File systems whose data a server caches out of this node's sight, as /proc/mounts names them; `fuse.*` too.
NETWORK_FILESYSTEMS = frozenset(
    {"nfs", "nfs4", "cifs", "smb3", "smbfs", "lustre", "gpfs", "beegfs", "ceph", "glusterfs", "9p", "afs", "fuse"}
)


class OverheadConfig(Frozen):
    train_result: Path = Field(description="train.json of the training run whose config, data, and model are used.")
    out_dir: Path = Field(description="Directory of overhead.json.")
    work_dir: Path = Field(
        description="Directory of the checkpoints the stage saves and loads: the storage measured. `$NAME` and "
        "`${NAME}` are replaced by environment variables; an unset or empty one is refused."
    )
    train_steps: PositiveInt = Field(description="Steps trained before the saves, so the optimizer state is real.")
    saves: int = Field(ge=2, description="Timed saves per arm.")
    loads: int = Field(ge=2, description="Timed loads per arm and page cache state.")
    threads: PositiveInt = Field(description="threads passed to jabara.hf.attach.")
    page_cache: list[PageCache] = Field(
        min_length=1, description="Page cache states of the load samples: `warm`, and `cold` (Linux only)."
    )

    @field_validator("work_dir", mode="before")
    @classmethod
    def _expand_variables(cls, value: object) -> object:
        return _expand(value) if isinstance(value, str) else value


def _expand(value: str) -> str:
    def variable(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        if not os.environ.get(name):
            raise ValueError(f"{name} is not set or is empty; it names the directory {value!r} measures")
        return os.environ[name]

    return re.sub(r"\$(?:\{(\w+)\}|(\w+))", variable, value)


class Seconds(Frozen):
    """`samples` in the order they ran, their mean, sample standard deviation, minimum, and maximum."""

    samples: list[float]
    mean: float
    stdev: float
    min: float
    max: float

    @classmethod
    def of(cls, samples: list[float]) -> Seconds:
        return cls(
            samples=samples,
            mean=statistics.fmean(samples),
            stdev=statistics.stdev(samples),
            min=min(samples),
            max=max(samples),
        )


class SaveSample(Frozen):
    """`blocking_seconds` is the time `Trainer._save_checkpoint` blocked; `durable_seconds` the time from its start to
    the end of an fsync of every file of the checkpoint and its directory. `files` maps every file of the checkpoint
    the save wrote to its size in bytes."""

    order: int
    arm: Arm
    blocking_seconds: float
    durable_seconds: float
    files: dict[str, int]


class LoadSample(Frozen):
    """`seconds` is `model_seconds + optimizer_seconds`. `loaded_state_sha256` is `frameworks.state_sha256` of the
    model and optimizer after the load."""

    order: int
    arm: Arm
    page_cache: PageCache
    resident_fraction: float | None
    seconds: float
    model_seconds: float
    optimizer_seconds: float
    loaded_state_sha256: str


class Storage(Frozen):
    """Where the checkpoints were written: `work_dir` resolved, and the mount point, file system type, and device
    (the mount's source, such as `/dev/nvme0n1p1`, or `server:/export` for NFS) of the mount on the same device
    number, as `/proc/mounts` (Linux) or `mount` (macOS) lists it. The APFS volumes of one macOS container share a
    device number, so there the mount can be another volume of the same container."""

    path: Path
    mount_point: str
    filesystem: str
    device: str

    @property
    def network(self) -> bool:
        return self.filesystem in NETWORK_FILESYSTEMS or self.filesystem.startswith("fuse.")


class OverheadResult(RunResult):
    """`raw_tensor_bytes` is the size of the tensors of `model.safetensors` and `optimizer.pt`, as
    `jabara.files.load_records` reads them from a checkpoint. `save_blocking_seconds`, `save_durable_seconds`, and
    `load_seconds` summarise the samples of each arm."""

    config: OverheadConfig
    train: TrainResult
    train_sha256: str
    storage: Storage
    saved_state_sha256: str
    raw_tensor_bytes: int
    saves: list[SaveSample]
    loads: list[LoadSample]
    save_blocking_seconds: dict[Arm, Seconds]
    save_durable_seconds: dict[Arm, Seconds]
    load_seconds: dict[PageCache, dict[Arm, Seconds]]

    def covered_files(self) -> dict[Path, str]:
        return {self.config.train_result: self.train_sha256}

    @model_validator(mode="after")
    def _summaries_follow_from_the_samples(self) -> OverheadResult:
        if (self.save_blocking_seconds, self.save_durable_seconds) != save_summaries(self.saves):
            raise ValueError("save_blocking_seconds or save_durable_seconds differ from the summary of the samples")
        if self.load_seconds != load_summary(self.loads):
            raise ValueError("load_seconds differ from the summary of the samples")
        return self


def save_summaries(samples: list[SaveSample]) -> tuple[dict[Arm, Seconds], dict[Arm, Seconds]]:
    """The summaries of `blocking_seconds` and of `durable_seconds`, per arm."""
    arms: tuple[Arm, Arm] = ("plain", "jabara")
    blocking = {arm: Seconds.of([s.blocking_seconds for s in samples if s.arm == arm]) for arm in arms}
    durable = {arm: Seconds.of([s.durable_seconds for s in samples if s.arm == arm]) for arm in arms}
    return blocking, durable


def load_summary(samples: list[LoadSample]) -> dict[PageCache, dict[Arm, Seconds]]:
    modes = dict.fromkeys(s.page_cache for s in samples)
    return {
        mode: {
            arm: Seconds.of([s.seconds for s in samples if s.page_cache == mode and s.arm == arm])
            for arm in ("plain", "jabara")
        }
        for mode in modes
    }


def alternating(n: int) -> list[Arm]:
    """`n` samples per arm: plain, jabara, then jabara, plain, and so on, so a drift in time hits both arms alike."""
    pairs: list[list[Arm]] = [["plain", "jabara"] if i % 2 == 0 else ["jabara", "plain"] for i in range(n)]
    return [arm for pair in pairs for arm in pair]


def storage(path: Path) -> Storage:
    path = path.resolve()
    mounts: list[tuple[str, str, str]] = []
    if Path("/proc/mounts").exists():
        for line in Path("/proc/mounts").read_text(encoding="utf-8").splitlines():
            source, point, fstype = line.split()[:3]
            mounts.append((point.replace("\\040", " "), fstype, source))
    else:
        out = subprocess.run(["mount"], capture_output=True, text=True, check=True).stdout
        mounts += [(m[2], m[3], m[1]) for m in re.finditer(r"^(.+?) on (.+?) \(([^,)]+)", out, re.MULTILINE)]
    # By device, not by path prefix: macOS firmlinks /Users into /System/Volumes/Data, which no prefix of the path
    # names.
    device = path.stat().st_dev
    same = [m for m in mounts if _device(m[0]) == device]
    if not same:
        raise RuntimeError(f"{path}: no listed mount has its device {device}, so its file system type is unknown")
    point, fstype, source = max(same, key=lambda m: (Path(m[0]) in (path, *path.parents), len(m[0])))
    return Storage(path=path, mount_point=point, filesystem=fstype, device=source)


def _device(path: str) -> int | None:
    try:
        return os.stat(path).st_dev
    except OSError:
        return None


def resident_fraction(paths: list[Path]) -> float | None:
    """The fraction of the pages of `paths` that `mincore(2)` reports in the page cache; `None` where the C library
    has no `mincore`. Mapping a file without touching it reads no page."""
    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, "mincore"):
        return None
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    resident = total = 0
    for path in paths:
        size = path.stat().st_size
        if size == 0:
            continue
        pages = -(-size // mmap.PAGESIZE)
        vec = (ctypes.c_ubyte * pages)()
        with path.open("rb") as f:
            addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, f.fileno(), 0)
            if addr in (None, ctypes.c_void_p(-1).value):
                raise OSError(ctypes.get_errno(), f"mmap {path}")
            try:
                if libc.mincore(addr, size, vec) != 0:
                    raise OSError(ctypes.get_errno(), f"mincore {path}")
            finally:
                libc.munmap(addr, size)
        resident += sum(b & 1 for b in bytes(vec))
        total += pages
    return resident / total if total else None


def set_page_cache(paths: list[Path], mode: PageCache) -> None:
    if mode == "warm":
        for path in paths:
            with path.open("rb") as f:
                while f.read(16 << 20):
                    pass
        return
    if sys.platform != "linux":
        raise RuntimeError("page_cache 'cold' drops pages with posix_fadvise, which needs Linux")
    os.sync()
    for path in paths:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def _sync_files(directory: Path) -> None:
    for path in sorted(directory.iterdir()):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _timed(fn: Callable[..., Any], seconds: list[float], device: str) -> Callable[..., Any]:
    import torch

    def call(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        out = fn(*args, **kwargs)
        if device == "cuda":
            torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
        return out

    return call


def measure_saves(cfg: OverheadConfig, run: HFRun, root: Path, device: str) -> list[SaveSample]:
    """The save samples, after one untimed save per arm (`WARMUP`); the last checkpoint of each arm stays in
    `root / "checkpoints" / arm`."""
    import torch

    from jabara.hf import attach, detach

    trainer = run.trainer
    written = root / "trainer" / f"checkpoint-{cfg.train_steps}"
    samples = []
    for order, arm in [*WARMUP, *enumerate(alternating(cfg.saves))]:
        if arm == "jabara":
            attach(trainer, threads=cfg.threads)
        else:
            detach(trainer)
        os.sync()
        start = time.perf_counter()
        trainer._save_checkpoint(trainer.model, None)
        if device == "cuda":
            torch.cuda.synchronize()
        blocking = time.perf_counter() - start
        _sync_files(written)
        durable = time.perf_counter() - start
        files = {p.name: p.stat().st_size for p in sorted(written.iterdir())}
        if order is not None:
            sample = SaveSample(order=order, arm=arm, blocking_seconds=blocking, durable_seconds=durable, files=files)
            samples.append(sample)
            logger.info("save %d %s: %.3f s blocking, %.3f s durable", order, arm, blocking, durable)
        kept = root / "checkpoints" / arm
        shutil.rmtree(kept, ignore_errors=True)
        kept.parent.mkdir(parents=True, exist_ok=True)
        written.rename(kept)
    detach(trainer)
    return samples


def _load(
    cfg: OverheadConfig, train: TrainResult, tokens: torch.Tensor, root: Path, arm: Arm, mode: PageCache, name: str
) -> tuple[float | None, float, float, str]:
    """One resume from the arm's checkpoint: the resident fraction before it, the seconds of the two loaders, and the
    SHA-256 of the state it loaded."""
    from jabara.hf import attach
    from jabara_experiments.llm.frameworks import HFRun, free_memory

    checkpoint = root / "checkpoints" / arm
    run = HFRun(train.config, tokens, cfg.train_steps + 1, root / "runs" / name)
    if arm == "jabara":
        attach(run.trainer, threads=cfg.threads)
    model_seconds: list[float] = []
    optimizer_seconds: list[float] = []
    for method, seconds in (
        ("_load_from_checkpoint", model_seconds),
        ("_load_optimizer_and_scheduler", optimizer_seconds),
    ):
        setattr(run.trainer, method, _timed(getattr(run.trainer, method), seconds, train.config.device))
    files = sorted(p for p in checkpoint.iterdir() if p.is_file())
    set_page_cache(files, mode)
    fraction = resident_fraction(files)
    run.trainer.train(resume_from_checkpoint=str(checkpoint))
    sha256 = run.loaded.sha256
    if len(model_seconds) != 1 or len(optimizer_seconds) != 1 or sha256 is None:
        raise RuntimeError(f"load {name}: {len(model_seconds)} weight and {len(optimizer_seconds)} optimizer loads")
    del run
    free_memory()
    return fraction, model_seconds[0], optimizer_seconds[0], sha256


def measure_loads(cfg: OverheadConfig, train: TrainResult, tokens: torch.Tensor, root: Path) -> list[LoadSample]:
    """The load samples, after one untimed load per arm (`WARMUP`) in the first page cache state."""
    for _, arm in WARMUP:
        _load(cfg, train, tokens, root, arm, cfg.page_cache[0], f"warmup-{arm}")
    samples = []
    order = 0
    for mode in cfg.page_cache:
        for arm in alternating(cfg.loads):
            fraction, model_seconds, optimizer_seconds, sha256 = _load(cfg, train, tokens, root, arm, mode, str(order))
            samples.append(
                LoadSample(
                    order=order,
                    arm=arm,
                    page_cache=mode,
                    resident_fraction=fraction,
                    seconds=model_seconds + optimizer_seconds,
                    model_seconds=model_seconds,
                    optimizer_seconds=optimizer_seconds,
                    loaded_state_sha256=sha256,
                )
            )
            logger.info("load %d %s %s: %.3f s, %s resident", order, mode, arm, samples[-1].seconds, fraction)
            order += 1
    return samples


def failures(result: OverheadResult) -> list[str]:
    """What makes the measurement wrong: a plain save that wrote an archive or lacks an original, a jabara save that
    left an original or lacks an archive, a load that restored a state other than the one saved, a `warm` load with
    a page of its checkpoint not cached, or a `cold` load with any page of its checkpoint still cached (or no
    `mincore` to tell)."""
    bad = []
    for s in result.saves:
        originals = [name for name in ORIGINALS if name in s.files]
        archives = [name for name in ORIGINALS if f"{name}.jbr" in s.files]
        expected = (list(ORIGINALS), []) if s.arm == "plain" else ([], list(ORIGINALS))
        if (originals, archives) != expected:
            bad.append(f"save {s.order} {s.arm}: originals {originals}, archives of {archives}")
    for load in result.loads:
        if load.loaded_state_sha256 != result.saved_state_sha256:
            bad.append(f"load {load.order} {load.arm}: loaded another state")
        fraction = load.resident_fraction
        if load.page_cache == "warm" and fraction not in (None, 1.0):
            bad.append(f"load {load.order} {load.arm}: warm with {fraction} of its pages cached")
        if load.page_cache == "cold" and fraction != 0.0:
            bad.append(
                f"load {load.order} {load.arm}: cold, but {fraction} of its pages were still cached after "
                f"posix_fadvise on {result.storage.filesystem} at {result.storage.path}; the sample is not cold"
            )
    return bad


def run_overhead(cfg: OverheadConfig) -> OverheadResult:
    """Measure as the module docstring says and write `overhead.json` in `cfg.out_dir`. Raises `ValueError` before
    anything runs for `cold` on a network file system or off Linux. Skipped when that file records the same run key
    (config, environment identity, and the SHA-256 of `train.json`) and `train.json` is unchanged; otherwise
    `overhead.json`, `overhead.failed.json`, and `cfg.work_dir / "hf"` are deleted before the run. When `failures`
    finds anything, it writes `overhead.failed.json` instead and raises `RuntimeError`."""
    train_sha256 = sha256_file(cfg.train_result)
    train = read_result(cfg.train_result, TrainResult)
    t = train.config
    if cfg.train_steps + 1 > t.steps:
        raise ValueError(f"train_steps + 1 passes step {t.steps}, the last step of {cfg.train_result}")
    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    where = storage(cfg.work_dir)
    if "cold" in cfg.page_cache and where.network:
        raise ValueError(
            f"page_cache 'cold': work_dir {where.path} is on {where.filesystem} ({where.device}), a network file "
            "system, where mincore sees only this node's page cache and cannot verify that the server dropped the "
            "pages; set work_dir to node-local storage"
        )
    if "cold" in cfg.page_cache and sys.platform != "linux":
        raise ValueError("page_cache 'cold' drops pages with posix_fadvise, which needs Linux")
    if t.device == "cuda":
        _deterministic_cuda()
    path, failed = cfg.out_dir / RESULT_FILE, cfg.out_dir / FAILED_FILE
    environment = run_environment(t.device, t.seed)
    key = run_key(cfg, environment, train_sha256)
    done = finished(path, OverheadResult, key)
    if done is not None:
        return done
    failed.unlink(missing_ok=True)
    root = cfg.work_dir / "hf"
    shutil.rmtree(root, ignore_errors=True)
    from jabara_experiments.llm.frameworks import HFRun, free_memory

    tokens, _ = _tokens(t)
    run = HFRun(t, tokens, cfg.train_steps, root / "trainer")
    run.trainer.train()
    saved_state = run.state_sha256()
    saves = measure_saves(cfg, run, root, t.device)
    del run
    free_memory()
    raw = {arm: sum(r.meta.nbytes for r in load_records(root / "checkpoints" / arm)) for arm in ("plain", "jabara")}
    if raw["plain"] != raw["jabara"]:
        raise RuntimeError(f"the checkpoints hold different tensors: {raw}")
    loads = measure_loads(cfg, train, tokens, root)
    if run_environment(t.device, t.seed).identity() != environment.identity():
        raise RuntimeError("the environment changed during the run, a determinism switch or the thread count included")
    blocking, durable = save_summaries(saves)
    result = OverheadResult(
        run_key=key,
        environment=environment,
        config=cfg,
        train=train,
        train_sha256=train_sha256,
        storage=where,
        saved_state_sha256=saved_state,
        raw_tensor_bytes=raw["plain"],
        saves=saves,
        loads=loads,
        save_blocking_seconds=blocking,
        save_durable_seconds=durable,
        load_seconds=load_summary(loads),
    )
    if stale := result.stale_files():
        raise StaleResultError("inputs changed during the run:\n" + "\n".join(stale))
    bad = failures(result)
    if bad:
        write_result(failed, result)
        raise RuntimeError("overhead failed:\n" + "\n".join(bad))
    write_result(path, result)
    return result
