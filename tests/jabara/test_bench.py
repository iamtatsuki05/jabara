from __future__ import annotations

import importlib.metadata
import itertools
import json
import platform
import subprocess
import sys
import threading
import time
import tracemalloc
import types
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError
from safetensors.numpy import save_file

from jabara import bench
from jabara.assign import Assigner, CodecChoice, DefaultAssigner, RoleAssigner, UniformAssigner
from jabara.bench import WARMUP_PASSES, BenchReport, BenchRow, CandidateSkippedWarning, candidates_for, compare
from jabara.cli import main
from jabara.codecs import Codec, get_codec, register_codec, registry
from jabara.container import CHUNK_SIZE
from jabara.errors import MissingBaseError, MissingDependencyError, UnsupportedDtypeError
from jabara.types import TensorMeta, TensorRecord, as_memoryview
from tests.jabara.conftest import make_record, require_zipnn
from tests.jabara.threadcodecs import ThreadsInside


@register_codec
class FlipsOnDecode(Codec):
    """Claims to be lossless, but decoding corrupts the first byte."""

    id = "test-flip/1"
    lossless = True

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        out = bytearray(payload)
        if out:
            out[0] ^= 1
        return bytes(out)


@register_codec
class ZeroesTheLowBit(Codec):
    """Honestly lossy: clears the lowest bit of every byte."""

    id = "test-lowbit/1"
    lossless = False

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        return bytes(b & 0xFE for b in data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        return bytes(payload)


@register_codec
class RandomizesTheLowBit(Codec):
    """Lossy with a random encode (stochastic rounding): the payload differs from call to call, but decoding one
    payload always gives the same bytes, as DESIGN.md requires of a lossy codec.
    """

    id = "test-random-lowbit/1"
    lossless = False
    rng = np.random.default_rng(0)

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        noise = self.rng.integers(0, 2, len(data), dtype=np.uint8)
        return bytes((np.frombuffer(data, dtype=np.uint8) & 0xFE) | noise)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        return bytes(payload)


@register_codec
class TagsItsPayload(Codec):
    """Lossless; the payload starts with the codec's own `tag`, and decoding a payload with another tag raises."""

    id = "test-tagged/1"
    lossless = True

    class Params(BaseModel, frozen=True, extra="forbid"):
        tag: int = 0

    params: Params

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        return bytes([self.params.tag]) + bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        if payload[0] != self.params.tag:
            raise RuntimeError(f"tag {self.params.tag} decoded a payload tagged {payload[0]}")
        return bytes(payload[1:])


def uniform(codec_id: str) -> Assigner:
    return UniformAssigner(CodecChoice(codec_id=codec_id))


def tensors() -> list[TensorRecord]:
    return [
        make_record("w1", "float32", (700,), seed=1, role="weight"),
        make_record("w2", "bfloat16", (301,), seed=2, role="weight"),
        make_record("m", "float32", (500,), seed=3, role="adam_m"),
    ]


def test_one_row_per_candidate_and_role() -> None:
    cands = {"default": DefaultAssigner(), "zstd": uniform("zstd/1"), "raw": uniform("raw/1")}
    report = compare(tensors(), cands, threads=2, repeats=2)
    assert {(r.candidate, r.role) for r in report.rows} == {(c, role) for c in cands for role in ("weight", "adam_m")}
    by = {(r.candidate, r.role): r for r in report.rows}
    assert by["raw", "weight"].raw_bytes == 700 * 4 + 301 * 2 == by["raw", "weight"].stored_bytes
    assert by["raw", "adam_m"].raw_bytes == 2000
    assert by["default", "adam_m"].stored_bytes < 2000
    for r in report.rows:
        assert r.lossless
        assert r.bit_exact
        assert r.max_abs_err == 0.0
        assert r.encode_seconds > 0
        assert r.decode_seconds is not None
        assert r.decode_seconds > 0
    assert report.bench == 1
    assert report.environment.repeats == 2
    assert report.environment.threads == 2


def test_report_round_trips_through_json() -> None:
    report = compare(tensors(), {"default": DefaultAssigner()})
    assert BenchReport.model_validate_json(report.model_dump_json()) == report


def test_broken_lossless_codec_is_not_trusted() -> None:
    report = compare(tensors(), {"good": DefaultAssigner(), "bad": uniform("test-flip/1")})
    rows = {(r.candidate, r.role): r for r in report.rows}
    assert all(rows["good", role].bit_exact for role in ("weight", "adam_m"))
    for role in ("weight", "adam_m"):
        assert rows["bad", role].lossless  # what the codec claims
        assert not rows["bad", role].bit_exact  # what decoding shows


def test_failed_decode_reports_no_decode_time() -> None:
    # A decode that stops at the first bad chunk is fast; a time for it would rank the broken codec first.
    row = compare(one_chunk(), {"bad": uniform("test-flip/1")}, repeats=2).rows[0]
    assert row.decode_seconds is None
    assert row.decode_seconds_all is None
    assert row.decode_error is not None
    assert "checksum mismatch" in row.decode_error
    assert not row.bit_exact
    assert row.max_abs_err is None
    assert BenchRow.model_validate_json(row.model_dump_json()) == row
    with pytest.raises(ValidationError, match="decode_seconds exactly when"):
        BenchRow.model_validate({**row.model_dump(), "decode_seconds": 0.01})


def test_lossy_candidate_error_is_recomputed() -> None:
    recs = [make_record("w", "float32", (400,), seed=4, role="weight")]
    row = compare(recs, {"lowbit": uniform("test-lowbit/1")}).rows[0]
    original = np.frombuffer(bytes(recs[0].data), dtype="<f4")
    cleared = (np.frombuffer(bytes(recs[0].data), dtype=np.uint8) & 0xFE).tobytes()
    expected = float(np.abs(original.astype(np.float64) - np.frombuffer(cleared, dtype="<f4")).max())
    assert not row.lossless
    assert not row.bit_exact
    assert row.max_abs_err == expected > 0


def test_quant_candidates_report_their_error() -> None:
    require_zipnn()
    recs = [make_record("w", "float32", (400,), seed=4, role="weight")]
    rows = compare(recs, {"q": uniform("quant8-linear/1"), "z": uniform("zipnn/1")}).rows
    q, z = rows
    assert not q.lossless
    assert not q.bit_exact
    assert q.max_abs_err is not None
    assert q.max_abs_err > 0
    assert z.lossless
    assert z.bit_exact


def test_delta_candidates_use_the_base() -> None:
    old = tensors()
    new = []
    for r in old:
        raw = bytearray(bytes(r.data))
        raw[::97] = bytes(len(raw[::97]))
        new.append(TensorRecord(r.meta, bytes(raw)))
    xor = RoleAssigner({}, default=UniformAssigner(CodecChoice(codec_id="xor-delta/1")))
    full = DefaultAssigner()
    report = compare(new, {"xor": xor, "full": full}, base=old)
    by = {(r.candidate, r.role): r for r in report.rows}
    assert all(r.bit_exact for r in report.rows)
    assert by["xor", "adam_m"].stored_bytes < by["full", "adam_m"].stored_bytes


def test_delta_without_base_fails_loudly() -> None:
    with pytest.raises(MissingBaseError):
        compare(tensors(), {"xor": uniform("xor-delta/1")})


def test_repeats_must_be_positive() -> None:
    with pytest.raises(ValueError, match="repeats"):
        compare(tensors(), {"d": DefaultAssigner()}, repeats=0)


# Seconds per chunk of each stage the timed regions must leave out or keep. The stages do not sleep: they wait on a
# clock that the test adds to time.perf_counter, the clock of the report's seconds, so a timed region holds exactly
# the waits inside it, however long the machine oversleeps. Every sum the tests tell apart differs by more than SLACK,
# which covers the real time of the loop around the codec.
ENCODE, DECODE, CHECKSUM, SLACK = 0.08, 0.12, 0.06, 0.045
WAITED = [0.0]


def wait(seconds: float) -> None:
    WAITED[0] += seconds


@register_codec
class Metered(Codec):
    """Lossless identity whose encode and decode each wait a known, different time per chunk."""

    id = "test-metered/1"
    lossless = True

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        wait(ENCODE)
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        wait(DECODE)
        return bytes(payload)


@register_codec
class MeteredLossy(Metered):
    """The same, claiming to be lossy, so the writer's check decodes every chunk once more."""

    id = "test-metered-lossy/1"
    lossless = False


def one_chunk() -> list[TensorRecord]:
    return [make_record("w", "float32", (100,), seed=1, role="weight")]


@pytest.mark.parametrize("codec_id", ["test-metered/1", "test-metered-lossy/1"])
def test_seconds_are_the_codecs_share_and_nothing_else(codec_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # Every CRC-32 waits too. Timing the input checksum or the check decode with the encode, encoding twice, or
    # decoding twice moves a number out of its band. The reader's CRC-32 of each decoded chunk is part of decode.
    crc32 = zlib.crc32
    perf_counter = time.perf_counter

    def slow_crc32(data: memoryview | bytes, value: int = 0) -> int:
        wait(CHECKSUM)
        return crc32(data, value)

    monkeypatch.setattr(zlib, "crc32", slow_crc32)
    monkeypatch.setattr(time, "perf_counter", lambda: perf_counter() + WAITED[0])
    row = compare(one_chunk(), {"m": uniform(codec_id)}, threads=1, repeats=3).rows[0]
    assert ENCODE <= row.encode_seconds < ENCODE + SLACK
    assert row.decode_seconds is not None
    assert DECODE + CHECKSUM <= row.decode_seconds < DECODE + CHECKSUM + SLACK
    assert row.bit_exact
    assert row.check_decode != row.lossless


def test_bench_does_not_touch_the_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    compare(tensors(), {"d": DefaultAssigner()})
    assert list(tmp_path.iterdir()) == []


def test_report_has_no_memory_number_and_leaves_the_callers_tracing_alone() -> None:
    # A tracemalloc peak does not compare codecs (it is mostly the payloads held, misses native memory, and scales
    # with threads), so the report publishes no memory number and compare does not trace.
    tracemalloc.start()
    try:
        bytearray(8 << 20)
        peak = tracemalloc.get_traced_memory()[1]
        report = compare(one_chunk(), {"raw": uniform("raw/1")})
        assert tracemalloc.get_traced_memory()[1] >= peak
    finally:
        tracemalloc.stop()
    assert not any("peak" in key or "memory" in key for key in json.loads(report.model_dump_json())["rows"][0])


def test_environment_records_the_run() -> None:
    env = compare(tensors(), {"d": DefaultAssigner()}, threads=3, repeats=2).environment
    assert (env.threads, env.repeats, env.warmup_passes, env.chunk_size) == (3, 2, 1, 16 << 20)
    assert env.spin_seconds == bench.SPIN_SECONDS == 0.1


LOG: list[tuple[str, int | float]] = []


@register_codec
class LogsItsThread(Codec):
    """Lossless identity that logs ("code", thread ident) for each encode and decode call."""

    id = "test-logs-thread/1"
    lossless = True

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        LOG.append(("code", threading.get_ident()))
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        LOG.append(("code", threading.get_ident()))
        return bytes(payload)


@register_codec
class LogsItsThreadInside(LogsItsThread):
    """The same with threads of its own, so the pool's caller codes every chunk."""

    id = "test-logs-thread-inside/1"

    def with_threads(self, threads: int) -> Codec:
        return LogsItsThreadInside(self.params)


@pytest.mark.parametrize(
    ("codec_id", "threads", "chunks"),
    [
        ("test-logs-thread/1", 1, 3),
        ("test-logs-thread/1", 4, 8),
        ("test-logs-thread/1", 4, 1),
        ("test-logs-thread-inside/1", 4, 8),
    ],
    ids=["one-thread", "pool", "one-chunk", "threads-inside"],
)
def test_threads_that_code_a_timed_pass_spin_right_before_it_and_outside_its_clock(
    codec_id: str, threads: int, chunks: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The clock and the spin are replaced by loggers, so the log holds, in order, every clock reading, every spin
    # with its thread, and every codec call with its thread.
    LOG.clear()
    ticks = itertools.count()
    spun: list[float] = []

    def spin(seconds: float) -> None:
        spun.append(seconds)
        LOG.append(("spin", threading.get_ident()))

    def clock() -> float:
        LOG.append(("clock", 0))
        return float(next(ticks))

    monkeypatch.setattr(bench, "CHUNK_SIZE", 1024)
    monkeypatch.setattr(bench, "SPIN_SECONDS", 0.25)
    monkeypatch.setattr(bench, "_spin", spin)
    monkeypatch.setattr(time, "perf_counter", clock)
    record = make_record("w", "float32", (256 * chunks,), seed=1, role="weight")
    report = compare([record], {"a": uniform(codec_id), "b": uniform(codec_id)}, threads=threads, repeats=2)

    clocks = [i for i, (kind, _) in enumerate(LOG) if kind == "clock"]
    passes = list(
        zip(clocks[::2], clocks[1::2], strict=False)
    )  # (start, stop) of every encode and decode pass, in order
    timed = 2 * 2 * 2  # candidates x repeats x (encode, decode), after one untimed round
    assert len(clocks) == 2 * len(passes)
    assert len(passes) == 2 * 2 * WARMUP_PASSES + timed
    previous_stop = clocks[0] - 1
    for k, (start, stop) in enumerate(passes):
        inside = LOG[start + 1 : stop]
        before = LOG[previous_stop + 1 : start]
        previous_stop = stop
        assert inside
        assert all(kind == "code" for kind, _ in inside)  # the clock times the codec and no spin
        spinners = [who for kind, who in before if kind == "spin"]
        if k < len(passes) - timed:
            assert spinners == []  # the untimed round does not spin
            continue
        assert len(spinners) == len(set(spinners)) == (1 if threads == 1 else threads + 1)
        assert {who for _, who in inside} <= set(spinners)  # every thread that codes the pass has just spun
    assert set(spun) == {0.25}
    assert report.environment.spin_seconds == 0.25
    assert all(t == 1.0 for r in report.rows for t in r.encode_seconds_all + (r.decode_seconds_all or []))


def test_every_thread_spins_busy_at_the_same_time_and_without_holding_the_gil(monkeypatch: pytest.MonkeyPatch) -> None:
    # The real spin on a pool of 2 and the caller. With a switch interval longer than the spin, a spin that held the
    # GIL would keep it until it returned, so the spins would run one after another instead of overlapping. Each
    # thread's CPU time shows that it worked, not slept or returned; the bound is a small share of a core, so a
    # loaded machine still meets it.
    seconds = 0.5
    spans: list[tuple[float, float, float]] = []
    real_spin = bench._spin

    def spin(s: float) -> None:
        start, cpu = time.perf_counter(), time.thread_time()
        real_spin(s)
        spans.append((start, time.perf_counter(), time.thread_time() - cpu))

    monkeypatch.setattr(bench, "SPIN_SECONDS", seconds)
    monkeypatch.setattr(bench, "_spin", spin)
    interval = sys.getswitchinterval()
    sys.setswitchinterval(20 * seconds)
    try:
        with ThreadPoolExecutor(2) as pool:
            bench._load_threads(pool)
    finally:
        sys.setswitchinterval(interval)
    assert len(spans) == 3
    assert max(start for start, _, _ in spans) < min(stop for _, stop, _ in spans)
    assert min(cpu for _, _, cpu in spans) > seconds / 20


# Each fault scenario redefines `on_submit` (what the pool runs for its n-th submission, or raise) or `on_spin`
# (called before the n-th spin, with whether the calling thread spins).
_FAULT_SETUP = """
import _thread, signal, threading, time
from concurrent.futures import ThreadPoolExecutor
from jabara import bench
from jabara.assign import CodecChoice, UniformAssigner
from tests.jabara.conftest import make_record
import tests.jabara.threadcodecs
real_submit, real_spin, submits, spins = ThreadPoolExecutor.submit, bench._spin, [], []
def interrupt():
    # A real SIGINT where a thread can be sent one, which also wakes a wait of the main thread; Windows has no
    # pthread_kill, and interrupt_main runs the same handler in the main thread at its next bytecode.
    if hasattr(signal, "pthread_kill"):
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
    else:
        _thread.interrupt_main(signal.SIGINT)
def on_submit(n, fn):
    return fn
def on_spin(n, caller):
    pass
def submit(self, fn, *a):
    submits.append(fn)
    return real_submit(self, on_submit(len(submits), fn), *a)
def spin(s):
    spins.append(s)
    on_spin(len(spins), threading.current_thread() is threading.main_thread())
    real_spin(s)
"""
_FAULT_RUN = """
ThreadPoolExecutor.submit, bench._spin = submit, spin
try:
    bench.compare([make_record("w", "float32", (1 << 16,))], {"a": UniformAssigner(CodecChoice(codec_id=CODEC))},
                  threads=THREADS, repeats=2)
except BaseException as e:
    print(type(e).__name__)
    print(sorted(t.name for t in threading.enumerate() if t.name.startswith("ThreadPoolExecutor")))
"""
_FAULTS = {
    # The second submission on the new pool, while the first task already waits on the barrier.
    "a-thread-is-refused": (
        "zstd/1",
        4,
        """
def on_submit(n, fn):
    if n == 2:
        raise RuntimeError("can't start new thread")
    return fn
""",
        "RuntimeError",
    ),
    "interrupt-while-submitting": (
        "zstd/1",
        4,
        """
def on_submit(n, fn):
    if n == 2:
        interrupt()
    return fn
""",
        "KeyboardInterrupt",
    ),
    # The first spin task is held back, so the caller waits on the barrier when the interrupt arrives.
    "interrupt-while-waiting": (
        "zstd/1",
        4,
        """
def on_submit(n, fn):
    if n > 1:
        return fn
    threading.Timer(0.2, interrupt).start()
    return lambda *a: (time.sleep(1.0), fn(*a))[1]
""",
        "KeyboardInterrupt",
    ),
    "a-pool-thread-raises-in-its-spin": (
        "zstd/1",
        4,
        """
def on_spin(n, caller):
    if not caller:
        raise ValueError("spin failed")
""",
        "ValueError",
    ),
    # Past the start-up spin (5 spins), the caller is interrupted while the pool's threads spin, and the pool shuts
    # down.
    "interrupt-in-the-callers-spin": (
        "zstd/1",
        4,
        """
def on_spin(n, caller):
    if caller and n > 5:
        interrupt()
""",
        "KeyboardInterrupt",
    ),
    "interrupt-in-the-spin-with-one-thread": (
        "zstd/1",
        1,
        """
def on_spin(n, caller):
    if n == 2:
        interrupt()
""",
        "KeyboardInterrupt",
    ),
    "interrupt-before-a-codec-with-threads-of-its-own": (
        "test-threads-inside/1",
        4,
        """
def on_spin(n, caller):
    if caller and n > 5:
        interrupt()
""",
        "KeyboardInterrupt",
    ),
}


@pytest.mark.parametrize("fault", list(_FAULTS))
def test_an_exception_around_the_spin_ends_compare_with_that_exception_and_the_pool_shut_down(fault: str) -> None:
    # In a process of its own, so that a compare that hangs fails the test at the timeout instead of hanging it.
    codec_id, threads, hook, expected = _FAULTS[fault]
    script = _FAULT_SETUP + hook + _FAULT_RUN.replace("CODEC", repr(codec_id)).replace("THREADS", str(threads))
    root = Path(__file__).resolve().parents[2]
    done = subprocess.run(
        [sys.executable, "-c", script], cwd=root, capture_output=True, text=True, timeout=60, check=False
    )
    assert done.stdout.splitlines() == [expected, "[]"], done.stderr


def test_rows_count_the_tensors_that_fell_back() -> None:
    old = tensors()
    base = [old[0]]  # only w1 has a reference; w2 and m fall back
    xor = UniformAssigner(CodecChoice(codec_id="xor-delta/1", fallback=CodecChoice(codec_id="zstd/1")))
    report = compare(old, {"xor": xor, "full": DefaultAssigner()}, base=base)
    by = {(r.candidate, r.role): r.fallback_tensors for r in report.rows}
    assert by == {("xor", "weight"): 1, ("xor", "adam_m"): 1, ("full", "weight"): 0, ("full", "adam_m"): 0}


@pytest.mark.parametrize("base", [None, [make_record("other", "float32", (700,), seed=1)]], ids=["none", "no-match"])
def test_delta_candidate_with_no_reference_is_an_error(base: list[TensorRecord] | None) -> None:
    # A delta candidate whose every tensor fell back measures the fallback codec, not the delta codec.
    with pytest.raises(MissingBaseError, match="xor-delta/1"):
        compare(tensors(), candidates_for(["xor-delta/1"], with_base=True), base=base)


def test_data_length_must_match_the_metadata() -> None:
    meta = TensorMeta(name="b", dtype="float32", shape=(1000,), role="weight")
    with pytest.raises(ValueError, match="tensor 'b': got 40 bytes, expected 4000"):
        compare([TensorRecord(meta, bytes(40))], {"raw": uniform("raw/1")})


@pytest.mark.usefixtures("no_zipnn")
def test_default_candidates_skip_a_codec_whose_package_is_missing() -> None:
    with pytest.warns(UserWarning, match=r"skipped zipnn/1: .*install the zipnn extra"):
        cands = candidates_for()
    assert "zipnn/1" not in cands
    assert {"raw/1", "zstd/1", "bytegroup-zstd/1"} <= set(cands)
    compare(one_chunk(), {i: cands[i] for i in ("raw/1", "zstd/1")})
    with pytest.raises(MissingDependencyError, match="zipnn"):
        compare(one_chunk(), candidates_for(["zipnn/1"]))


def test_rows_and_environment_record_what_reproduces_them() -> None:
    require_zipnn()
    by_role = RoleAssigner(
        {"adam_m": CodecChoice(codec_id="zstd/1", params={"level": 9})},
        default=UniformAssigner(CodecChoice(codec_id="zipnn/1")),
    )
    recs = [*tensors(), make_record("step", "int64", (1,), role="weight")]
    report = compare(recs, {"mixed": by_role}, threads=1, repeats=3)
    rows = {r.role: r for r in report.rows}
    weight, moment = rows["weight"], rows["adam_m"]
    assert [(c.codec_id, c.params, c.tensors) for c in weight.codecs] == [
        ("zipnn/1", {}, 2),
        ("zstd/1", {"level": 3}, 1),
    ]
    assert [(c.codec_id, c.params, c.tensors) for c in moment.codecs] == [("zstd/1", {"level": 9}, 1)]
    for r in report.rows:
        assert len(r.encode_seconds_all) == 3
        assert r.encode_seconds == min(r.encode_seconds_all)
        assert r.decode_seconds_all is not None
        assert len(r.decode_seconds_all) == 3
        assert r.decode_seconds == min(r.decode_seconds_all)
    env = report.environment
    assert env.machine == platform.machine()
    assert env.cpu_model
    assert set(env.optional_packages) >= {"zipnn", "torch"}
    assert env.optional_packages["zipnn"] == version("zipnn")


def test_rows_say_what_a_real_save_or_load_adds() -> None:
    # The seconds are the codec's alone. A reader of a delta row must know the load first decodes the base tensor,
    # and a reader of a lossy row that the save decodes every chunk once more to check it.
    old = tensors()
    xor = UniformAssigner(CodecChoice(codec_id="xor-delta/1", fallback=CodecChoice(codec_id="zstd/1")))
    cands = {"xor": xor, "quant": uniform("quant8-linear/1"), "plain": DefaultAssigner()}
    report = compare(old, cands, base=[old[0]])  # only w1 has a reference
    by = {(r.candidate, r.role): (r.needs_base, r.check_decode) for r in report.rows}
    assert by == {
        ("xor", "weight"): (True, False),
        ("xor", "adam_m"): (False, False),  # m fell back to zstd/1
        ("quant", "weight"): (False, True),
        ("quant", "adam_m"): (False, True),
        ("plain", "weight"): (False, False),
        ("plain", "adam_m"): (False, False),
    }


CALLS: list[tuple[str, int]] = []


@register_codec
class RecordsCallsA(Codec):
    """Lossless identity that logs each encode call's codec id and chunk length."""

    id = "test-records-a/1"
    lossless = True

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        CALLS.append((self.id, len(data)))
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        return bytes(payload)


@register_codec
class RecordsCallsB(RecordsCallsA):
    id = "test-records-b/1"


def test_every_codec_is_warmed_up_before_the_first_candidate_runs() -> None:
    # The first candidate in a process ran slower than the same codec under a second name, in 10 of 10 runs.
    CALLS.clear()
    record = make_record("w", "float32", (1 << 15,), seed=1, role="weight")  # 128 KiB, one chunk
    compare([record], {"a": uniform("test-records-a/1"), "b": uniform("test-records-b/1")}, threads=2)
    first_full = CALLS.index(("test-records-a/1", record.meta.nbytes))
    warm = CALLS[:first_full]
    assert {codec for codec, _ in warm} == {"test-records-a/1", "test-records-b/1"}
    assert all(0 < n < record.meta.nbytes for _, n in warm)
    assert sum(codec == "test-records-b/1" for codec, _ in warm) >= 2  # spread over both pool threads


EVENTS: list[tuple[str, str]] = []


@register_codec
class LogsEvery(Codec):
    """Lossless identity that logs (codec id, "encode" or "decode") for each call on a whole test tensor."""

    id = "test-logs-a/1"
    lossless = True
    full = 0  # byte length of the test tensor; the warm-up calls on smaller slices are not logged

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        if len(data) == LogsEvery.full:
            EVENTS.append((self.id, "encode"))
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        if len(payload) == LogsEvery.full:
            EVENTS.append((self.id, "decode"))
        return bytes(payload)


@register_codec
class LogsEveryB(LogsEvery):
    id = "test-logs-b/1"


def test_repeats_run_round_robin_across_candidates() -> None:
    EVENTS.clear()
    record = make_record("w", "float32", (1 << 15,), seed=1, role="weight")
    LogsEvery.full = record.meta.nbytes
    a, b = "test-logs-a/1", "test-logs-b/1"
    compare([record], {"a": uniform(a), "b": uniform(b)}, threads=1, repeats=3)
    assert EVENTS[:2] == [(a, "encode"), (b, "encode")]  # the sealing pass of each candidate
    # a warm-up round, then 3 timed rounds: each candidate encodes, then decodes what it just encoded
    forward, reverse = [a, b], [b, a]
    order = forward + forward + reverse + forward  # the order reverses on every other timed round
    assert [codec for codec, _ in EVENTS[2::2]] == order
    assert [codec for codec, _ in EVENTS[3::2]] == order
    assert [op for _, op in EVENTS[2:]] == ["encode", "decode"] * 8


@pytest.mark.parametrize("repeats", [1, 3])
def test_each_candidate_codes_as_often_as_when_it_ran_alone(repeats: int) -> None:
    EVENTS.clear()
    record = make_record("w", "float32", (1 << 15,), seed=1, role="weight")
    LogsEvery.full = record.meta.nbytes
    a, b = "test-logs-a/1", "test-logs-b/1"
    compare([record], {"a": uniform(a), "b": uniform(b)}, threads=1, repeats=repeats)
    for codec in (a, b):
        # one sealing encode, then the warm-up pass and the timed passes
        assert EVENTS.count((codec, "encode")) == 1 + WARMUP_PASSES + repeats
        assert EVENTS.count((codec, "decode")) == WARMUP_PASSES + repeats


def test_rounds_stay_within_each_role() -> None:
    EVENTS.clear()
    weights = make_record("w", "float32", (1 << 15,), seed=1, role="weight")
    LogsEvery.full = weights.meta.nbytes
    cands = {"a": uniform("test-logs-a/1"), "b": uniform("test-logs-b/1")}
    report = compare([weights, make_record("m", "float32", (64,), seed=2, role="adam_m")], cands, repeats=2)
    assert [(r.candidate, r.role) for r in report.rows] == [
        ("a", "weight"),
        ("a", "adam_m"),
        ("b", "weight"),
        ("b", "adam_m"),
    ]


TIMINGS = {"encode_seconds", "encode_seconds_all", "decode_seconds", "decode_seconds_all"}


def test_non_timing_fields_do_not_depend_on_what_else_runs() -> None:
    old = tensors()
    new = []
    for r in old:
        raw = bytearray(bytes(r.data))
        raw[::97] = bytes(len(raw[::97]))
        new.append(TensorRecord(r.meta, bytes(raw)))
    fallback = CodecChoice(codec_id="zstd/1")
    cands: dict[str, Assigner] = {
        "lossless": DefaultAssigner(),
        "lossy": uniform("test-lowbit/1"),
        "delta": UniformAssigner(CodecChoice(codec_id="xor-delta/1", fallback=fallback)),
        "failing": uniform("test-flip/1"),
    }
    base = old[:1]  # only w1 has a reference; the delta candidates code w2 and m with the fallback
    together = compare(new, cands, base=base, threads=2, repeats=3)
    assert len(together.rows) == len(cands) * 2
    for row in together.rows:
        alone = compare(new, {row.candidate: cands[row.candidate]}, base=base, threads=2, repeats=3)
        (match,) = [r for r in alone.rows if r.role == row.role]
        assert row.model_dump(exclude=TIMINGS) == match.model_dump(exclude=TIMINGS)
        assert len(row.encode_seconds_all) == 3
        assert (row.decode_seconds_all is None) == (row.decode_error is not None)
    by = {(r.candidate, r.role): r for r in together.rows}
    assert by["lossy", "weight"].check_decode
    assert by["lossy", "weight"].max_abs_err
    assert by["failing", "weight"].decode_error is not None
    assert not by["failing", "weight"].bit_exact
    assert by["delta", "adam_m"].fallback_tensors == 1
    assert by["lossless", "weight"].bit_exact


def test_one_failing_candidate_leaves_the_others_timed() -> None:
    row_good, row_bad = compare(one_chunk(), {"good": uniform("raw/1"), "bad": uniform("test-flip/1")}, repeats=3).rows
    assert row_bad.decode_error is not None
    assert row_bad.decode_seconds_all is None
    assert row_good.decode_error is None
    assert row_good.decode_seconds_all is not None
    assert len(row_good.decode_seconds_all) == len(row_good.encode_seconds_all) == 3


@pytest.mark.parametrize("threads", [1, 2])
def test_a_lossy_codec_with_a_random_encode_still_decodes(threads: int) -> None:
    (row,) = compare(one_chunk(), {"random": uniform("test-random-lowbit/1")}, threads=threads, repeats=3).rows
    assert row.decode_error is None
    assert row.decode_seconds_all is not None
    assert len(row.decode_seconds_all) == 3
    assert row.max_abs_err is not None
    assert row.max_abs_err > 0


@pytest.mark.parametrize("threads", [1, 2])
def test_each_candidate_decodes_its_own_payloads_even_with_one_codec_id(threads: int) -> None:
    cands = {f"tag{t}": UniformAssigner(CodecChoice(codec_id="test-tagged/1", params={"tag": t})) for t in (1, 2, 3)}
    report = compare(one_chunk(), cands, threads=threads, repeats=3)
    assert [r.candidate for r in report.rows] == list(cands)
    assert all(r.decode_error is None and r.bit_exact for r in report.rows)


def test_a_codec_with_threads_inside_is_measured_with_the_whole_budget() -> None:
    recs = [make_record("w", "float32", (3001,), seed=1, role="weight")]
    ThreadsInside.calls.clear()
    row = compare(recs, {"t": uniform(ThreadsInside.id)}, threads=4).rows[0]
    assert row.bit_exact
    assert set(ThreadsInside.calls) == {(4, threading.get_ident())}


def test_a_loaded_package_without_metadata_does_not_end_the_comparison(monkeypatch: pytest.MonkeyPatch) -> None:
    # A module put in sys.modules by hand, or a package installed without its metadata, has no version to read.
    from_name = importlib.metadata.Distribution.from_name

    def no_zipnn(name: str) -> importlib.metadata.Distribution:
        if name == "zipnn":
            raise importlib.metadata.PackageNotFoundError(name)
        return from_name(name)

    monkeypatch.setattr(importlib.metadata.Distribution, "from_name", staticmethod(no_zipnn))
    monkeypatch.setitem(sys.modules, "zipnn", types.ModuleType("zipnn"))
    report = compare(one_chunk(), {"raw": uniform("raw/1")})
    assert report.rows[0].bit_exact
    assert "zipnn" not in report.environment.optional_packages


class Float32Only(Codec):
    """Lossless identity that takes float32 only, as `zipnn/1` takes no float64; registered by `float32_only`."""

    id = "test-float32-only/1"
    lossless = True
    dtypes = frozenset({"float32"})

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        return bytes(payload)


@pytest.fixture
def float32_only(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setitem(registry._CODECS, Float32Only.id, Float32Only)
    return Float32Only.id


def with_float64() -> list[TensorRecord]:
    return [
        make_record("w", "float32", (700,), seed=1, role="weight"),
        make_record("m", "float32", (500,), seed=3, role="adam_m"),
        make_record("v", "float64", (300,), seed=6, role="adam_v"),
    ]


def test_a_candidate_that_does_not_take_a_dtype_is_left_out_of_that_role_only(float32_only: str) -> None:
    cands = {"f32": uniform(float32_only), "zstd": uniform("zstd/1")}
    with pytest.warns(CandidateSkippedWarning, match=r"^skipped f32 on role adam_v: tensor 'v': .* float64"):
        report = compare(with_float64(), cands)
    assert [(r.candidate, r.role) for r in report.rows] == [
        ("f32", "weight"),
        ("f32", "adam_m"),
        ("zstd", "weight"),
        ("zstd", "adam_m"),
        ("zstd", "adam_v"),
    ]
    assert all(r.bit_exact for r in report.rows)


def test_a_role_that_every_candidate_refuses_has_no_row_and_a_warning_per_candidate(float32_only: str) -> None:
    cands = {"a": uniform(float32_only), "b": uniform(float32_only)}
    with pytest.warns(CandidateSkippedWarning) as caught:
        report = compare(with_float64(), cands)
    assert [str(w.message).split(":")[0] for w in caught] == ["skipped a on role adam_v", "skipped b on role adam_v"]
    assert {r.role for r in report.rows} == {"weight", "adam_m"}


def test_a_candidate_left_out_of_every_role_is_reported_like_one_left_out_of_a_role(float32_only: str) -> None:
    only_float64 = [r for r in with_float64() if r.meta.dtype == "float64"]
    with pytest.warns(CandidateSkippedWarning, match=r"^skipped f32 on role adam_v: tensor 'v'"):
        report = compare(only_float64, {"f32": uniform(float32_only), "zstd": uniform("zstd/1")})
    assert [(r.candidate, r.role) for r in report.rows] == [("zstd", "adam_v")]


def test_a_comparison_with_no_row_at_all_is_an_error(float32_only: str) -> None:
    only_float64 = [r for r in with_float64() if r.meta.dtype == "float64"]
    with pytest.raises(UnsupportedDtypeError, match=r"^no candidate takes any tensor: f32 on role adam_v: tensor 'v'"):
        compare(only_float64, {"f32": uniform(float32_only)})


def one_file(tmp_path: Path, *dtypes: str) -> Path:
    """A safetensors file whose tensors `a.weight`, `b.weight`, ... have `dtypes`; all of them have role weight."""
    path = tmp_path / "model.safetensors"
    save_file({f"{chr(97 + i)}.weight": np.zeros(16, dtype=d) for i, d in enumerate(dtypes)}, str(path))
    return path


WarningFilter = Literal["default", "ignore", "error"]


def bench_command(
    capsys: pytest.CaptureFixture[str], *argv: str, warning_filter: WarningFilter = "default"
) -> tuple[int, str, str]:
    """Run `jabara bench` in this process under `warning_filter`, as `PYTHONWARNINGS` sets it, and return its exit
    status, standard output, and standard error."""
    capsys.readouterr()
    code = 0
    with warnings.catch_warnings():
        warnings.simplefilter(warning_filter)
        try:
            main(["bench", *argv])
        except SystemExit as e:
            code = int(e.code or 0)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.mark.parametrize("warning_filter", ["default", "ignore", "error"])
def test_the_command_names_a_left_out_candidate_in_one_line_whatever_the_warning_filters(
    tmp_path: Path, float32_only: str, capsys: pytest.CaptureFixture[str], warning_filter: WarningFilter
) -> None:
    path = one_file(tmp_path, "<f4", "<f8")
    argv = (str(path), "--json", "--repeats", "1", "--candidates", f"{float32_only},zstd/1")
    code, out, err = bench_command(capsys, *argv, warning_filter=warning_filter)
    assert code == 0
    assert err == (
        f"jabara: skipped {float32_only} on role weight: tensor 'b.weight': codec {float32_only} does not take dtype "
        "float64; it takes float32\n"
    )
    assert [(r.candidate, r.role) for r in BenchReport.model_validate_json(out).rows] == [("zstd/1", "weight")]


@pytest.mark.usefixtures("no_zipnn")
@pytest.mark.parametrize("warning_filter", ["ignore", "error"])
def test_the_command_names_a_missing_package_in_one_line_whatever_the_warning_filters(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], warning_filter: WarningFilter
) -> None:
    path = one_file(tmp_path, "<f4")
    code, out, err = bench_command(capsys, str(path), "--json", "--repeats", "1", warning_filter=warning_filter)
    assert code == 0
    assert err.startswith("jabara: skipped zipnn/1: codec zipnn/1 needs the zipnn package")
    assert err.count("\n") == 1
    assert "zipnn/1" not in {r.candidate for r in BenchReport.model_validate_json(out).rows}


def test_the_default_candidates_run_on_one_file_with_float32_and_float64(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    require_zipnn()
    code, out, err = bench_command(capsys, str(one_file(tmp_path, "<f4", "<f8")), "--json", "--repeats", "1")
    assert code == 0
    assert err == (
        "jabara: skipped zipnn/1 on role weight: tensor 'b.weight': codec zipnn/1 does not take dtype float64; "
        "it takes bfloat16, float16, float32\n"
    )
    rows = BenchReport.model_validate_json(out).rows
    # This module registers lossless test codecs of its own, which the default candidates include.
    by = {r.candidate: r for r in rows}
    assert "zipnn/1" not in by
    for c in ("bytegroup-zstd/1", "raw/1", "zstd/1"):
        assert by[c].role == "weight"
        assert by[c].bit_exact


def test_the_command_fails_in_one_line_when_no_candidate_takes_any_tensor(
    tmp_path: Path, float32_only: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = one_file(tmp_path, "<f8")
    code, out, err = bench_command(
        capsys, str(path), "--repeats", "1", "--candidates", float32_only, warning_filter="error"
    )
    assert (code, out) == (1, "")
    assert err == (
        f"jabara: no candidate takes any tensor: {float32_only} on role weight: tensor 'a.weight': codec "
        f"{float32_only} does not take dtype float64; it takes float32\n"
    )


class WarnsOnEncode(Codec):
    """Lossless identity whose encode warns from one line on every chunk; registered by `warns_on_encode`."""

    id = "test-warns-on-encode/1"
    lossless = True

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        warnings.warn("test codec warns on encode", RuntimeWarning, stacklevel=1)
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        return bytes(payload)


@pytest.fixture
def warns_on_encode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Register `WarnsOnEncode` and return a file whose one tensor it codes in 16 chunks."""
    monkeypatch.setitem(registry._CODECS, WarnsOnEncode.id, WarnsOnEncode)
    monkeypatch.setattr(bench, "CHUNK_SIZE", 64)
    return one_file(tmp_path, "<f4")


def test_the_command_leaves_a_warning_that_is_not_a_skip_to_the_filters(
    warns_on_encode: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The default filter shows a warning from one line once, however many chunks reach that line.
    argv = (str(warns_on_encode), "--repeats", "2", "--candidates", WarnsOnEncode.id)
    with pytest.warns(RuntimeWarning, match="test codec warns on encode") as seen:
        code, _, err = bench_command(capsys, *argv)
    assert code == 0
    assert err == ""
    assert len([w for w in seen if issubclass(w.category, RuntimeWarning)]) == 1


def test_the_command_raises_a_warning_turned_error_where_it_is_emitted(
    warns_on_encode: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = (str(warns_on_encode), "--repeats", "1", "--candidates", WarnsOnEncode.id)
    with pytest.raises(RuntimeWarning, match="test codec warns on encode") as raised:
        bench_command(capsys, *argv, warning_filter="error")
    assert raised.traceback[-1].name == "encode"


def test_a_skip_counts_the_tensors_of_the_role_it_refuses(float32_only: str) -> None:
    recs = [make_record(n, "float64", (30,), seed=i, role="adam_v") for i, n in enumerate(("v1", "v2", "v3"))]
    cands = {"f32": uniform(float32_only), "zstd": uniform("zstd/1")}
    with pytest.warns(CandidateSkippedWarning) as caught:
        compare([*with_float64()[:2], *recs], cands)
    (message,) = [str(w.message) for w in caught]
    assert message.startswith("skipped f32 on role adam_v: tensor 'v1': ")
    assert message.endswith(" (and 2 more tensors)")


def two_chunks() -> list[TensorRecord]:
    """One float32 tensor of 20 MiB: a full chunk of `CHUNK_SIZE` and a partial one."""
    return [make_record("w", "float32", ((CHUNK_SIZE + (4 << 20)) // 4,), seed=5, role="weight")]


def test_judging_an_exact_row_holds_no_more_than_the_pass_itself() -> None:
    # A pass of raw/1 holds the payloads and the decoded chunks, two copies of the tensor. Joining the decoded chunks
    # or widening the tensor to float64 to measure an error that must be 0 adds a third copy or more.
    recs = two_chunks()
    raw = recs[0].meta.nbytes
    tracemalloc.start()
    try:
        (row,) = compare(recs, {"raw": uniform("raw/1")}, threads=1).rows
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert row.bit_exact
    assert row.max_abs_err == 0.0
    assert peak < 3 * raw


def test_the_error_of_a_lossy_row_is_the_largest_over_all_chunks() -> None:
    recs = two_chunks()
    data = as_memoryview(recs[0].data)
    codec = get_codec("quant8-linear/1")
    errors = []
    for lo in range(0, len(data), CHUNK_SIZE):
        chunk = data[lo : lo + CHUNK_SIZE]
        decoded = codec.decode(memoryview(codec.encode(chunk, recs[0].meta)), recs[0].meta, len(chunk))
        x = np.frombuffer(chunk, "<f4").astype(np.float64)
        errors.append(float(np.abs(x - np.frombuffer(decoded, "<f4")).max()))
    (row,) = compare(recs, {"q": uniform("quant8-linear/1")}, threads=2).rows
    assert errors[0] != errors[1]
    assert row.max_abs_err == max(errors)


# An item in the first chunk past its first block of `bench._ERROR_BLOCK_ITEMS` (2**18) items.
LATE_ITEM = 3 * (1 << 18) + 5


class WrongInTheLastByte(Codec):
    """Claims to be lossy; decoding flips the low bit of the last byte of the last, partial chunk."""

    id = "test-wrong-last-byte/1"
    lossless = False

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        out = bytearray(payload)
        if raw_length < CHUNK_SIZE:
            out[-1] ^= 1
        return bytes(out)


class WrongInALateBlock(Codec):
    """Claims to be lossy; decoding adds 1.0 to `LATE_ITEM` of the first, full chunk."""

    id = "test-wrong-late-block/1"
    lossless = False

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        out = np.frombuffer(payload, "<f4").copy()
        if raw_length == CHUNK_SIZE:
            out[LATE_ITEM] += 1.0
        return bytes(out.data)


@pytest.mark.parametrize("codec", [WrongInTheLastByte, WrongInALateBlock])
def test_a_wrong_item_anywhere_is_judged(codec: type[Codec], monkeypatch: pytest.MonkeyPatch) -> None:
    # Judging only the first chunk, only the first block of a chunk, or only the last chunk misses one of these.
    monkeypatch.setitem(registry._CODECS, codec.id, codec)
    (rec,) = two_chunks()
    x = np.frombuffer(as_memoryview(rec.data), "<f4").astype(np.float64)
    if codec is WrongInTheLastByte:
        bits = np.frombuffer(as_memoryview(rec.data), "<u4").copy()
        bits[-1] ^= np.uint32(1 << 24)
        expected = abs(float(bits[-1:].view("<f4")[0]) - x[-1])
    else:
        expected = abs(float(np.float32(x[LATE_ITEM] + 1.0)) - x[LATE_ITEM])
    (row,) = compare([rec], {"c": uniform(codec.id)}, threads=1).rows
    assert not row.bit_exact
    assert row.max_abs_err == expected > 0
