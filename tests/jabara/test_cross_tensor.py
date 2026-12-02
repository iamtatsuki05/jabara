"""Chunks of different tensors share the caller's thread budget: a write, a read of several tensors, `verify`, and a
`compare` pass code them together, never use more than `threads` threads, keep a bounded number of chunks in
flight, and report the same first error as when tensors ran one after another.
"""

from __future__ import annotations

import re
import subprocess
import sys
import threading
import time
import zlib
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import ClassVar

import pytest

from jabara import bench
from jabara.assign import Assigner, CodecChoice, UniformAssigner
from jabara.bench import compare
from jabara.codecs import Codec, register_codec
from jabara.container import Archive, write_archive
from jabara.errors import ChecksumError, LossyNotAllowedError
from jabara.files import load_records
from jabara.types import TensorMeta, TensorRecord
from tests.jabara.conftest import Fixed, make_record
from tests.jabara.test_lossless_codecs import traced_peak
from tests.jabara.threadcodecs import NoThreadsInside, ThreadsInside, in_flight

# A small chunk runs on the calling thread (DESIGN.md: under 512 bytes to encode, under 16 KiB to decode), so the chunks
# here are larger: these tests are about what the pool does with the chunks it gets.
CHUNK = 128_000
ITEMS = CHUNK // 4  # float32 items in one chunk
# The tests of errors and interrupts run with chunks of this many float32 items too, which the calling thread codes.
SMALL_ITEMS = 64


class Gate:
    """Calls in progress, by tensor. Until `want` calls are in progress at once, each call waits for that (at most
    `timeout` seconds), so a pool that codes the chunks of different tensors together reaches `want` whatever the
    machine's load, and one that codes them one tensor at a time cannot.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self.reset(0)

    def reset(self, want: int, timeout: float = 10.0) -> None:
        with self._cond:
            self.want, self.timeout, self.opened = want, timeout, want <= 1
            self.now: list[str] = []
            self.peak = self.peak_tensors = 0

    def enter(self, name: str) -> None:
        with self._cond:
            self.now.append(name)
            self.peak = max(self.peak, len(self.now))
            self.peak_tensors = max(self.peak_tensors, len(set(self.now)))
            if len(self.now) >= self.want:
                self.opened = True
                self._cond.notify_all()
            self._cond.wait_for(lambda: self.opened, self.timeout)
            self.opened = True

    def leave(self, name: str) -> None:
        with self._cond:
            self.now.remove(name)


gate = Gate()


@register_codec
class Gated(Codec):
    id = "test-gated/1"
    lossless = True

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        gate.enter(meta.name)
        try:
            return bytes(data)
        finally:
            gate.leave(meta.name)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        gate.enter(meta.name)
        try:
            return bytes(payload)
        finally:
            gate.leave(meta.name)


def single_chunk_tensors(n: int = 24, items: int = ITEMS) -> list[TensorRecord]:
    return [make_record(f"t{i}", "float32", (items,), seed=i, role="weight") for i in range(n)]


def gated() -> UniformAssigner:
    return UniformAssigner(CodecChoice(codec_id=Gated.id))


@pytest.mark.parametrize("threads", [2, 4])
def test_tensors_of_one_chunk_each_are_coded_together_in_a_write_a_read_and_verify(
    tmp_path: Path, threads: int
) -> None:
    recs = single_chunk_tensors()
    path = tmp_path / "a.jbr"
    gate.reset(threads)
    write_archive(path, recs, assign=gated(), chunk_size=CHUNK, threads=threads)
    assert (gate.peak, gate.peak_tensors) == (threads, threads)
    gate.reset(threads)
    assert [bytes(r.data) for r in load_records(path, threads=threads)] == [bytes(r.data) for r in recs]
    assert (gate.peak, gate.peak_tensors) == (threads, threads)
    with Archive.open(path) as ar:
        gate.reset(threads)
        ar.verify(threads=threads)
    assert (gate.peak, gate.peak_tensors) == (threads, threads)


@pytest.mark.parametrize("threads", [2, 4])
def test_every_timed_compare_pass_codes_the_tensors_of_a_role_together(
    threads: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    peaks: list[tuple[int, int]] = []
    gate.reset(0)

    def gated_pass(real: Callable[..., object]) -> Callable[..., object]:
        def run(jobs: list[object], *args: object) -> object:
            if len(jobs) < 2:  # the warm-up codes a slice of one tensor
                return real(jobs, *args)
            gate.reset(threads)
            try:
                return real(jobs, *args)
            finally:
                peaks.append((gate.peak, gate.peak_tensors))

        return run

    monkeypatch.setattr(bench, "_encode", gated_pass(bench._encode))
    monkeypatch.setattr(bench, "_decode", gated_pass(bench._decode))
    monkeypatch.setattr(bench, "SPIN_SECONDS", 0.001)
    report = compare(single_chunk_tensors(), {"g": gated()}, threads=threads, repeats=2)
    assert report.rows[0].bit_exact
    # the sealing encode, then encode and decode in the untimed round and in each of the 2 timed rounds
    assert peaks == [(threads, threads)] * (1 + 2 * 3)


class ByName(Assigner):
    """Odd-numbered tensors go to the codec with threads of its own, the others to the one without."""

    def choose(self, meta: TensorMeta) -> CodecChoice:
        odd = int(meta.name.lstrip("abcdefghijklmnopqrstuvwxyz") or 0) % 2
        return CodecChoice(codec_id=ThreadsInside.id if odd else NoThreadsInside.id)


def mixed_tensors() -> list[TensorRecord]:
    """Tensors of one chunk, of a few chunks, and of many chunks, at the chunk size `CHUNK`."""
    sizes = [(i % 4) * ITEMS * 8 // 5 + ITEMS // 25 for i in range(20)]
    return [make_record(f"t{i}", "float32", (n,), seed=i, role="weight") for i, n in enumerate(sizes)] + [
        make_record("t20", "float32", (30 * ITEMS + 1,), seed=20, role="weight")
    ]


@pytest.fixture
def counted_crc32(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count every CRC-32 as a thread in use, and return the threads it ran on."""
    crc_threads: list[int] = []
    crc32 = zlib.crc32

    def counted(data: bytes | bytearray | memoryview, value: int = 0) -> int:
        with in_flight.hold(1):
            crc_threads.append(threading.get_ident())
            return crc32(data, value)

    monkeypatch.setattr(zlib, "crc32", counted)
    return crc_threads


@pytest.mark.usefixtures("counted_crc32")
@pytest.mark.parametrize("threads", [2, 3, 4])
def test_the_budget_holds_with_codecs_with_and_without_threads_of_their_own(tmp_path: Path, threads: int) -> None:
    recs = mixed_tensors()
    path = tmp_path / "a.jbr"
    ThreadsInside.calls.clear()
    in_flight.reset()
    write_archive(path, recs, assign=ByName(), chunk_size=CHUNK, threads=threads)
    with Archive.open(path) as ar:
        ar.verify(threads=threads)
    assert [bytes(r.data) for r in load_records(path, threads=threads)] == [bytes(r.data) for r in recs]
    compare(recs, {"m": ByName()}, threads=threads, repeats=1)
    assert in_flight.peak == threads
    # The codec with threads of its own always gets the whole budget, on the calling thread.
    assert ThreadsInside.calls
    assert set(ThreadsInside.calls) == {(threads, threading.get_ident())}


@pytest.mark.usefixtures("counted_crc32")
@pytest.mark.parametrize("threads", [2, 4])
def test_the_budget_holds_while_delta_tensors_read_their_base(tmp_path: Path, threads: int) -> None:
    recs = mixed_tensors()
    write_archive(tmp_path / "base.jbr", recs, assign=ByName(), chunk_size=CHUNK, threads=threads)
    inner = CodecChoice(codec_id="xor-delta/1", params={"inner": NoThreadsInside.id}, fallback=None)
    new = [TensorRecord(r.meta, bytes(b ^ 1 for b in bytes(r.data))) for r in recs]
    in_flight.reset()
    with Archive.open(tmp_path / "base.jbr") as base:
        write_archive(tmp_path / "d.jbr", new, assign=UniformAssigner(inner), threads=threads, base=base)
        with Archive.open(tmp_path / "d.jbr", base=base) as d:
            d.verify(threads=threads)
            assert [d.read(r.meta.name, threads=threads) for r in new] == [bytes(r.data) for r in new]
    assert in_flight.peak == threads


@pytest.mark.parametrize("threads", [2, 4])
def test_delta_tensors_of_one_chunk_each_are_coded_together_in_a_write_and_verify(
    tmp_path: Path, threads: int
) -> None:
    # Each chunk decodes the base chunk it refers to, so no delta tensor waits for the chunks before it.
    recs = single_chunk_tensors()
    gate.reset(0)
    write_archive(tmp_path / "base.jbr", recs, assign=gated(), chunk_size=CHUNK)
    new = [TensorRecord(r.meta, bytes(b ^ 1 for b in bytes(r.data))) for r in recs]
    delta = UniformAssigner(CodecChoice(codec_id="xor-delta/1", params={"inner": Gated.id}, fallback=None))
    with Archive.open(tmp_path / "base.jbr") as base:
        gate.reset(threads)
        write_archive(tmp_path / "d.jbr", new, assign=delta, threads=threads, base=base)
        assert (gate.peak, gate.peak_tensors) == (threads, threads)
        with Archive.open(tmp_path / "d.jbr", base=base) as d:
            gate.reset(threads)
            d.verify(threads=threads)
            assert (gate.peak, gate.peak_tensors) == (threads, threads)
            assert [d.read(r.meta.name, threads=threads) for r in new] == [bytes(r.data) for r in new]


@pytest.mark.parametrize("threads", [1, 4])
def test_a_delta_write_decodes_each_base_chunk_once(tmp_path: Path, threads: int) -> None:
    recs = [make_record(f"t{i}", "float32", (i * 300 + 10,), seed=i) for i in range(6)]
    plain = UniformAssigner(CodecChoice(codec_id=NoThreadsInside.id))
    write_archive(tmp_path / "base.jbr", recs, assign=plain, chunk_size=CHUNK)
    delta = UniformAssigner(CodecChoice(codec_id="xor-delta/1", params={"inner": "raw/1"}, fallback=None))
    with Archive.open(tmp_path / "base.jbr") as base:
        NoThreadsInside.calls.clear()
        write_archive(tmp_path / "d.jbr", recs, assign=delta, threads=threads, base=base)
        assert len(NoThreadsInside.calls) == sum(len(base.chunk_lengths(r.meta.name)) for r in recs)


@pytest.mark.parametrize("threads", [2, 4])
def test_a_delta_write_and_verify_hold_a_bounded_number_of_chunks_not_the_whole_base(
    tmp_path: Path, threads: int
) -> None:
    # One tensor of 64 chunks against a base of 64 chunks, all raw/1. Besides the chunks in flight, each running chunk
    # holds the stored and decoded bytes of its base chunk and the codec's own copies; none holds the whole base.
    chunk = 64 << 10
    rec = make_record("big", "uint8", (64 * chunk,), seed=1)
    raw = Fixed(CodecChoice(codec_id="raw/1"))
    write_archive(tmp_path / "base.jbr", [rec], assign=raw, chunk_size=chunk)
    new = TensorRecord(rec.meta, bytes(b ^ 1 for b in bytes(rec.data)))
    delta = Fixed(CodecChoice(codec_id="xor-delta/1", params={"inner": "raw/1"}, fallback=None))
    bound = (7 * threads + 2) * chunk + (256 << 10)
    with Archive.open(tmp_path / "base.jbr") as base:
        path = tmp_path / "d.jbr"
        _, peak = traced_peak(lambda: write_archive(path, [new], assign=delta, threads=threads, base=base))
        assert peak < bound, (peak, bound)
        with Archive.open(path, base=base) as d:
            _, peak = traced_peak(lambda: d.verify(threads=threads))
    assert peak < bound, (peak, bound)


@pytest.mark.parametrize("threads", [2, 4])
def test_a_write_and_a_verify_hold_a_bounded_number_of_chunks(tmp_path: Path, threads: int) -> None:
    # One tensor of 64 chunks of raw/1, whose payload of each chunk is a new copy of it, and decode another copy.
    chunk = 64 << 10
    rec = make_record("big", "uint8", (64 * chunk,), seed=1)
    assign = Fixed(CodecChoice(codec_id="raw/1"))
    path = tmp_path / "a.jbr"
    bound = (4 * threads + 2) * chunk + (256 << 10)  # each chunk in flight: its payload and its decoded bytes
    _, peak = traced_peak(lambda: write_archive(path, [rec], assign=assign, chunk_size=chunk, threads=threads))
    assert peak < bound, (peak, bound)
    with Archive.open(path) as ar:
        _, peak = traced_peak(lambda: ar.verify(threads=threads))
    assert peak < bound, (peak, bound)


@pytest.mark.parametrize("threads", [1, 2, 8])
def test_a_lazy_source_that_makes_a_new_buffer_for_each_record_round_trips(tmp_path: Path, threads: int) -> None:
    # The contract of a lazy source: the bytes of a record stay unchanged until `write_archive` returns.
    recs = [make_record(f"t{i}", "float32", (1 + 37 * i,), seed=i, role="weight") for i in range(64)]

    def source() -> Iterator[TensorRecord]:
        for r in recs:
            yield TensorRecord(r.meta, bytearray(r.data))

    path = tmp_path / "a.jbr"
    write_archive(path, source(), chunk_size=CHUNK, threads=threads)
    with Archive.open(path) as ar:
        ar.verify(threads=1)
        assert [ar.read(r.meta.name, threads=1) for r in recs] == [bytes(r.data) for r in recs]


def calls_on_this_thread(run: Callable[[], object]) -> int:
    """How many Python and C calls and returns the calling thread makes in `run`: its work, whatever the load."""
    count = 0

    def tick(*_: object) -> None:
        nonlocal count
        count += 1

    sys.setprofile(tick)
    try:
        run()
    finally:
        sys.setprofile(None)
    return count


@pytest.mark.parametrize("threads", [2, 8])
def test_the_work_for_empty_tensors_after_a_chunk_grows_in_proportion_to_their_number(
    tmp_path: Path, threads: int
) -> None:
    # An empty tensor sends nothing to the pool, so the window never fills and its results wait behind the chunk.
    def work(n: int) -> tuple[int, int]:
        recs = [make_record("first", "float32", (250,))] + [make_record(f"e{i}", "float32", (0,)) for i in range(n)]
        path = tmp_path / f"{n}.jbr"
        write = calls_on_this_thread(lambda: write_archive(path, recs, threads=threads))
        with Archive.open(path) as ar:
            return write, calls_on_this_thread(lambda: ar.verify(threads=threads))

    few, many = work(300), work(1200)
    # Four times the tensors: about 4 times the calls. Work per tensor that grows with their number gives about 16.
    assert many[0] < 6 * few[0], (few, many)
    assert many[1] < 6 * few[1], (few, many)


@pytest.mark.parametrize("threads", [2, 4])
def test_reading_a_tensor_of_one_chunk_by_itself_decodes_on_the_calling_thread(tmp_path: Path, threads: int) -> None:
    recs = [make_record(f"t{i}", "float32", (CHUNK // 4 * (1 + i % 2),), seed=i) for i in range(6)]  # 1 or 2 chunks
    plain = UniformAssigner(CodecChoice(codec_id=NoThreadsInside.id))
    delta = UniformAssigner(CodecChoice(codec_id="xor-delta/1", params={"inner": NoThreadsInside.id}, fallback=None))
    write_archive(tmp_path / "base.jbr", recs, assign=plain, chunk_size=CHUNK, threads=threads)
    me = threading.get_ident()
    with Archive.open(tmp_path / "base.jbr") as base:
        write_archive(tmp_path / "d.jbr", recs, assign=delta, threads=threads, base=base)
        with Archive.open(tmp_path / "d.jbr", base=base) as d:
            for ar, decodes in ((base, 1), (d, 2)):  # a delta tensor decodes its base's chunk, then its own
                for i, r in enumerate(recs):
                    NoThreadsInside.calls.clear()
                    assert ar.read(r.meta.name, threads=threads) == bytes(r.data)
                    if i % 2 == 0:
                        assert NoThreadsInside.calls == [me] * decodes
                    else:
                        assert len(NoThreadsInside.calls) == 2 * decodes
                        assert me not in NoThreadsInside.calls


class Window:
    """Pool tasks submitted and not yet taken back, and the most at once. Until `want` are, every call of `Held`
    waits for that (at most 10 s), so a window that fills reaches `want` and one that stops short cannot.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.full = threading.Event()
        self.reset(0)

    def reset(self, want: int) -> None:
        self.want, self.peak = want, 0
        self.out: set[Future[object]] = set()
        self.full.clear()
        if want == 0:
            self.full.set()

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        submit, result = ThreadPoolExecutor.submit, Future.result

        def counted_submit(pool: ThreadPoolExecutor, fn: Callable[..., object], /, *a: object) -> Future[object]:
            future = submit(pool, fn, *a)
            with self.lock:
                self.out.add(future)
                self.peak = max(self.peak, len(self.out))
                if len(self.out) >= self.want:
                    self.full.set()
            return future

        def counted_result(future: Future[object], timeout: float | None = None) -> object:
            with self.lock:
                self.out.discard(future)
            return result(future, timeout)

        monkeypatch.setattr(ThreadPoolExecutor, "submit", counted_submit)
        monkeypatch.setattr(Future, "result", counted_result)


window = Window()


@register_codec
class Held(Codec):
    id = "test-held/1"
    lossless = True

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        if not window.full.wait(10):
            window.full.set()
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        if not window.full.wait(10):
            window.full.set()
        return bytes(payload)


@pytest.mark.parametrize("threads", [2, 8])
def test_small_chunks_run_on_the_calling_thread_and_larger_ones_on_the_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threads: int
) -> None:
    # Handing a small chunk to a pool thread costs more than coding it, so 200 tiny tensors make no pool task. A
    # chunk of 4 KiB is small to decode, not to encode. The tiny and the 4 KiB tensors come first: a small chunk behind
    # a chunk still on the pool goes to the pool too.
    submits: list[object] = []
    submit = ThreadPoolExecutor.submit

    def counted(pool: ThreadPoolExecutor, fn: Callable[..., object], /, *a: object) -> Future[object]:
        submits.append(fn)
        return submit(pool, fn, *a)

    monkeypatch.setattr(ThreadPoolExecutor, "submit", counted)
    tiny = [make_record(f"t{i}", "float32", (SMALL_ITEMS,), seed=i) for i in range(200)]
    four_kib = [make_record(f"f{i}", "float32", (1024,), seed=i) for i in range(5)]
    large = [make_record(f"l{i}", "float32", (16384,), seed=i) for i in range(3)]  # one chunk of 64 KiB each
    recs = tiny + four_kib + large
    path = tmp_path / "a.jbr"
    write_archive(path, recs, threads=threads)
    assert len(submits) == len(four_kib) + len(large)
    submits.clear()
    with Archive.open(path) as ar:
        ar.verify(threads=threads)
    assert len(submits) == len(large)
    submits.clear()
    assert [bytes(r.data) for r in load_records(path, threads=threads)] == [bytes(r.data) for r in recs]
    assert len(submits) == len(large)


class LargeGated(Assigner):
    """The gated codec for the tensors named `l…`, raw/1 for the others."""

    def choose(self, meta: TensorMeta) -> CodecChoice:
        return CodecChoice(codec_id=Gated.id if meta.name.startswith("l") else "raw/1")


@pytest.mark.parametrize("threads", [2, 4])
def test_a_small_chunk_behind_a_chunk_on_the_pool_goes_to_the_pool_so_the_large_ones_are_coded_together(
    tmp_path: Path, threads: int
) -> None:
    # Large and small tensors alternate. Coded on the calling thread, each small chunk would first wait for the large
    # chunk before it, and the large chunks would be coded one at a time.
    recs = []
    for i in range(threads):
        recs += [make_record(f"l{i}", "float32", (ITEMS,), seed=i), make_record(f"s{i}", "float32", (SMALL_ITEMS,))]
    path = tmp_path / "a.jbr"
    gate.reset(threads)
    write_archive(path, recs, assign=LargeGated(), chunk_size=CHUNK, threads=threads)
    assert gate.peak == threads
    gate.reset(threads)
    assert [bytes(r.data) for r in load_records(path, threads=threads)] == [bytes(r.data) for r in recs]
    assert gate.peak == threads
    with Archive.open(path) as ar:
        gate.reset(threads)
        ar.verify(threads=threads)
    assert gate.peak == threads


@pytest.mark.parametrize("threads", [2, 3])
def test_the_window_fills_with_tensors_of_one_chunk_and_never_holds_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threads: int
) -> None:
    # A pool with nothing queued behind its running chunks would idle between one chunk and the next.
    window.install(monkeypatch)
    recs = single_chunk_tensors(30)
    path = tmp_path / "a.jbr"
    window.reset(2 * threads)
    write_archive(path, recs, assign=Fixed(CodecChoice(codec_id=Held.id)), chunk_size=CHUNK, threads=threads)
    assert window.peak == 2 * threads
    with Archive.open(path) as ar:
        window.reset(2 * threads)
        ar.verify(threads=threads)
    assert window.peak == 2 * threads


@pytest.mark.parametrize("threads", [2, 4])
def test_delta_tensors_decode_their_base_within_the_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threads: int
) -> None:
    window.install(monkeypatch)
    recs = [make_record(f"d{i}", "float32", (20 * ITEMS,), seed=i) for i in range(6)]
    write_archive(tmp_path / "base.jbr", recs, chunk_size=CHUNK)
    new = [TensorRecord(r.meta, bytes(b ^ 1 for b in bytes(r.data))) for r in recs]
    delta = UniformAssigner(CodecChoice(codec_id="xor-delta/1"))
    with Archive.open(tmp_path / "base.jbr") as base:
        window.reset(0)
        write_archive(tmp_path / "d.jbr", new, assign=delta, threads=threads, base=base)
        with Archive.open(tmp_path / "d.jbr", base=base) as d:
            d.verify(threads=threads)
            assert [b"".join(p) for _, p in d._read_many(d.names(), threads=threads)] == [bytes(r.data) for r in new]
    assert 0 < window.peak <= 2 * threads


@register_codec
class FailsOn(Codec):
    """Lossless identity that, for the tensors named in `plan`, sleeps and then raises in encode or decode."""

    id = "test-fails-on/1"
    lossless = True
    plan: ClassVar[dict[str, tuple[str, float]]] = {}  # tensor name -> ("encode" or "decode", seconds before raising)

    def _maybe_fail(self, op: str, meta: TensorMeta) -> None:
        if meta.name in self.plan and self.plan[meta.name][0] == op:
            time.sleep(self.plan[meta.name][1])
            raise ValueError(f"{op} failed on {meta.name}")

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        self._maybe_fail("encode", meta)
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        self._maybe_fail("decode", meta)
        return bytes(payload)


@pytest.fixture
def fails_on() -> Iterator[dict[str, tuple[str, float]]]:
    FailsOn.plan = {}
    yield FailsOn.plan
    FailsOn.plan = {}


def failing() -> UniformAssigner:
    return UniformAssigner(CodecChoice(codec_id=FailsOn.id))


@pytest.mark.parametrize("items", [SMALL_ITEMS, ITEMS])
@pytest.mark.parametrize("threads", [1, 4])
def test_a_write_raises_the_error_of_the_earliest_tensor_even_when_a_later_one_fails_first(
    tmp_path: Path, fails_on: dict[str, tuple[str, float]], threads: int, items: int
) -> None:
    fails_on.update({"t3": ("encode", 0.3), "t5": ("encode", 0.0)})
    with pytest.raises(ValueError, match="encode failed on t3"):
        write_archive(tmp_path / "a.jbr", single_chunk_tensors(items=items), assign=failing(), threads=threads)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("items", [SMALL_ITEMS, ITEMS])
@pytest.mark.parametrize("threads", [1, 4])
def test_a_reader_raises_the_error_of_the_earliest_tensor_even_when_a_later_one_fails_first(
    tmp_path: Path, fails_on: dict[str, tuple[str, float]], threads: int, items: int
) -> None:
    path = tmp_path / "a.jbr"
    write_archive(path, single_chunk_tensors(items=items), assign=failing(), threads=threads)
    fails_on.update({"t3": ("decode", 0.3), "t5": ("decode", 0.0)})
    with Archive.open(path) as ar, pytest.raises(ChecksumError, match="'t3' chunk 0: decode failed"):
        ar.verify(threads=threads)
    with pytest.raises(ChecksumError, match="'t3' chunk 0: decode failed"):
        load_records(path, threads=threads)


@pytest.mark.parametrize("items", [SMALL_ITEMS, ITEMS])
@pytest.mark.parametrize("threads", [1, 4])
def test_an_error_in_coding_a_tensor_comes_before_a_refusal_of_the_next_tensor(
    tmp_path: Path, fails_on: dict[str, tuple[str, float]], threads: int, items: int
) -> None:
    # The writer looks at the next tensors while earlier ones are coded; what it finds wrong there is raised only
    # once every earlier tensor has been coded without error, as when tensors ran one after another.
    recs = single_chunk_tensors(8, items)
    bad_length = TensorRecord(recs[5].meta, b"xx")
    fails_on["t4"] = ("encode", 0.3)
    with pytest.raises(ValueError, match="encode failed on t4"):
        write_archive(tmp_path / "a.jbr", [*recs[:5], bad_length, *recs[6:]], assign=failing(), threads=threads)
    fails_on.clear()
    with pytest.raises(ValueError, match="'t5': got 2 bytes"):
        write_archive(tmp_path / "a.jbr", [*recs[:5], bad_length, *recs[6:]], assign=failing(), threads=threads)

    class LossyFromT5(Assigner):
        def choose(self, meta: TensorMeta) -> CodecChoice:
            lossy = meta.name in {"t5", "t6"}
            return CodecChoice(codec_id="quant8-linear/1" if lossy else FailsOn.id)

    with pytest.raises(LossyNotAllowedError, match="t5"):
        write_archive(tmp_path / "a.jbr", recs, assign=LossyFromT5(), threads=threads)
    assert list(tmp_path.iterdir()) == []


@register_codec
class ShortSealThenFailingEncode(Codec):
    """Lossy: chunk 0 decodes to the wrong length (a check error), and the encode of chunk 2 raises."""

    id = "test-short-seal-failing-encode/1"
    lossless = False

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        if bytes(data[:4]) == b"\x02\x02\x02\x02":
            raise ValueError("encode of chunk 2 failed")
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        return bytes(payload[:-4]) if bytes(payload[:4]) == b"\x00\x00\x00\x00" else bytes(payload)


@pytest.mark.parametrize("chunk", [4 * SMALL_ITEMS, CHUNK])
@pytest.mark.parametrize("threads", [1, 4])
def test_every_chunk_of_a_tensor_is_encoded_before_a_failed_check_of_one_is_raised(
    tmp_path: Path, threads: int, chunk: int
) -> None:
    # As when the encode of every chunk of a tensor ran before the check decode of any: an encode error anywhere in
    # the tensor wins over a check error in an earlier chunk.
    data = b"".join(bytes([k]) * chunk for k in range(4))
    rec = TensorRecord(TensorMeta(name="q", dtype="uint8", shape=(len(data),)), data)
    assign = Fixed(CodecChoice(codec_id=ShortSealThenFailingEncode.id))
    with pytest.raises(ValueError, match="encode of chunk 2 failed"):
        write_archive(tmp_path / "a.jbr", [rec], assign=assign, chunk_size=chunk, threads=threads, allow_lossy=True)
    data = data[: 2 * chunk]
    rec = TensorRecord(TensorMeta(name="q", dtype="uint8", shape=(len(data),)), data)
    with pytest.raises(ValueError, match=re.escape("'q' chunk 0: codec test-short-seal-failing-encode/1 decoded")):
        write_archive(tmp_path / "a.jbr", [rec], assign=assign, chunk_size=chunk, threads=threads, allow_lossy=True)
    assert list(tmp_path.iterdir()) == []


# Each scenario runs in a process of its own, so that a call that hangs fails the test at the timeout instead of
# hanging it. The process prints the exception the call ended with, the pool threads still alive, and the files left.
_SETUP = """
import _thread, os, signal, sys, tempfile, threading, time
from jabara import bench
from jabara.assign import CodecChoice, UniformAssigner
from jabara.codecs import Codec, register_codec
from jabara.container import Archive, write_archive
from jabara.files import load_records
from tests.jabara.conftest import make_record

def interrupt():
    # A real SIGINT where a thread can be sent one, which also wakes a wait of the main thread; Windows has no
    # pthread_kill, and interrupt_main runs the same handler in the main thread at its next bytecode.
    if hasattr(signal, "pthread_kill"):
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
    else:
        _thread.interrupt_main(signal.SIGINT)

@register_codec
class Slow(Codec):
    id = "test-slow/1"
    lossless = True
    fail = None  # tensor name whose encode and decode raise ValueError
    def encode(self, data, meta, ref=None):
        time.sleep(0.05)
        if meta.name == Slow.fail:
            raise ValueError("boom")
        return bytes(data)
    def decode(self, payload, meta, raw_length, ref=None):
        time.sleep(0.05)
        if meta.name == Slow.fail:
            raise ValueError("boom")
        return bytes(payload)

recs = [make_record(f"t{i}", "float32", (items,), seed=i) for i in range(40)]
slow = UniformAssigner(CodecChoice(codec_id="test-slow/1"))
d = tempfile.mkdtemp()
path = os.path.join(d, "a.jbr")
"""
_REPORT = """
except BaseException as e:
    print(type(e).__name__)
print(sorted(t.name for t in threading.enumerate() if t.name.startswith("ThreadPoolExecutor")))
print(sorted(os.listdir(d)))
"""
_SCENARIOS = {
    "write-interrupted-while-waiting": (
        "threading.Timer(0.3, interrupt).start()\ntry:\n    write_archive(path, recs, assign=slow, threads=4)",
        ["KeyboardInterrupt", "[]", "[]"],
    ),
    "write-interrupted-in-the-tensors-iterator": (
        (
            "def tensors():\n    for i, r in enumerate(recs):\n        if i == 20:\n            interrupt()\n"
            "            time.sleep(1)\n        yield r\n"
            "try:\n    write_archive(path, tensors(), assign=slow, threads=4)"
        ),
        ["KeyboardInterrupt", "[]", "[]"],
    ),
    "write-a-pool-task-raises": (
        "Slow.fail = 't7'\ntry:\n    write_archive(path, recs, assign=slow, threads=4)",
        ["ValueError", "[]", "[]"],
    ),
    "verify-interrupted-while-waiting": (
        (
            "write_archive(path, recs, assign=slow, threads=4)\nthreading.Timer(0.3, interrupt).start()\n"
            "try:\n    Archive.open(path).verify(threads=4)"
        ),
        ["KeyboardInterrupt", "[]", "['a.jbr']"],
    ),
    "read-many-interrupted-while-waiting": (
        (
            "write_archive(path, recs, assign=slow, threads=4)\nthreading.Timer(0.3, interrupt).start()\n"
            "try:\n    load_records(path, threads=4)"
        ),
        ["KeyboardInterrupt", "[]", "['a.jbr']"],
    ),
    "verify-a-pool-task-raises": (
        (
            "write_archive(path, recs, assign=slow, threads=4)\nSlow.fail = 't7'\n"
            "try:\n    Archive.open(path).verify(threads=4)"
        ),
        ["ChecksumError", "[]", "['a.jbr']"],
    ),
    "compare-interrupted-in-a-pass": (
        (
            "bench.SPIN_SECONDS = 0.001\nthreading.Timer(0.5, interrupt).start()\n"
            "try:\n    bench.compare(recs, {'s': slow}, threads=4, repeats=50)"
        ),
        ["KeyboardInterrupt", "[]", "[]"],
    ),
}


@pytest.mark.parametrize("items", [SMALL_ITEMS, ITEMS])
@pytest.mark.parametrize("scenario", list(_SCENARIOS))
def test_an_interrupt_or_error_ends_the_call_with_that_exception_and_no_thread_or_file_left(
    scenario: str, items: int
) -> None:
    body, expected = _SCENARIOS[scenario]
    script = f"items = {items}\n" + _SETUP + body + _REPORT
    root = Path(__file__).resolve().parents[2]
    done = subprocess.run(
        [sys.executable, "-c", script], cwd=root, capture_output=True, text=True, timeout=60, check=False
    )
    assert done.stdout.splitlines() == expected, done.stderr
