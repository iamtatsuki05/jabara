from __future__ import annotations

import struct
import subprocess
import sys
import threading
import tracemalloc
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pytest
import zstandard

import jabara.codecs.zipnn as zipnn_codec
from jabara.assign import CodecChoice, UniformAssigner
from jabara.bench import compare
from jabara.codecs import get_codec
from jabara.codecs.zipnn import ZIPNN_DTYPES, ZipNNCodec
from jabara.container import Archive, write_archive
from jabara.errors import MissingDependencyError, UnsupportedDtypeError
from jabara.types import DTYPE_ITEMSIZE, TensorMeta
from tests.jabara.conftest import make_record, special_floats

T = TypeVar("T")
PLAIN = ["raw/1", "zstd/1", "bytegroup-zstd/1", "zipnn/1"]


def payloads(dtype: str) -> dict[str, bytes]:
    size = DTYPE_ITEMSIZE[dtype]
    rng = np.random.default_rng(1)
    out = {
        "random": rng.integers(0, 256, 37 * size, dtype=np.uint8).tobytes(),
        "zeros": bytes(64 * size),
        "single": rng.integers(0, 256, size, dtype=np.uint8).tobytes(),
        "empty": b"",
        "ones": b"\xff" * (5 * size),
    }
    if dtype in ("float16", "bfloat16", "float32", "float64"):
        out["specials"] = special_floats(dtype)
    return out


def accepts(codec_id: str, dtype: str) -> bool:
    if codec_id == "zipnn/1":
        return dtype in ("float16", "bfloat16", "float32")
    return True


def round_trip(codec_id: str, dtype: str, data: bytes) -> None:
    if codec_id == "zipnn/1":
        pytest.importorskip("zipnn")
    meta = TensorMeta(name="t", dtype=dtype, shape=(len(data) // DTYPE_ITEMSIZE[dtype],))
    codec = get_codec(codec_id)
    payload = codec.encode(memoryview(data), meta)
    assert codec.decode(memoryview(payload), meta, len(data)) == data


@pytest.mark.parametrize(
    ("codec_id", "dtype", "kind"),
    [(c, d, k) for c in PLAIN for d in DTYPE_ITEMSIZE for k in payloads(d) if accepts(c, d)],
)
def test_plain_codecs_round_trip(codec_id: str, dtype: str, kind: str) -> None:
    round_trip(codec_id, dtype, payloads(dtype)[kind])


@pytest.mark.parametrize("codec_id", PLAIN)
@pytest.mark.parametrize("items", [1, 3, 7, 1001])
def test_odd_lengths(codec_id: str, items: int) -> None:
    data = np.random.default_rng(items).integers(0, 256, items * 4, dtype=np.uint8).tobytes()
    round_trip(codec_id, "float32", data)


@pytest.mark.parametrize("dtype", [d for d in DTYPE_ITEMSIZE if not accepts("zipnn/1", d)])
def test_zipnn_rejects_other_dtypes(dtype: str) -> None:
    meta = TensorMeta(name="t", dtype=dtype, shape=(2,))
    with pytest.raises(UnsupportedDtypeError):
        get_codec("zipnn/1").encode(memoryview(bytes(2 * DTYPE_ITEMSIZE[dtype])), meta)


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("dtype", sorted(ZIPNN_DTYPES))
def test_zipnn_writes_neither_the_callers_buffer_nor_the_payload(dtype: str, threads: int) -> None:
    pytest.importorskip("zipnn")
    # zipnn writes into float32 and bfloat16 input, even read-only input; zipnn/1 hands it float16 input as it is.
    rec = make_record("t", dtype, (600_001,), seed=1)  # several of zipnn's 256 KiB blocks
    data = bytes(rec.data) + special_floats(dtype)
    meta = TensorMeta(name="t", dtype=dtype, shape=(len(data) // DTYPE_ITEMSIZE[dtype],))
    codec = get_codec("zipnn/1").with_threads(threads)
    assert codec is not None
    typed: memoryview[Any] = memoryview(bytearray(data)).cast("f" if DTYPE_ITEMSIZE[dtype] == 4 else "H")
    for buf in (memoryview(bytearray(data)), memoryview(data), typed):
        before = bytes(bytearray(buf))
        payload = codec.encode(buf, meta)
        assert bytes(bytearray(buf)) == before == data
        kept = bytearray(payload)
        assert codec.decode(memoryview(payload), meta, len(data)) == data
        assert payload == kept


@pytest.mark.usefixtures("no_zipnn")
def test_zipnn_missing_package_names_the_extra() -> None:
    meta = TensorMeta(name="t", dtype="float32", shape=(2,))
    with pytest.raises(MissingDependencyError, match=r"install the zipnn extra"):
        get_codec("zipnn/1").encode(memoryview(bytes(8)), meta)


FAKE_ZIPNN = """
import warnings
{emitted}
class ZipNN:
    def __init__(self, **kwargs):
        pass
    def compress(self, buf):
        return bytes(buf)
    def decompress(self, payload):
        return bytearray(payload)
"""
TORCH_WARNING = 'warnings.warn("torch.jit.script is deprecated", FutureWarning)'
META = TensorMeta(name="t", dtype="float32", shape=(2,))


def install_fake_zipnn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, emitted: str) -> None:
    """A `zipnn` module that runs `emitted` at import, in place of the real package, imported afresh."""
    (tmp_path / "zipnn.py").write_text(FAKE_ZIPNN.format(emitted=emitted))
    monkeypatch.syspath_prepend(str(tmp_path))
    # setitem records what to restore, the real module or no entry; delitem alone records nothing when zipnn is not
    # installed, and the fake module stayed imported for every later test of the worker.
    monkeypatch.setitem(sys.modules, "zipnn", None)
    monkeypatch.delitem(sys.modules, "zipnn")
    monkeypatch.setattr(zipnn_codec, "_ZIPNN", None)


def test_zipnn_import_hides_torchs_future_warning_from_the_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_zipnn(tmp_path, monkeypatch, TORCH_WARNING)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert get_codec("zipnn/1").encode(memoryview(bytes(8)), META) == bytes(8)


def test_zipnn_import_does_not_swallow_another_warning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install_fake_zipnn(tmp_path, monkeypatch, 'warnings.warn("something else", FutureWarning)')
    with pytest.warns(FutureWarning, match="something else"):
        get_codec("zipnn/1").encode(memoryview(bytes(8)), META)


def test_zipnn_leaves_the_warning_filters_alone_after_the_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_zipnn(tmp_path, monkeypatch, TORCH_WARNING)
    codec = get_codec("zipnn/1")
    before = list(warnings.filters)
    codec.encode(memoryview(bytes(8)), META)
    assert warnings.filters == before  # the first call's import restored what it changed

    class Untouchable:
        def __getattr__(self, name: str) -> None:
            raise AssertionError(f"warnings.{name} used after the import")

    monkeypatch.setattr(zipnn_codec, "warnings", Untouchable())
    assert codec.decode(memoryview(bytes(8)), META, 8) == bytes(8)
    codec.encode(memoryview(bytes(8)), META)


def test_zipnn_first_import_from_two_threads_imports_once_and_keeps_user_filters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_zipnn(tmp_path, monkeypatch, TORCH_WARNING + "\nimport time; time.sleep(0.05)")
    codec = get_codec("zipnn/1")
    start = threading.Barrier(4)
    errors: list[BaseException] = []

    def first_use() -> None:
        try:
            start.wait()
            codec.encode(memoryview(bytes(8)), META)
        except BaseException as e:  # noqa: BLE001 - reported by the assert below
            errors.append(e)

    with warnings.catch_warnings():
        before = list(warnings.filters)
        threads = [threading.Thread(target=first_use) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        assert warnings.filters == before


ZIPNN = UniformAssigner(CodecChoice(codec_id="zipnn/1"))


@pytest.mark.parametrize("chunk_size", [1000, 1 << 20])
def test_zipnn_archives_are_the_same_bytes_for_every_thread_count(tmp_path: Path, chunk_size: int) -> None:
    pytest.importorskip("zipnn")
    # A 1 MiB chunk spans several of zipnn's 256 KiB blocks, which its threads code in parallel.
    recs = [make_record(dtype, dtype, (600_001,), seed=i) for i, dtype in enumerate(sorted(ZIPNN_DTYPES))]
    files = {}
    for threads in (1, 2, 4, 8):
        path = tmp_path / f"{threads}.jbr"
        write_archive(path, recs, assign=ZIPNN, chunk_size=chunk_size, threads=threads)
        files[threads] = path.read_bytes()
        with Archive.open(path) as ar:
            assert [ar.read(r.meta.name, threads=threads) for r in recs] == [bytes(r.data) for r in recs]
    assert len(set(files.values())) == 1


@pytest.mark.parametrize("threads", [1, 4])
def test_zipnn_codes_with_the_threads_the_caller_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threads: int
) -> None:
    zipnn = pytest.importorskip("zipnn")
    built: list[object] = []
    real = zipnn.ZipNN

    def spy(**kwargs: object) -> object:
        built.append(kwargs["threads"])
        return real(**kwargs)

    monkeypatch.setattr(zipnn_codec, "_ZIPNN", spy)
    recs = [make_record("w", "float32", (3001,), seed=1, role="weight")]
    write_archive(tmp_path / "z.jbr", recs, assign=ZIPNN, chunk_size=1000, threads=threads)
    with Archive.open(tmp_path / "z.jbr") as ar:
        ar.read("w", threads=threads)
        ar.verify(threads=threads)
    compare(recs, {"z": ZIPNN}, threads=threads)
    assert len(built) > 3 * 13
    assert set(built) == {threads}


def test_zipnn_with_threads_is_a_copy_of_the_same_class() -> None:
    class Sub(ZipNNCodec):
        pass

    codec = Sub()
    threaded = codec.with_threads(4)
    assert type(threaded) is Sub
    assert threaded.params == codec.params
    assert (codec.threads, threaded.threads) == (1, 4)


def test_zipnn_bench_rows_agree_across_thread_counts() -> None:
    pytest.importorskip("zipnn")
    recs = [make_record("w", "bfloat16", (600_001,), seed=1, role="weight")]
    one, four = (compare(recs, {"z": ZIPNN}, threads=t, repeats=2) for t in (1, 4))
    assert (one.environment.threads, four.environment.threads) == (1, 4)
    for report in (one, four):
        (row,) = report.rows
        assert row.lossless
        assert row.bit_exact
        assert row.max_abs_err == 0.0
        assert row.decode_error is None
        assert len(row.encode_seconds_all) == len(row.decode_seconds_all or []) == 2
    assert one.rows[0].stored_bytes == four.rows[0].stored_bytes


def test_importing_jabara_and_codecs_does_not_import_zipnn_or_torch() -> None:
    # A subprocess, because this test session has probably imported both already.
    code = (
        "import sys, jabara, jabara.codecs\n"
        "loaded = sorted(m for m in ('zipnn', 'torch') if m in sys.modules)\n"
        "assert not loaded, loaded\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("dtype", [d for d, size in DTYPE_ITEMSIZE.items() if size > 1])
def test_bytegroup_payload_is_the_documented_layout(dtype: str) -> None:
    # The plane lengths, then each byte plane compressed with Zstandard at the level: the bytes archives hold.
    size = DTYPE_ITEMSIZE[dtype]
    rec = make_record("t", dtype, (5003,), seed=3)
    items = np.frombuffer(bytes(rec.data), dtype=np.uint8).reshape(-1, size)
    planes = [zstandard.ZstdCompressor(level=7).compress(items[:, i].tobytes()) for i in range(size)]
    expected = struct.pack(f"<{size}Q", *(len(p) for p in planes)) + b"".join(planes)
    assert get_codec("bytegroup-zstd/1", {"level": 7}).encode(memoryview(bytes(rec.data)), rec.meta) == expected


def traced_peak(fn: Callable[[], T]) -> tuple[T, int]:
    """The result of `fn` and the largest number of bytes traced at once while it ran."""
    tracemalloc.start()
    try:
        return fn(), tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


SLACK = 64 << 10


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
def test_bytegroup_decode_writes_the_chunk_once(dtype: str) -> None:
    # The output and at most two decompressed byte planes (the next one is made before the last is freed); no second
    # copy of the chunk, which a pool thread would make holding the GIL.
    size = DTYPE_ITEMSIZE[dtype]
    data = np.random.default_rng(5).integers(0, 256, (1 << 20) * size, dtype=np.uint8).tobytes()
    meta = TensorMeta(name="t", dtype=dtype, shape=(1 << 20,))
    codec = get_codec("bytegroup-zstd/1")
    payload = codec.encode(memoryview(data), meta)
    out, peak = traced_peak(lambda: codec.decode(memoryview(payload), meta, len(data)))
    assert out == data
    assert peak <= len(data) + 2 * (len(data) // size) + SLACK


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_bytegroup_encode_assembles_the_payload_once(dtype: str) -> None:
    # One byte plane and its compressed copy at a time, the compressed planes, and the payload: no second copy of
    # the payload.
    size = DTYPE_ITEMSIZE[dtype]
    data = np.random.default_rng(5).integers(0, 256, (1 << 20) * size, dtype=np.uint8).tobytes()
    meta = TensorMeta(name="t", dtype=dtype, shape=(1 << 20,))
    payload, peak = traced_peak(lambda: get_codec("bytegroup-zstd/1").encode(memoryview(data), meta))
    assert peak <= 2 * (len(data) // size) + 2 * len(payload) + SLACK
