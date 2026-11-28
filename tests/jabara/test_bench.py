from __future__ import annotations

import json
import platform
import sys
import time
import tracemalloc
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from jabara.assign import Assigner, CodecChoice, DefaultAssigner, RoleAssigner, UniformAssigner
from jabara.bench import BenchReport, BenchRow, candidates_for, compare
from jabara.codecs import Codec, get_codec, register_codec
from jabara.errors import MissingBaseError, MissingDependencyError
from jabara.types import TensorMeta, TensorRecord, as_memoryview
from tests.jabara.conftest import make_record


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
        assert r.lossless and r.bit_exact and r.max_abs_err == 0.0
        assert r.encode_seconds > 0 and r.decode_seconds is not None and r.decode_seconds > 0
    assert report.bench == 1 and report.environment.repeats == 2 and report.environment.threads == 2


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
    assert row.decode_seconds is None and row.decode_seconds_all is None
    assert row.decode_error is not None and "checksum mismatch" in row.decode_error
    assert not row.bit_exact and row.max_abs_err is None
    assert BenchRow.model_validate_json(row.model_dump_json()) == row
    with pytest.raises(ValidationError, match="decode_seconds exactly when"):
        BenchRow.model_validate({**row.model_dump(), "decode_seconds": 0.01})


def test_lossy_candidate_error_is_recomputed() -> None:
    recs = [make_record("w", "float32", (400,), seed=4, role="weight")]
    row = compare(recs, {"lowbit": uniform("test-lowbit/1")}).rows[0]
    original = np.frombuffer(bytes(recs[0].data), dtype="<f4")
    cleared = (np.frombuffer(bytes(recs[0].data), dtype=np.uint8) & 0xFE).tobytes()
    expected = float(np.abs(original.astype(np.float64) - np.frombuffer(cleared, dtype="<f4")).max())
    assert not row.lossless and not row.bit_exact
    assert row.max_abs_err == expected > 0


def test_quant_candidates_report_their_error() -> None:
    recs = [make_record("w", "float32", (400,), seed=4, role="weight")]
    rows = compare(recs, {"q": uniform("quant8-linear/1"), "z": uniform("zipnn/1")}).rows
    q, z = rows
    assert not q.lossless and not q.bit_exact and q.max_abs_err is not None and q.max_abs_err > 0
    assert z.lossless and z.bit_exact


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


@register_codec
class Sleepy(Codec):
    """Lossless identity whose encode and decode each take a known time per chunk."""

    id = "test-sleepy/1"
    lossless = True
    encode_delay = 0.03
    decode_delay = 0.0

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        time.sleep(self.encode_delay)
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        time.sleep(self.decode_delay)
        return bytes(payload)


@register_codec
class SlowCheck(Sleepy):
    """Lossy and instant to encode; decoding is slow, and the writer's error check decodes once."""

    id = "test-slowcheck/1"
    lossless = False
    encode_delay = 0.0
    decode_delay = 0.2


def one_chunk() -> list[TensorRecord]:
    return [make_record("w", "float32", (100,), seed=1, role="weight")]


def test_seconds_measure_the_codec_and_nothing_else() -> None:
    row = compare(one_chunk(), {"s": uniform("test-sleepy/1")}, threads=1, repeats=2).rows[0]
    assert 0.03 <= row.encode_seconds < 0.03 + 0.02
    assert row.decode_seconds is not None and row.decode_seconds < 0.02


def test_lossy_error_check_is_not_timed() -> None:
    row = compare(one_chunk(), {"s": uniform("test-slowcheck/1")}, threads=1).rows[0]
    assert row.encode_seconds < 0.05
    assert row.decode_seconds is not None and 0.2 <= row.decode_seconds < 0.25
    assert row.max_abs_err == 0.0 and not row.lossless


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


def test_encode_seconds_match_a_direct_timing_of_the_same_codec() -> None:
    # Guards what `encode_seconds` times: a change that times something else (the CRC, a check decode, the
    # whole archive) moves it far outside this generous band around timing `Codec.encode` on the same bytes.
    record = make_record("w", "float32", (1 << 20,), seed=5, role="weight")  # 4 MiB, one chunk
    codec = get_codec("zstd/1")
    data = as_memoryview(record.data)

    def direct() -> float:
        best = float("inf")
        for _ in range(7):
            start = time.perf_counter()
            codec.encode(data, record.meta, None)
            best = min(best, time.perf_counter() - start)
        return best

    direct()  # warm up
    row = compare([record], {"z": uniform("zstd/1")}, threads=1, repeats=7).rows[0]
    ratio = row.encode_seconds / direct()
    assert 0.4 < ratio < 2.5, ratio


def test_data_length_must_match_the_metadata() -> None:
    meta = TensorMeta(name="b", dtype="float32", shape=(1000,), role="weight")
    with pytest.raises(ValueError, match="tensor 'b': got 40 bytes, expected 4000"):
        compare([TensorRecord(meta, bytes(40))], {"raw": uniform("raw/1")})


def test_default_candidates_skip_a_codec_whose_package_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "zipnn", None)  # makes `import zipnn` raise ImportError
    with pytest.warns(UserWarning, match=r"skipped zipnn/1: .*jabara\[zipnn\]"):
        cands = candidates_for()
    assert "zipnn/1" not in cands and {"raw/1", "zstd/1", "bytegroup-zstd/1"} <= set(cands)
    compare(one_chunk(), {i: cands[i] for i in ("raw/1", "zstd/1")})
    with pytest.raises(MissingDependencyError, match="zipnn"):
        compare(one_chunk(), candidates_for(["zipnn/1"]))


def test_rows_and_environment_record_what_reproduces_them() -> None:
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
        assert len(r.encode_seconds_all) == 3 and r.encode_seconds == min(r.encode_seconds_all)
        assert r.decode_seconds_all is not None and len(r.decode_seconds_all) == 3
        assert r.decode_seconds == min(r.decode_seconds_all)
    env = report.environment
    assert env.machine == platform.machine() and env.cpu_model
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
