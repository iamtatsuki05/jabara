import json
import struct
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from jabara.cli import main
from jabara.container import Archive
from jabara.errors import ArchiveFormatError
from jabara.formats.safetensors import read_safetensors, write_safetensors


def make(path: Path, metadata: dict[str, str] | None = None) -> None:
    rng = np.random.default_rng(0)
    save_file(
        {
            "a.f32": rng.standard_normal((3, 5)).astype("float32"),
            "b.f16": rng.standard_normal(7).astype("float16"),
            "c.i64": np.arange(6, dtype=np.int64).reshape(2, 3),
            "d.empty": np.zeros((0, 4), dtype=np.float32),
            "e.scalar": np.array(2.5, dtype=np.float32),
        },
        str(path),
        metadata=metadata,
    )


@pytest.mark.parametrize("metadata", [None, {"format": "pt", "note": "hi"}])
def test_read_then_write_is_byte_identical(tmp_path: Path, metadata: dict[str, str] | None) -> None:
    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    make(src, metadata)
    header, records = read_safetensors(src)
    write_safetensors(dst, header, (bytes(r.data) for r in records))
    assert dst.read_bytes() == src.read_bytes()
    if metadata:
        assert json.loads(header)["__metadata__"] == metadata


def test_records_carry_names_dtypes_shapes_and_data(tmp_path: Path) -> None:
    src = tmp_path / "in.safetensors"
    make(src)
    _, records = read_safetensors(src)
    by_name = {r.meta.name: r for r in records}
    assert {n: (r.meta.dtype, r.meta.shape) for n, r in by_name.items()} == {
        "a.f32": ("float32", (3, 5)),
        "b.f16": ("float16", (7,)),
        "c.i64": ("int64", (2, 3)),
        "d.empty": ("float32", (0, 4)),
        "e.scalar": ("float32", ()),
    }
    assert np.frombuffer(by_name["c.i64"].data, dtype="<i8").tolist() == list(range(6))
    assert all(len(r.data) == r.meta.nbytes for r in records)


def test_records_follow_file_order(tmp_path: Path) -> None:
    src = tmp_path / "in.safetensors"
    make(src)
    header, records = read_safetensors(src)
    offsets = [json.loads(header)[r.meta.name]["data_offsets"][0] for r in records]
    assert offsets == sorted(offsets)


def test_truncated_file_is_rejected(tmp_path: Path) -> None:
    src = tmp_path / "in.safetensors"
    make(src)
    src.write_bytes(src.read_bytes()[:-1])
    with pytest.raises(ArchiveFormatError, match=r"in\.safetensors"):
        read_safetensors(src)


# The dtypes of the safetensors specification (`Dtype` in safetensors/src/tensor.rs, 0.8.0) that Jabara has no
# numeric type for, with their bits per element.
SPEC_ONLY_DTYPES = {
    "F4": 4,
    "F6_E2M3": 6,
    "F6_E3M2": 6,
    "F8_E5M2": 8,
    "F8_E4M3": 8,
    "F8_E8M0": 8,
    "F8_E4M3FNUZ": 8,
    "F8_E5M2FNUZ": 8,
}


@pytest.mark.parametrize(("dtype", "bits"), SPEC_ONLY_DTYPES.items())
def test_dtype_without_a_jabara_type_round_trips_through_the_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], dtype: str, bits: int
) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    rng = np.random.default_rng(0)
    save_file({"a": rng.standard_normal(16).astype("float32")}, str(ckpt / "plain.safetensors"))
    shape = [3, 8]
    nbytes = 3 * 8 * bits // 8
    header = json.dumps(
        {"w": {"dtype": dtype, "shape": shape, "data_offsets": [0, nbytes]}, "b": f32([2], [nbytes, nbytes + 8])}
    ).encode()
    write_raw(ckpt / "model.safetensors", header, rng.bytes(nbytes + 8))
    before = {p.name: p.read_bytes() for p in ckpt.iterdir()}

    main(["compress", str(ckpt)])
    assert sorted(p.name for p in ckpt.iterdir()) == ["model.safetensors.jbr", "plain.safetensors.jbr"]
    with Archive.open(ckpt / "model.safetensors.jbr") as archive:
        w = archive.meta("w")
    assert (w.dtype, w.shape, w.role) == ("uint8", (nbytes,), "other")
    main(["decompress", str(ckpt)])
    capsys.readouterr()
    assert {p.name: p.read_bytes() for p in ckpt.iterdir()} == before


def test_reference_reader_takes_the_fp8_file_jabara_restores(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file as load_torch
    from safetensors.torch import save_file as save_torch

    src = tmp_path / "fp8.safetensors"
    w = torch.linspace(-2, 2, 12).reshape(3, 4).to(torch.float8_e4m3fn)
    save_torch({"w": w, "b": torch.ones(2)}, str(src))
    original = src.read_bytes()
    main(["compress", str(src)])
    main(["decompress", f"{src}.jbr"])
    assert src.read_bytes() == original
    assert load_torch(str(src))["w"].view(torch.uint8).equal(w.view(torch.uint8))


def test_dtype_outside_the_specification_is_refused_as_such(tmp_path: Path) -> None:
    p = tmp_path / "f9.safetensors"
    write_raw(p, json.dumps({"x": {"dtype": "F9_E5M3", "shape": [1], "data_offsets": [0, 1]}}).encode(), b"\x00")
    with pytest.raises(ArchiveFormatError, match="'F9_E5M3', which is not in the safetensors specification") as e:
        read_safetensors(p)
    assert "not a valid safetensors file" not in str(e.value)


@pytest.mark.parametrize(
    ("dtype", "shape", "offsets"),
    [
        pytest.param("F8_E4M3", [4], [0, 3], id="fp8-size-does-not-match-shape"),
        pytest.param("F4", [3], [0, 2], id="f4-size-does-not-match-shape"),
        pytest.param("F6_E2M3", [4], [0, 4], id="f6-size-does-not-match-shape"),
    ],
)
def test_dtype_without_a_jabara_type_still_checks_its_size(
    tmp_path: Path, dtype: str, shape: list[int], offsets: list[int]
) -> None:
    p = tmp_path / "bad.safetensors"
    header = json.dumps({"x": {"dtype": dtype, "shape": shape, "data_offsets": offsets}}).encode()
    write_raw(p, header, bytes(offsets[1]))
    with pytest.raises(ArchiveFormatError, match=r"bad\.safetensors"):
        read_safetensors(p)


def test_elements_that_end_inside_a_byte_are_refused(tmp_path: Path) -> None:
    p = tmp_path / "bad.safetensors"
    # 3 elements of 4 bits are 12 bits: the reference parser refuses them (MisalignedSlice), whole bytes or not.
    write_raw(p, json.dumps({"x": {"dtype": "F4", "shape": [3], "data_offsets": [0, 1]}}).encode(), bytes(1))
    with pytest.raises(ArchiveFormatError, match="end inside a byte"):
        read_safetensors(p)


def write_raw(path: Path, header: bytes, data: bytes = b"", length: int | None = None) -> None:
    path.write_bytes(struct.pack("<Q", len(header) if length is None else length) + header + data)


def f32(shape: object, offsets: object) -> dict[str, object]:
    return {"dtype": "F32", "shape": shape, "data_offsets": offsets}


@pytest.mark.parametrize(
    ("header", "data"),
    [
        pytest.param({"x": f32([-1, -2], [0, 8])}, bytes(8), id="negative-shape"),
        pytest.param({"x": f32("ab", [0, 4])}, bytes(4), id="string-shape"),
        pytest.param({"x": f32([1.0], [0, 4])}, bytes(4), id="float-shape"),
        pytest.param({"x": f32([1], [0.0, 4.0])}, bytes(4), id="float-offsets"),
        pytest.param({"x": {"dtype": "U8", "shape": [1], "data_offsets": [False, True]}}, bytes(1), id="bool-offsets"),
        pytest.param({"x": f32([1], [0, 4, 4])}, bytes(4), id="three-offsets"),
        pytest.param({"x": 5}, b"", id="entry-not-object"),
        pytest.param({"__metadata__": {"k": 1}, "x": f32([1], [0, 4])}, bytes(4), id="non-string-metadata"),
        pytest.param(b"[" * 100_000, b"", id="deeply-nested"),
        pytest.param({"x": f32([2], [0, 4])}, bytes(4), id="size-does-not-match-shape"),
        pytest.param({"a": f32([1], [0, 4]), "b": f32([1], [8, 12])}, bytes(12), id="gap"),
        pytest.param({"a": f32([2], [0, 8]), "b": f32([1], [4, 8])}, bytes(8), id="overlap"),
    ],
)
def test_invalid_file_is_rejected(tmp_path: Path, header: dict[str, object] | bytes, data: bytes) -> None:
    p = tmp_path / "bad.safetensors"
    write_raw(p, header if isinstance(header, bytes) else json.dumps(header).encode(), data)
    with pytest.raises(ArchiveFormatError, match=r"bad\.safetensors"):
        read_safetensors(p)


def test_header_length_past_the_end_is_rejected(tmp_path: Path) -> None:
    p = tmp_path / "bad.safetensors"
    write_raw(p, b"{}", length=2**64 - 1)
    with pytest.raises(ArchiveFormatError, match=r"bad\.safetensors"):
        read_safetensors(p)


@pytest.mark.parametrize(
    ("header", "size"),
    [
        pytest.param({"b": f32([1], [0, 4]), "a": f32([0], [0, 0])}, 4, id="empty-listed-after-same-offset"),
        pytest.param({"b": f32([1], [4, 8]), "a": f32([1], [0, 4])}, 8, id="listed-out-of-offset-order"),
    ],
)
def test_header_order_does_not_change_the_rebuild(tmp_path: Path, header: dict[str, object], size: int) -> None:
    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    write_raw(src, json.dumps(header).encode(), bytes(range(size)))
    load_file(str(src))  # the reference reader accepts the file
    header_bytes, records = read_safetensors(src)
    assert sorted(r.meta.name for r in records) == sorted(header)
    write_safetensors(dst, header_bytes, (bytes(r.data) for r in records))
    assert dst.read_bytes() == src.read_bytes()


def test_write_rejects_mismatched_data_and_leaves_no_file(tmp_path: Path) -> None:
    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    make(src)
    header, records = read_safetensors(src)
    with pytest.raises(ValueError, match="do not match"):
        write_safetensors(dst, header, (bytes(r.data) for r in records[:-1]))
    assert list(tmp_path.glob("out*")) == []


def test_bfloat16_is_read_with_its_size(tmp_path: Path) -> None:
    header = json.dumps({"x": {"dtype": "BF16", "shape": [3], "data_offsets": [0, 6]}}).encode()
    p = tmp_path / "bf16.safetensors"
    p.write_bytes(struct.pack("<Q", len(header)) + header + bytes(range(6)))
    _, (record,) = read_safetensors(p)
    assert (record.meta.dtype, record.meta.shape, bytes(record.data)) == ("bfloat16", (3,), bytes(range(6)))
