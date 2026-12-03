from __future__ import annotations

import copy
import subprocess
import sys
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from pydantic import JsonValue

from jabara.assign import CodecChoice, UniformAssigner
from jabara.container import Archive, BaseRef, write_archive
from jabara.errors import (
    ArchiveFormatError,
    BaseMismatchError,
    MissingBaseError,
    UnsupportedDtypeError,
    UnsupportedStateError,
)
from jabara.schemas import MuonSchema, OptimizerSchema, WeightsSchema
from jabara.torch import load_state, save_state
from tests.jabara.statecmp import assert_same_state

HAS_MUON = hasattr(torch.optim, "Muon")

OPTIMIZERS: dict[str, Callable[[list[Any]], torch.optim.Optimizer]] = {
    "adamw": lambda p: torch.optim.AdamW(p, lr=1e-2),
    "sgd": lambda p: torch.optim.SGD(p, lr=1e-2, momentum=0.9),
}
if HAS_MUON:
    OPTIMIZERS["muon"] = lambda p: torch.optim.Muon(p, lr=0.02)

KINDS = [pytest.param(k, id=k) for k in OPTIMIZERS]


def make_params(kind: str) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    shapes: list[tuple[tuple[int, ...], torch.dtype]] = [((4, 3), torch.float32), ((5, 4), torch.bfloat16)]
    if kind != "muon":
        shapes += [((3,), torch.float16), ((), torch.float32), ((0, 2), torch.float32)]
    return [torch.randn(s, generator=g).to(d).requires_grad_() for s, d in shapes]


def stepped(kind: str) -> torch.optim.Optimizer:
    params = make_params(kind)
    opt = OPTIMIZERS[kind](params)
    g = torch.Generator().manual_seed(1)
    for _ in range(2):
        for p in params:
            p.grad = torch.randn(p.shape, generator=g).to(p.dtype)
        opt.step()
    return opt


@pytest.mark.parametrize("kind", KINDS)
def test_optimizer_state_round_trips_bit_for_bit(tmp_path: Path, kind: str) -> None:
    opt = stepped(kind)
    for state in opt.state.values():
        for v in state.values():
            if v.dim() >= 1 and v.numel() >= 2 and v.is_floating_point():
                v.view(-1)[0] = float("nan")
                v.view(-1)[1] = -0.0
    sd = opt.state_dict()
    sd["param_groups"][0]["extra"] = (float("inf"), float("-inf"), float("nan"), (1, 2.5))
    sd["param_groups"][0]["flag"] = None
    schema = MuonSchema() if kind == "muon" else OptimizerSchema()
    save_state(sd, tmp_path / "opt.jbr", schema=schema)
    assert_same_state(load_state(tmp_path / "opt.jbr"), sd)


def test_state_dtypes_cover_bfloat16_and_float16(tmp_path: Path) -> None:
    sd = stepped("adamw").state_dict()
    dtypes = {v.dtype for s in sd["state"].values() for v in s.values()}
    assert {torch.bfloat16, torch.float16} <= dtypes
    save_state(sd, tmp_path / "a.jbr")
    assert_same_state(load_state(tmp_path / "a.jbr"), sd)


def test_default_schema_names_optimizer_roles(tmp_path: Path) -> None:
    save_state(stepped("adamw").state_dict(), tmp_path / "a.jbr")
    save_state(stepped("sgd").state_dict(), tmp_path / "s.jbr")
    with Archive.open(tmp_path / "a.jbr") as a, Archive.open(tmp_path / "s.jbr") as s:
        assert {"adam_m", "adam_v", "step"} <= {t.meta.role for t in a.stats()}
        assert "momentum" in {t.meta.role for t in s.stats()}


def test_weights_schema_and_nested_leaves(tmp_path: Path) -> None:
    obj = {"b": (1, [2.0, None, "x"]), "a": {3: torch.arange(4), "k": True}}
    save_state(obj, tmp_path / "w.jbr", schema=WeightsSchema())
    assert_same_state(load_state(tmp_path / "w.jbr"), obj)
    with Archive.open(tmp_path / "w.jbr") as ar:
        assert {t.meta.role for t in ar.stats()} == {"weight"}


def test_parameters_and_requires_grad_survive(tmp_path: Path) -> None:
    state = {
        "param": torch.nn.Parameter(torch.ones(3)),
        "frozen": torch.nn.Parameter(torch.ones(2), requires_grad=False),
        "grad": torch.ones(2).requires_grad_(),
        "plain": torch.arange(4),
        "nested": [torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.bfloat16))],
    }
    save_state(state, tmp_path / "p.jbr")
    back = load_state(tmp_path / "p.jbr")
    assert_same_state(back, state)
    assert isinstance(back, dict)
    assert type(back["param"]) is torch.nn.Parameter
    assert back["param"].requires_grad


def test_unsupported_dtype_names_the_path(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedDtypeError, match="x/y"):
        save_state({"x": {"y": torch.zeros(2, dtype=torch.float8_e4m3fn)}}, tmp_path / "f.jbr")
    assert not list(tmp_path.iterdir())


def test_unsupported_leaf_names_the_path(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedStateError, match="a/b"):
        save_state({"a": {"b": object()}}, tmp_path / "f.jbr")


class SubTensor(torch.Tensor):
    pass


class SubParameter(torch.nn.Parameter):
    pass


@pytest.mark.parametrize(
    "make",
    [lambda: torch.ones(2).as_subclass(SubTensor), lambda: SubParameter(torch.ones(2))],
    ids=["tensor", "param"],
)
def test_tensor_subclass_is_refused_and_names_the_path(tmp_path: Path, make: Callable[[], torch.Tensor]) -> None:
    # Restoring the subclass would mean importing a class named in the file, which is what pickle does.
    with pytest.raises(UnsupportedStateError, match="a/b"):
        save_state({"a": {"b": make()}}, tmp_path / "f.jbr")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "make",
    [lambda: torch.ones(2, 2).to_sparse(), lambda: torch.empty(2, device="meta")],
    ids=["sparse", "meta"],
)
def test_sparse_and_meta_tensors_are_refused_and_name_the_path(
    tmp_path: Path, make: Callable[[], torch.Tensor]
) -> None:
    with pytest.raises(UnsupportedStateError, match="a/b"):
        save_state({"a": {"b": make()}}, tmp_path / "f.jbr")
    assert not list(tmp_path.iterdir())


def test_conjugate_and_negative_views_store_the_values_they_show(tmp_path: Path) -> None:
    z = torch.tensor([1 + 2j, -3 - 4j], dtype=torch.complex64)
    one = torch.tensor([5 + 6j], dtype=torch.complex64)  # one item: the negative view is contiguous, so not copied
    save_state({"conj": z.conj(), "neg": z.conj().imag, "neg1": one.conj().imag}, tmp_path / "c.jbr")
    expected = {
        "conj": torch.tensor([1 - 2j, -3 + 4j]),
        "neg": torch.tensor([-2.0, 4.0]),
        "neg1": torch.tensor([-6.0]),
    }
    assert_same_state(load_state(tmp_path / "c.jbr"), expected)


def test_importing_jabara_does_not_import_torch() -> None:
    code = "import sys, jabara; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_torch_module_imports_without_torch_installed() -> None:
    code = "import sys; sys.modules['torch'] = None; import jabara, jabara.container, jabara.torch, jabara.files"
    subprocess.run([sys.executable, "-c", code], check=True)


def make_trainer(kind: str, seed: int) -> tuple[torch.nn.Module, torch.optim.Optimizer]:
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8, bias=False), torch.nn.Tanh(), torch.nn.Linear(8, 2, bias=False))
    return model, OPTIMIZERS[kind](list(model.parameters()))


def train(model: torch.nn.Module, opt: torch.optim.Optimizer, steps: int) -> None:
    g = torch.Generator().manual_seed(7)
    x, y = torch.randn(16, 4, generator=g), torch.randn(16, 2, generator=g)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.mse_loss(model(x), y).backward()
        opt.step()


@pytest.mark.parametrize("kind", KINDS)
def test_resume_is_bit_identical_to_uninterrupted_run(tmp_path: Path, kind: str) -> None:
    n, m = 5, 7
    ref_model, ref_opt = make_trainer(kind, seed=0)
    train(ref_model, ref_opt, n + m)

    model, opt = make_trainer(kind, seed=0)
    train(model, opt, n)
    save_state({"model": model.state_dict(), "optimizer": opt.state_dict()}, tmp_path / "ckpt.jbr")

    model, opt = make_trainer(kind, seed=99)
    restored: Any = load_state(tmp_path / "ckpt.jbr")
    model.load_state_dict(restored["model"])
    opt.load_state_dict(restored["optimizer"])
    train(model, opt, m)

    assert_same_state(dict(model.state_dict()), dict(ref_model.state_dict()))
    assert_same_state(opt.state_dict(), ref_opt.state_dict())


def test_model_state_dict_saves_without_a_cast(tmp_path: Path) -> None:
    model, _ = make_trainer("adamw", seed=3)
    state = {"model": model.state_dict()}
    save_state(state, tmp_path / "m.jbr")
    out: Any = load_state(tmp_path / "m.jbr")
    assert type(out["model"]) is OrderedDict
    assert_same_state(out, state)


DELTA = UniformAssigner(CodecChoice(codec_id="xor-delta/1"))


def adamw_pair() -> tuple[dict[str, Any], dict[str, Any]]:
    model, opt = make_trainer("adamw", seed=0)
    train(model, opt, 3)
    old = {"model": model.state_dict(), "optimizer": copy.deepcopy(opt.state_dict())}
    train(model, opt, 1)
    return old, {"model": model.state_dict(), "optimizer": opt.state_dict()}


def test_delta_state_round_trips_through_base(tmp_path: Path) -> None:
    old, new = adamw_pair()
    save_state(old, tmp_path / "old.jbr")
    with Archive.open(tmp_path / "old.jbr") as base:
        save_state(new, tmp_path / "new.jbr", assign=DELTA, base=base)
        assert_same_state(load_state(tmp_path / "new.jbr", base=base), new)
    with Archive.open(tmp_path / "new.jbr") as ar:
        codecs = {t.meta.name: t.codec for t in ar.stats()}
        assert isinstance(ar.index.base, BaseRef)  # one base: format 1, as 0.1.0 writes it
        assert ar.index.base.name == "old.jbr"
    assert set(codecs.values()) == {"xor-delta/1"}


def test_delta_state_needs_the_right_base(tmp_path: Path) -> None:
    old, new = adamw_pair()
    save_state(old, tmp_path / "old.jbr")
    save_state(new, tmp_path / "other.jbr")
    with Archive.open(tmp_path / "old.jbr") as base:
        save_state(new, tmp_path / "new.jbr", assign=DELTA, base=base)
    with pytest.raises(MissingBaseError):
        load_state(tmp_path / "new.jbr")
    with Archive.open(tmp_path / "other.jbr") as other, pytest.raises(BaseMismatchError):
        load_state(tmp_path / "new.jbr", base=other)


def test_save_state_refuses_to_write_over_its_own_base(tmp_path: Path) -> None:
    old, new = adamw_pair()
    save_state(old, tmp_path / "old.jbr")
    before = (tmp_path / "old.jbr").read_bytes()
    with Archive.open(tmp_path / "old.jbr") as base, pytest.raises(ValueError, match="base"):
        save_state(new, tmp_path / "old.jbr", assign=DELTA, base=base)
    assert (tmp_path / "old.jbr").read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["old.jbr"]


def test_load_state_refuses_an_archive_that_save_state_did_not_write(tmp_path: Path) -> None:
    write_archive(tmp_path / "a.jbr", [], source={"kind": "safetensors", "header": "{}"})
    with pytest.raises(ArchiveFormatError, match="not an archive written by save_state"):
        load_state(tmp_path / "a.jbr")


@pytest.mark.parametrize(
    "attrs",
    [{"parameter": 1}, {"requires_grad": "yes"}, {"surprise": True}, {"parameter": True, "requires_grad": False}],
)
def test_crafted_tensor_attributes_raise_archive_format_error(tmp_path: Path, attrs: dict[str, Any]) -> None:
    from jabara.types import TensorMeta, TensorRecord

    meta = TensorMeta(name="w", dtype="float32", shape=(2,))
    skeleton: JsonValue = {"$t": ["w", attrs]}
    write_archive(tmp_path / "a.jbr", [TensorRecord(meta, bytes(8))], skeleton=skeleton, source={"kind": "torch"})
    with pytest.raises(ArchiveFormatError):
        load_state(tmp_path / "a.jbr")


def test_requires_grad_on_an_integer_tensor_raises_archive_format_error(tmp_path: Path) -> None:
    from jabara.types import TensorMeta, TensorRecord

    meta = TensorMeta(name="w", dtype="int64", shape=(2,))
    skeleton: JsonValue = {"$t": ["w", {"requires_grad": True}]}
    write_archive(tmp_path / "a.jbr", [TensorRecord(meta, bytes(16))], skeleton=skeleton, source={"kind": "torch"})
    with pytest.raises(ArchiveFormatError):
        load_state(tmp_path / "a.jbr")


def test_skeleton_naming_a_missing_tensor_raises_archive_format_error(tmp_path: Path) -> None:
    write_archive(tmp_path / "a.jbr", [], skeleton={"$t": "ghost"}, source={"kind": "torch"})
    with pytest.raises(ArchiveFormatError, match="ghost"):
        load_state(tmp_path / "a.jbr")


class Versioned(torch.nn.Module):
    """Loads only with its version from `local_metadata`, as torchvision's MNASNet does."""

    _version = 2

    def __init__(self) -> None:
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4))

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        version = local_metadata.get("version")
        if version not in (1, 2):
            raise ValueError(f"version should be set to 1 or 2 instead of {version}")
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )


def test_versioned_module_loads_its_restored_state_dict(tmp_path: Path) -> None:
    save_state({"state_dict": Versioned().state_dict()}, tmp_path / "v.jbr")
    restored: Any = load_state(tmp_path / "v.jbr")
    Versioned().load_state_dict(restored["state_dict"])


def stepped_checkpoint() -> dict[str, Any]:
    model = Versioned()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    model.body(torch.randn(5, 3)).sum().backward()
    opt.step()
    plain: OrderedDict[str, Any] = OrderedDict(w=torch.ones(2), n=3)
    return {
        "epoch": 1,
        "state_dict": model.state_dict(),
        "optimizer": opt.state_dict(),
        "plain": plain,
        "nested": [OrderedDict(inner=torch.nn.Linear(2, 2).state_dict()), (plain.copy(),)],
    }


def test_every_ordered_dict_comes_back_with_its_metadata(tmp_path: Path) -> None:
    checkpoint = stepped_checkpoint()
    save_state(checkpoint, tmp_path / "c.jbr")
    restored: Any = load_state(tmp_path / "c.jbr")
    assert_same_state(restored, checkpoint)  # compares `_metadata`: type, keys, order, values
    metadata = restored["state_dict"]._metadata
    assert type(metadata) is OrderedDict
    assert list(metadata) == ["", "body", "body.0", "body.1"]
    assert metadata[""] == {"version": 2}
    assert type(metadata[""]) is dict
    assert not hasattr(restored["plain"], "_metadata")
    assert restored["nested"][0]["inner"]._metadata == checkpoint["nested"][0]["inner"]._metadata


def test_data_parallel_state_dict_keeps_its_metadata(tmp_path: Path) -> None:
    state = torch.nn.DataParallel(Versioned()).state_dict()
    assert next(iter(state)).startswith("module.")
    save_state(state, tmp_path / "dp.jbr")
    restored: Any = load_state(tmp_path / "dp.jbr")
    assert_same_state(restored, state)
    assert list(restored._metadata) == ["", "module", "module.body", "module.body.0", "module.body.1"]
    torch.nn.DataParallel(Versioned()).load_state_dict(restored)


def test_metadata_holding_a_tensor_is_refused_naming_the_path(tmp_path: Path) -> None:
    state: Any = torch.nn.Linear(2, 2).state_dict()
    state._metadata[""]["version"] = torch.tensor(1)
    with pytest.raises(UnsupportedStateError, match="'m/_metadata//version'"):
        save_state({"m": state}, tmp_path / "x.jbr")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "map_location",
    [torch.float16, (0, "cpu"), {"cpu": "cpu"}, lambda storage, loc: storage],
    ids=["dtype", "tuple", "dict", "callable"],
)
def test_map_location_that_is_not_a_device_is_refused_before_reading(tmp_path: Path, map_location: object) -> None:
    # A missing file would raise first if the check came after the archive was opened.
    with pytest.raises(ValueError, match="map_location"):
        load_state(tmp_path / "missing.jbr", map_location=map_location)  # type: ignore[arg-type]  # the wrong type under test


@pytest.mark.parametrize("map_location", ["meta", torch.device("meta")], ids=["str", "device"])
def test_map_location_meta_is_refused_before_reading(tmp_path: Path, map_location: str | torch.device) -> None:
    # A meta tensor has no data, so loading onto it would not restore the saved bytes; `save_state` refuses them too.
    with pytest.raises(ValueError, match="meta"):
        load_state(tmp_path / "missing.jbr", map_location=map_location)


def test_map_location_string_that_is_not_a_device_is_refused(tmp_path: Path) -> None:
    save_state({"w": torch.ones(2)}, tmp_path / "w.jbr")
    with pytest.raises(RuntimeError, match="not-a-device"):
        load_state(tmp_path / "w.jbr", map_location="not-a-device")


ALL_DTYPES = [
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.complex64,
    torch.complex128,
]


@pytest.mark.parametrize("map_location", [None, "cpu", torch.device("cpu")], ids=["none", "str", "device"])
def test_device_map_location_keeps_every_dtype(tmp_path: Path, map_location: str | torch.device | None) -> None:
    state = {str(d): torch.ones(3, dtype=d) for d in ALL_DTYPES}
    save_state(state, tmp_path / "d.jbr")
    back = load_state(tmp_path / "d.jbr", map_location=map_location)
    assert isinstance(back, dict)
    assert {k: v.dtype for k, v in back.items()} == {k: v.dtype for k, v in state.items()}
    assert_same_state(back, state)


# --- the archive of a torch file: errors name the archive ---


def archive_of_torch_file(tmp_path: Path, obj: object) -> Path:
    import warnings

    from jabara.files import compress_file

    torch.save(obj, tmp_path / "optimizer.pt")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # roles unknown for a file that does not load with weights_only=True
        compress_file(tmp_path / "optimizer.pt")
    return tmp_path / "optimizer.pt.jbr"


def without_first_tensor(archive: Path) -> Path:
    """The archive of a torch file rewritten without its first tensor, as a damaged or crafted archive would be."""
    import numpy as np

    from jabara.types import TensorRecord

    with Archive.open(archive) as a:
        names = a.names()
        records = [TensorRecord(a.meta(n), np.frombuffer(a.read(n), dtype=np.uint8)) for n in names[1:]]
        source = a.index.source
    out = archive.with_name("missing.pt.jbr")
    write_archive(out, records, source=source)
    return out


def messages(e: BaseException) -> str:
    """The text of `e` and of every exception it was raised from or during."""
    seen: list[str] = []
    while e is not None:
        seen.append(str(e))
        e = e.__cause__ or e.__context__  # type: ignore[assignment]
    return "\n".join(seen)


@pytest.mark.parametrize("case", ["missing tensor", "refused pickle", "changed bytes"])
def test_errors_on_the_archive_of_a_torch_file_name_the_archive_and_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    import argparse
    import tempfile

    (scratch := tmp_path / "scratch").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    (given := tmp_path / "given").mkdir()
    if case == "missing tensor":
        archive = without_first_tensor(archive_of_torch_file(given, {"w": torch.ones(100), "v": torch.zeros(100)}))
        expected = f"{archive}: a stored tensor does not fit its place in the file"
    elif case == "refused pickle":
        archive = archive_of_torch_file(given, {"w": torch.ones(3), "ns": argparse.Namespace(a=1)})
        expected = f"{archive}: the torch file in it does not load with weights_only=True (UnpicklingError)"
    else:
        archive = archive_of_torch_file(given, {"w": torch.ones(3)})
        with Archive.open(archive) as a:
            from jabara.types import TensorRecord

            remainder = a.read("(remainder)")
            records = [TensorRecord(a.meta("(remainder)"), b"XX" + remainder[2:])]
            others = [TensorRecord(a.meta(n), a.read(n)) for n in a.names() if n != "(remainder)"]
            source = a.index.source
        archive = given / "changed.pt.jbr"
        write_archive(archive, others + records, source=source)
        expected = f"{archive}: the rebuilt file does not match the CRC-32 of the original"
    with pytest.raises(ArchiveFormatError) as raised:
        load_state(archive)
    assert str(raised.value) == expected
    assert str(scratch) not in messages(raised.value)
    assert list(scratch.iterdir()) == []


# --- a path that is a link ---


@pytest.mark.parametrize("kind", ["symbolic", "hard"])
def test_save_state_through_a_link_replaces_the_name_and_leaves_the_other_alone(tmp_path: Path, kind: str) -> None:
    """`save_state` writes a new archive under a temporary name and renames it over `path`, as Lightning's
    `TorchCheckpointIO` does (not through the link, as `torch.save` does): the name becomes a regular archive, and the
    file that the link reached keeps its data under its other name."""
    import hashlib
    import os

    other = tmp_path / "other.jbr"
    save_state({"w": torch.zeros(3)}, other)
    digest, inode = hashlib.sha256(other.read_bytes()).hexdigest(), other.stat().st_ino
    name = tmp_path / "name.jbr"
    if kind == "symbolic":
        name.symlink_to(other)
    else:
        os.link(other, name)
    assert_same_state(load_state(name), {"w": torch.zeros(3)})
    save_state({"w": torch.ones(3)}, name)
    assert not name.is_symlink()
    assert name.stat().st_nlink == 1
    assert name.stat().st_ino != inode
    assert_same_state(load_state(name), {"w": torch.ones(3)})
    assert (other.stat().st_ino, other.stat().st_nlink) == (inode, 1)
    assert hashlib.sha256(other.read_bytes()).hexdigest() == digest


def test_save_state_replaces_a_dangling_link_by_an_archive_and_creates_no_target(tmp_path: Path) -> None:
    name = tmp_path / "latest.jbr"
    name.symlink_to(tmp_path / "elsewhere" / "step-100.jbr")
    save_state({"w": torch.ones(3)}, name)
    assert not name.is_symlink()
    assert not (tmp_path / "elsewhere").exists()
    assert_same_state(load_state(name), {"w": torch.ones(3)})


def test_the_archive_of_a_torch_file_loads_when_torch_maps_files_by_default(tmp_path: Path) -> None:
    from torch.utils.serialization import config

    archive = archive_of_torch_file(tmp_path, {"w": torch.arange(4.0)})
    before = config.load.mmap
    config.load.mmap = True
    try:
        assert_same_state(load_state(archive), {"w": torch.arange(4.0)})
    finally:
        config.load.mmap = before
