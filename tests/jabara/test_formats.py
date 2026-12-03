"""Checkpoint file formats: the registry, and the torch-zip format on the files that frameworks write."""

from __future__ import annotations

import argparse
import collections
import hashlib
import os
import random
import re
import shutil
import sys
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pytest
import torch

from jabara.assign import Assigner, CodecChoice, RoleAssigner, UniformAssigner
from jabara.container import Archive
from jabara.errors import ArchiveFormatError, RolesUnknownWarning
from jabara.files import REMAINDER, SUFFIX, compress_dir, compress_file, decompress_file, load_records
from jabara.formats import CheckpointFormat, Split, format_of_file, register_format
from jabara.torch import load_state, save_state
from tests.jabara.statecmp import assert_same_state

DATA = Path(__file__).parent / "data"


class AttributeDict(
    dict[str, object]
):  # a class outside PyTorch's weights_only allow-list, as Lightning's hparams can be
    pass


@dataclass
class FragmentAddress:  # DeepSpeed keeps one per parameter in its ZeRO optimizer state
    numel: int
    start: int


class LossScaler:  # DeepSpeed keeps its loss scaler object in its ZeRO optimizer state
    def __init__(self) -> None:
        self.cur_scale = 1.0


class Payload:
    """Unpickling this would create the directory `marker`."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return os.mkdir, (str(self.marker),)


def trained() -> tuple[torch.nn.Module, torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.LayerNorm(16), torch.nn.Linear(16, 4))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2)
    for _ in range(3):
        model(torch.randn(2, 8)).sum().backward()
        opt.step()
        sched.step()
        opt.zero_grad()
    return model, opt, sched


def lightning(
    sd: object, opt: torch.optim.Optimizer, sched: torch.optim.lr_scheduler.LRScheduler
) -> dict[str, object]:
    """The keys `Trainer.save_checkpoint` writes, with hyperparameters as the plain dict it stores by default."""
    return {
        "epoch": 0,
        "global_step": 3,
        "pytorch-lightning_version": "2.5.0",
        "state_dict": sd,
        "loops": {"fit_loop": {"state_dict": {}, "epoch_progress": {"total": {"ready": 1, "completed": 0}}}},
        "callbacks": {"ModelCheckpoint{'monitor': None}": {"best_model_path": "", "kth_value": torch.tensor(1.5)}},
        "optimizer_states": [opt.state_dict()],
        "lr_schedulers": [sched.state_dict()],
        "hparams_name": "kwargs",
        "hyper_parameters": {"lr": 1e-3},
    }


def layouts() -> dict[str, tuple[str, object, bool]]:
    """(file name, object, whether torch.load(weights_only=True) reads it) per layout, built the way each framework
    builds it."""
    model, opt, sched = trained()
    sd = model.state_dict()
    deepspeed_model = {
        "module": sd,
        "buffer_names": [],
        "optimizer": None,
        "param_shapes": [collections.OrderedDict((k, v.shape) for k, v in sd.items())],  # torch.Size values
        "lr_scheduler": None,
        "global_steps": 3,
        "dp_world_size": 1,
        "ds_config": {"train_batch_size": 2},
        "ds_version": "0.16.0",
    }
    deepspeed_optim = {
        "optimizer_state_dict": {
            "loss_scaler": LossScaler(),
            "base_optimizer_state": opt.state_dict(),
            "single_partition_of_fp32_groups": [torch.cat([p.detach().flatten() for p in model.parameters()])],
            "zero_stage": 2,
            "param_slice_mappings": [collections.OrderedDict({"0.weight": FragmentAddress(128, 0)})],
        },
        "ds_version": "0.16.0",
    }
    megatron = {
        "args": argparse.Namespace(hidden_size=16),
        "checkpoint_version": 3.1,
        "iteration": 3,
        "model": sd,
        "optimizer": opt.state_dict(),
        "rng_state": [{"random_rng_state": random.getstate(), "np_rng_state": np.random.RandomState(0).get_state()}],
    }
    return {
        "transformers-model": ("pytorch_model.bin", sd, True),
        "transformers-optimizer": ("optimizer.pt", opt.state_dict(), True),
        "accelerate-optimizer": ("optimizer.bin", opt.state_dict(), True),
        "lightning": ("epoch=0-step=3.ckpt", lightning(sd, opt, sched), True),
        "lightning-class-hparams": (
            "last.ckpt",
            {**lightning(sd, opt, sched), "hyper_parameters": AttributeDict()},
            False,
        ),
        "deepspeed-model-states": ("mp_rank_00_model_states.pt", deepspeed_model, True),
        "deepspeed-optim-states": ("zero_pp_rank_0_mp_rank_00_optim_states.pt", deepspeed_optim, False),
        "megatron": ("model_optim_rng.pt", megatron, False),
    }


LAYOUTS = layouts()
WITH_MOMENTS = {"transformers-optimizer", "accelerate-optimizer", "lightning"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.mark.parametrize("layout", LAYOUTS)
def test_every_layout_comes_back_byte_for_byte(layout: str, tmp_path: Path) -> None:
    name, obj, readable = LAYOUTS[layout]
    path = tmp_path / name
    torch.save(obj, path)
    before = sha(path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compress_file(path)
    assert [issubclass(w.category, RolesUnknownWarning) for w in caught] == ([] if readable else [True])
    assert not path.exists()
    with Archive.open(path.with_name(name + SUFFIX)) as archive:
        archive.verify()
        roles = {archive.meta(n).role for n in archive.names() if n != REMAINDER}
    assert ("adam_m" in roles) == (readable and layout in WITH_MOMENTS)
    if not readable:
        assert roles == {"other"}
    assert decompress_file(path.with_name(name + SUFFIX)) == path
    assert sha(path) == before


def test_tensors_are_named_by_their_path_and_given_optimizer_roles(tmp_path: Path) -> None:
    _, opt, _ = trained()
    path = tmp_path / "optimizer.pt"
    torch.save(opt.state_dict(), path)
    by_name = {r.meta.name: r.meta.role for r in load_records(path)}
    assert by_name["state/0/exp_avg"] == "adam_m"
    assert by_name["state/0/exp_avg_sq"] == "adam_v"
    assert by_name["state/0/step"] == "step"


def test_a_pickle_with_a_payload_is_compressed_and_restored_without_running_it(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    path = tmp_path / "evil.pt"
    torch.save({"w": torch.ones(4), "x": Payload(marker)}, path)
    before = sha(path)
    with pytest.warns(RolesUnknownWarning, match=r"posix\.mkdir|nt\.mkdir"):
        compress_file(path)
    with Archive.open(path.with_name(path.name + SUFFIX)) as archive:
        archive.verify()
    decompress_file(path.with_name(path.name + SUFFIX))
    assert sha(path) == before
    assert not marker.exists()


def test_an_archive_that_0_1_0_wrote_from_a_torch_file_still_decompresses(tmp_path: Path) -> None:
    archive = tmp_path / "optimizer.pt.jbr"
    shutil.copyfile(DATA / "optimizer-0.1.0.pt.jbr", archive)
    with Archive.open(archive) as opened:
        assert opened.index.writer == "jabara 0.1.0"
    out = decompress_file(archive)
    steps = torch.arange(8, dtype=torch.float32)
    expected = {
        "state": {0: {"step": torch.tensor(3.0), "exp_avg": steps / 8, "exp_avg_sq": steps / 64}},
        "param_groups": [{"lr": 0.001, "betas": (0.9, 0.999), "params": [0]}],
    }
    assert_same_state(torch.load(out, weights_only=True), expected)


QUANT = RoleAssigner(
    {"adam_m": CodecChoice(codec_id="quant8-linear/1"), "adam_v": CodecChoice(codec_id="quant8-log/1")}
)


def test_lossy_moments_come_back_as_a_zip_that_torch_and_zipfile_accept(tmp_path: Path) -> None:
    _, opt, _ = trained()
    path = tmp_path / "optimizer.pt"
    state = opt.state_dict()
    torch.save(state, path)
    compress_file(path, assign=QUANT, allow_lossy=True)
    with Archive.open(path.with_name(path.name + SUFFIX)) as archive:
        err = {t.meta.name: t.max_abs_err for t in archive.stats() if t.max_abs_err is not None}
    assert set(err) == {f"state/{i}/{k}" for i in state["state"] for k in ("exp_avg", "exp_avg_sq")}
    decompress_file(path.with_name(path.name + SUFFIX))
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
    back = torch.load(path, weights_only=True)
    for i, s in state["state"].items():
        assert torch.equal(back["state"][i]["step"], s["step"])
        for k in ("exp_avg", "exp_avg_sq"):
            assert float((back["state"][i][k] - s[k]).abs().max()) <= err[f"state/{i}/{k}"]
    assert any(not torch.equal(back["state"][i]["exp_avg"], s["exp_avg"]) for i, s in state["state"].items())
    assert back["param_groups"] == state["param_groups"]


def test_role_other_gets_no_lossy_codec_from_a_role_assigner(tmp_path: Path) -> None:
    name, obj, _ = LAYOUTS["deepspeed-optim-states"]
    path = tmp_path / name
    torch.save(obj, path)
    before = sha(path)
    with pytest.warns(RolesUnknownWarning):
        compress_file(path, assign=QUANT, allow_lossy=True)
    with Archive.open(path.with_name(name + SUFFIX)) as archive:
        assert all(t.max_abs_err is None for t in archive.stats())
    decompress_file(path.with_name(name + SUFFIX))
    assert sha(path) == before


def big_endian(path: Path, state: dict[str, object], byteorder: bytes = b"big") -> None:
    """Write `state`, whose tensors are all float32, as torch.save does on a big-endian host."""
    little = path.with_name("little.pt")
    torch.save(state, little)
    with zipfile.ZipFile(little) as src, zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as dst:
        for info in src.infolist():
            data = src.read(info)
            if info.filename.endswith("/byteorder"):
                data = byteorder
            elif "/data/" in info.filename:
                data = np.frombuffer(data, "<f4").astype(">f4").tobytes()
            dst.writestr(info.filename, data)
    little.unlink()


def moments() -> dict[str, object]:
    m = torch.arange(1024, dtype=torch.float32)  # integers: their swapped bytes are finite floats
    return {"state": {0: {"step": torch.tensor(3.0), "exp_avg": m, "exp_avg_sq": m * 2}}, "param_groups": []}


@pytest.mark.parametrize(
    "assign",
    [QUANT, UniformAssigner(CodecChoice(codec_id="quant8-linear/1"))],
    ids=["by-role", "by-dtype"],
)
def test_a_big_endian_torch_file_is_never_read_as_little_endian(tmp_path: Path, assign: Assigner) -> None:
    path = tmp_path / "optimizer.pt"
    state = moments()
    big_endian(path, state)
    assert_same_state(torch.load(path, weights_only=True), state)
    before = sha(path)
    compress_file(path, assign=assign, allow_lossy=True)
    with Archive.open(path.with_name(path.name + SUFFIX)) as archive:
        assert all(t.max_abs_err is None for t in archive.stats())
        assert {archive.meta(n).dtype for n in archive.names()} == {"uint8"}
    decompress_file(path.with_name(path.name + SUFFIX))
    assert sha(path) == before
    assert_same_state(torch.load(path, weights_only=True), state)


@pytest.mark.parametrize("byteorder", [b"middle", b"big" * 100_000], ids=["unknown", "long"])
def test_a_torch_file_of_an_unknown_byte_order_is_refused(tmp_path: Path, byteorder: bytes) -> None:
    path = tmp_path / "optimizer.pt"
    big_endian(path, moments(), byteorder=byteorder)
    before = sha(path)
    with pytest.raises(ArchiveFormatError, match="byte order"):
        compress_file(path)
    assert sha(path) == before


def test_a_zip_with_compressed_members_is_refused(tmp_path: Path) -> None:
    saved = tmp_path / "saved.pt"
    torch.save({"w": torch.ones(64)}, saved)
    path = tmp_path / "optimizer.pt"
    with zipfile.ZipFile(saved) as src, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as dst:
        for info in src.infolist():
            dst.writestr(info.filename, src.read(info))
    before = sha(path)
    with pytest.raises(ArchiveFormatError, match="is compressed in the zip"):
        compress_file(path)
    assert sha(path) == before
    assert [p.name for p in tmp_path.iterdir() if p.suffix == SUFFIX] == []


def test_a_legacy_torch_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "optimizer.pt"
    torch.save({"w": torch.ones(4)}, path, _use_new_zipfile_serialization=False)
    with pytest.raises(ArchiveFormatError, match=r"legacy format .*save it again"):
        compress_file(path)
    assert path.exists()


def legacy_then_zip(path: Path) -> None:
    """At `path`, a legacy torch file followed by a zip of the members of a current one, its offsets counted from the
    start of the file. `zipfile`, and so Jabara, takes it as a torch zip; `torch.load` reads only the legacy file,
    whose path ran code up to torch 2.5.1 even with `weights_only=True` (CVE-2025-32434)."""
    legacy, current = path.with_name("legacy.pt"), path.with_name("current.pt")
    torch.save({"legacy": torch.zeros(2)}, legacy, _use_new_zipfile_serialization=False)
    torch.save({"w": torch.ones(4)}, current)
    path.write_bytes(legacy.read_bytes())
    with zipfile.ZipFile(current) as z, zipfile.ZipFile(path, "a") as out:
        for info in z.infolist():
            out.writestr(info.filename, z.read(info), compress_type=zipfile.ZIP_STORED)


def record_torch_loads(monkeypatch: pytest.MonkeyPatch) -> list[bytes]:
    """The first four bytes of every file `torch.load` is given from now on."""
    given: list[bytes] = []
    load = torch.load

    def recording(f: Path | BinaryIO, *args: object, **kwargs: object) -> object:
        if isinstance(f, Path | str):
            given.append(Path(f).read_bytes()[:4])
        else:
            start = f.tell()
            given.append(f.read(4))
            f.seek(start)
        return load(f, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(torch, "load", recording)
    return given


def test_a_file_that_does_not_start_as_a_zip_is_compressed_without_torch_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "optimizer.pt"
    legacy_then_zip(path)
    before = sha(path)
    given = record_torch_loads(monkeypatch)
    with pytest.warns(RolesUnknownWarning, match="does not start with a zip header"):
        compress_file(path)
    assert given == []
    decompress_file(path.with_name(path.name + SUFFIX))
    assert sha(path) == before


def test_load_state_does_not_hand_torch_load_a_file_that_does_not_start_as_a_zip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "optimizer.pt"
    legacy_then_zip(path)
    with pytest.warns(RolesUnknownWarning):
        compress_file(path)
    given = record_torch_loads(monkeypatch)
    with pytest.raises(ArchiveFormatError, match="does not start with a zip header"):
        load_state(path.with_name(path.name + SUFFIX))
    assert given == []


def test_under_torch_before_2_10_a_torch_file_is_compressed_without_torch_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, opt, _ = trained()
    path = tmp_path / "optimizer.pt"
    torch.save(opt.state_dict(), path)
    before = sha(path)
    given = record_torch_loads(monkeypatch)
    monkeypatch.setattr(torch, "__version__", "2.9.1")
    with pytest.warns(RolesUnknownWarning, match=r"torch 2\.9\.1 is older than 2\.10"):
        compress_file(path)
    assert given == []
    with Archive.open(path.with_name(path.name + SUFFIX)) as archive:
        assert {archive.meta(n).role for n in archive.names()} == {"other"}
    decompress_file(path.with_name(path.name + SUFFIX))
    assert sha(path) == before


def test_under_torch_before_2_10_load_state_refuses_the_archive_of_a_torch_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "optimizer.pt"
    torch.save({"w": torch.ones(4)}, path)
    compress_file(path)
    given = record_torch_loads(monkeypatch)
    monkeypatch.setattr(torch, "__version__", "2.9.1")
    with pytest.raises(ArchiveFormatError, match=r"torch 2\.9\.1 is older than 2\.10"):
        load_state(path.with_name(path.name + SUFFIX))
    assert given == []
    monkeypatch.setattr(torch, "__version__", "2.10.0+cpu")
    assert_same_state(load_state(path.with_name(path.name + SUFFIX)), {"w": torch.ones(4)})


LOAD_RUNS_CODE = "its torch.load(weights_only=True) can run code that a file holds"
BOTH = "CVE-2025-32434, CVE-2026-24747"


@pytest.mark.parametrize(
    ("version", "refused"),
    [
        # before 2.6, CVE-2025-32434 as well
        ("2.4.1", f"torch 2.4.1 is older than 2.10, and {LOAD_RUNS_CODE} ({BOTH})"),
        ("1.13.1+cu117", "torch 1.13.1+cu117 is older than 2.10"),
        # a pre-release sorts before its release, as `torch>=2.10` and torch's own TorchVersion have it
        ("2.6.0rc1", f"torch 2.6.0rc1 is older than 2.10, and {LOAD_RUNS_CODE} ({BOTH})"),
        ("2.6.0", f"torch 2.6.0 is older than 2.10, and {LOAD_RUNS_CODE} (CVE-2026-24747)"),
        ("2.9.1", f"torch 2.9.1 is older than 2.10, and {LOAD_RUNS_CODE} (CVE-2026-24747)"),
        ("2.10.0rc1", "torch 2.10.0rc1 is older than 2.10"),
        ("unknown", "cannot tell whether torch 'unknown' is 2.10 or later (not a version number)"),
        ("2.10.0", None),
        ("2.10.0+cu124", None),
        ("2.11.0", None),
    ],
)
def test_torch_load_is_called_from_torch_2_10_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, refused: str | None
) -> None:
    _, opt, _ = trained()
    path = tmp_path / "optimizer.pt"
    torch.save(opt.state_dict(), path)
    given = record_torch_loads(monkeypatch)
    monkeypatch.setattr(torch, "__version__", version)
    archive = path.with_name(path.name + SUFFIX)
    if refused:
        with pytest.warns(RolesUnknownWarning, match=re.escape(refused)):
            compress_file(path)
        with Archive.open(archive) as a:
            assert {a.meta(n).role for n in a.names()} == {"other"}
        with pytest.raises(ArchiveFormatError, match=re.escape(refused)):
            load_state(archive)
        assert given == []
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RolesUnknownWarning)
            compress_file(path)
        with Archive.open(archive) as a:
            assert {a.meta(n).role for n in a.names()} != {"other"}
        assert_same_state(load_state(archive), opt.state_dict())
        assert len(given) == 2


def test_a_torch_that_cannot_compare_its_version_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """torch 2.1 and older compare versions through `packaging` or `pkg_resources` without depending on either."""
    from torch.torch_version import TorchVersion

    path = tmp_path / "optimizer.pt"
    torch.save({"w": torch.ones(4)}, path)
    given = record_torch_loads(monkeypatch)
    monkeypatch.setattr(torch, "__version__", "2.1.2")

    def missing(self: object, other: object) -> bool:
        raise ModuleNotFoundError("No module named 'pkg_resources'")

    monkeypatch.setattr(TorchVersion, "__ge__", missing)
    reason = re.escape("cannot tell whether torch '2.1.2' is 2.10 or later (No module named 'pkg_resources')")
    with pytest.warns(RolesUnknownWarning, match=reason):
        compress_file(path)
    with pytest.raises(ArchiveFormatError, match=reason):
        load_state(path.with_name(path.name + SUFFIX))
    assert given == []


def test_a_directory_takes_the_framework_files_and_leaves_the_rest(tmp_path: Path) -> None:
    taken = [
        "optimizer.pt",
        "optimizer.bin",
        "pytorch_model.bin",
        "pytorch_model-00001-of-00002.bin",
        "epoch=0-step=3.ckpt",
        "mp_rank_00_model_states.pt",
        "zero_pp_rank_0_mp_rank_00_optim_states.pt",
        "model_optim_rng.pt",
    ]
    left = ["scheduler.pt", "rng_state.pth", "training_args.bin", "scheduler.bin", "random_states_0.pkl"]
    for name in taken + left:
        torch.save({"w": torch.ones(4)}, tmp_path / name)
    kept = {name: sha(tmp_path / name) for name in left}
    infos = compress_dir(tmp_path)
    assert sorted(Path(i.path).name for i in infos) == sorted(n + SUFFIX for n in taken)
    assert {name: sha(tmp_path / name) for name in left} == kept
    assert not any((tmp_path / name).exists() for name in taken)


def test_a_file_name_no_format_takes_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"weights\.pdparams: not a checkpoint file Jabara recognizes \(.+\)") as e:
        format_of_file(tmp_path / "weights.pdparams")
    assert all(p in str(e.value) for p in ("*.safetensors", "*.pt", "*.npz", "*.gguf", "*.keras", "*.onnx"))
    assert str(e.value).count("*.ckpt") == 1  # two formats take it


def test_a_kind_is_registered_once() -> None:
    with pytest.raises(ValueError, match="already registered"):

        @register_format
        class Again(CheckpointFormat):
            kind = "torch-zip"
            names = ("*.again",)
            in_directory = ()
            frameworks = ()

            def split(self, path: Path) -> Split:
                raise NotImplementedError

            def join(self, *args: object, **kwargs: object) -> None:
                raise NotImplementedError


def test_a_name_pattern_is_shared_only_with_a_format_that_tells_its_files_apart() -> None:
    # MindSpore tells its .ckpt files apart by their first bytes, and torch-zip does not; neither does this one.
    with pytest.raises(ValueError, match=r"\*\.ckpt already belongs to 'torch-zip'"):

        @register_format
        class Plain(CheckpointFormat):
            kind = "plain"
            names = ("*.ckpt",)
            in_directory = ()
            frameworks = ()

            def split(self, path: Path) -> Split:
                raise NotImplementedError

            def join(self, *args: object, **kwargs: object) -> None:
                raise NotImplementedError


def test_a_ckpt_that_already_is_an_archive_is_left_alone(tmp_path: Path) -> None:
    save_state({"w": torch.ones(4)}, tmp_path / "last.ckpt")  # what the Lightning plugin writes
    torch.save({"w": torch.ones(4)}, tmp_path / "optimizer.pt")
    before = sha(tmp_path / "last.ckpt")
    assert [Path(i.path).name for i in compress_dir(tmp_path)] == ["optimizer.pt.jbr"]
    assert sha(tmp_path / "last.ckpt") == before
    with pytest.raises(ArchiveFormatError, match="already a Jabara archive"):
        compress_file(tmp_path / "last.ckpt")


def test_without_torch_a_torch_file_is_still_compressed_and_restored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, opt, _ = trained()
    path = tmp_path / "optimizer.pt"
    torch.save(opt.state_dict(), path)
    before = sha(path)
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.warns(RolesUnknownWarning, match="torch is not installed"):
        compress_file(path)
    decompress_file(path.with_name(path.name + SUFFIX))
    assert sha(path) == before


def test_load_state_reads_the_archive_of_a_torch_file(tmp_path: Path) -> None:
    _, opt, _ = trained()
    path = tmp_path / "optimizer.pt"
    torch.save(opt.state_dict(), path)
    compress_file(path)
    assert_same_state(load_state(path.with_name(path.name + SUFFIX)), opt.state_dict())
    name, obj, _ = LAYOUTS["megatron"]
    torch.save(obj, tmp_path / name)
    with pytest.warns(RolesUnknownWarning):
        compress_file(tmp_path / name)
    with pytest.raises(ArchiveFormatError, match="does not load with weights_only=True"):
        load_state(tmp_path / (name + SUFFIX))


def test_load_records_leaves_out_a_ckpt_that_already_is_an_archive(tmp_path: Path) -> None:
    save_state({"w": torch.ones(4)}, tmp_path / "epoch=1.ckpt")
    torch.save({"w": torch.ones(4)}, tmp_path / "optimizer.pt")
    assert [r.meta.name for r in load_records(tmp_path)] == ["optimizer.pt/w"]


def test_a_zip_whose_members_overlap_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    path = tmp_path / "optimizer.pt"
    torch.save({"a": torch.ones(16), "b": torch.zeros(16)}, path)
    raw = bytearray(path.read_bytes())
    with zipfile.ZipFile(path) as z:
        offsets = {i.filename.rsplit("/", 1)[1]: i.header_offset for i in z.infolist()}
    # Point the central directory entry of storage 1 at the local header of storage 0.
    end = raw.rfind(b"PK\x05\x06")
    at = int.from_bytes(raw[end + 16 : end + 20], "little")
    while raw[at : at + 4] == b"PK\x01\x02":
        n, e, c = (int.from_bytes(raw[at + k : at + k + 2], "little") for k in (28, 30, 32))
        if raw[at + 46 : at + 46 + n].endswith(b"/data/1"):
            raw[at + 42 : at + 46] = offsets["0"].to_bytes(4, "little")
        at += 46 + n + e + c
    path.write_bytes(bytes(raw))
    with pytest.raises(ArchiveFormatError):
        compress_file(path)
    assert path.read_bytes() == bytes(raw)
    assert not path.with_name(path.name + SUFFIX).exists()
