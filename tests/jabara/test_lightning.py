from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal

import lightning as L
import numpy as np
import pytest
import torch
from lightning.pytorch.callbacks import ModelCheckpoint, StochasticWeightAveraging, WeightAveraging
from lightning.pytorch.plugins.io import TorchCheckpointIO
from lightning.pytorch.strategies import ModelParallelStrategy
from torch.utils.data import DataLoader, TensorDataset

from jabara.container import Archive
from jabara.errors import UnsupportedStateError
from jabara.lightning import JabaraCheckpointIO
from tests.jabara.statecmp import assert_same_state

EPOCHS = 4


class Regressor(L.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
        self.losses: list[float] = []

    def training_step(self, batch: list[torch.Tensor], batch_idx: int) -> torch.Tensor:
        x, y = batch
        loss = torch.nn.functional.mse_loss(self.net(x), y)
        self.losses.append(loss.item())
        return loss

    def configure_optimizers(self) -> tuple[list[torch.optim.Optimizer], list[torch.optim.lr_scheduler.LRScheduler]]:
        optimizer = torch.optim.AdamW(self.parameters(), lr=1e-2)
        return [optimizer], [torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)]


def loader() -> DataLoader[tuple[torch.Tensor, ...]]:
    g = torch.Generator().manual_seed(1)
    x = torch.randn(32, 8, generator=g)
    return DataLoader(TensorDataset(x, x.sum(dim=1, keepdim=True).sin()), batch_size=8)


def fit(out: Path, *, jabara: bool, ckpt_path: Path | None = None) -> tuple[L.Trainer, Regressor]:
    L.seed_everything(0)
    model = Regressor()
    trainer = L.Trainer(
        max_epochs=EPOCHS,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[ModelCheckpoint(dirpath=out, every_n_epochs=1, save_top_k=-1)],
        plugins=[JabaraCheckpointIO()] if jabara else [],
    )
    trainer.fit(model, loader(), ckpt_path=None if ckpt_path is None else str(ckpt_path))
    return trainer, model


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> tuple[L.Trainer, Regressor]:
    return fit(tmp_path_factory.mktemp("plain"), jabara=False)


@pytest.fixture(scope="module")
def compressed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("jabara")
    fit(out, jabara=True)
    return out


def test_checkpoints_are_archives(compressed: Path) -> None:
    checkpoints = sorted(compressed.glob("*.ckpt"))
    assert [p.name for p in checkpoints] == [f"epoch={e}-step={4 * (e + 1)}.ckpt" for e in range(EPOCHS)]
    for path in checkpoints:
        with Archive.open(path) as archive:
            archive.verify()


def test_resume_matches_uninterrupted_run(
    plain: tuple[L.Trainer, Regressor], compressed: Path, tmp_path: Path
) -> None:
    expected_trainer, expected = plain
    trainer, resumed = fit(tmp_path, jabara=True, ckpt_path=compressed / "epoch=1-step=8.ckpt")
    assert_same_state(resumed.state_dict(), expected.state_dict())
    assert_same_state(trainer.optimizers[0].state_dict(), expected_trainer.optimizers[0].state_dict())
    assert resumed.losses == expected.losses[8:]


def test_load_returns_what_torch_checkpoint_io_stores(plain: tuple[L.Trainer, Regressor], compressed: Path) -> None:
    expected_trainer, _ = plain
    name = "epoch=1-step=8.ckpt"
    got = JabaraCheckpointIO().load_checkpoint(compressed / name)
    callback = expected_trainer.checkpoint_callback
    assert isinstance(callback, ModelCheckpoint)
    assert callback.dirpath is not None
    want = torch.load(Path(callback.dirpath) / name, weights_only=True)
    assert list(got) == list(want)
    for key in ("state_dict", "optimizer_states", "lr_schedulers", "loops", "epoch", "global_step"):
        assert_same_state(got[key], want[key])
    assert got["state_dict"]._metadata == want["state_dict"]._metadata


class TeeCheckpointIO(JabaraCheckpointIO):
    """Writes each checkpoint twice, as a Jabara archive and, beside it, as `TorchCheckpointIO` would."""

    def save_checkpoint(
        self, checkpoint: dict[str, Any], path: str | os.PathLike[str], storage_options: object = None
    ) -> None:
        super().save_checkpoint(checkpoint, path, storage_options)
        TorchCheckpointIO().save_checkpoint(checkpoint, Path(f"{path}.torch"))


class Logged(Regressor):
    def training_step(self, batch: list[torch.Tensor], batch_idx: int) -> torch.Tensor:
        loss = super().training_step(batch, batch_idx)
        self.log("loss", loss)
        return loss


@pytest.mark.parametrize(
    ("top_k", "hparams", "precision", "swa"),
    [
        pytest.param(None, False, "32-true", False, id="plain"),
        pytest.param(2, False, "32-true", False, id="save_top_k"),
        pytest.param(None, True, "32-true", False, id="hyper_parameters"),
        pytest.param(None, False, "bf16-mixed", False, id="bf16-mixed"),
        pytest.param(None, False, "32-true", True, id="swa"),
        pytest.param(None, False, "32-true", "wa", id="weight_averaging"),
    ],
)
def test_real_checkpoint_dict_round_trips(
    tmp_path: Path, top_k: int | None, hparams: bool, precision: Literal["32-true", "bf16-mixed"], swa: bool | str
) -> None:
    model = Logged()
    if hparams:
        model.save_hyperparameters({"lr": 1e-2, "sizes": (8, 16), "name": "run"})
    callbacks: list[Any] = [ModelCheckpoint(dirpath=tmp_path, save_top_k=top_k, monitor="loss")] if top_k else []
    if swa == "wa":
        callbacks.append(WeightAveraging())
    elif swa:
        callbacks.append(StochasticWeightAveraging(swa_lrs=1e-2, swa_epoch_start=1))
    trainer = L.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        precision=precision,
        callbacks=callbacks,
        default_root_dir=tmp_path,
        plugins=[TeeCheckpointIO()],
    )
    trainer.fit(model, loader())
    paths = sorted(tmp_path.rglob("*.ckpt"))
    assert paths
    for path in paths:
        want = TorchCheckpointIO().load_checkpoint(f"{path}.torch", weights_only=False)
        got = JabaraCheckpointIO().load_checkpoint(path)
        assert_same_state(got, want)  # `_metadata` of every OrderedDict included
    assert ("hyper_parameters" in got) is hparams
    assert len(got["callbacks"]) == (2 if swa else 1)
    if swa == "wa":
        assert got["current_model_state"]._metadata
    elif swa:
        assert got["callbacks"]["StochasticWeightAveraging"]["average_model_state"]._metadata
    assert got["lr_schedulers"]


def top_k_state(callback: ModelCheckpoint) -> dict[str, Any]:
    """The callback's top-k bookkeeping, with checkpoint paths reduced to file names (the runs use other folders)."""
    return {
        "best_model_path": Path(callback.best_model_path).name,
        "best_model_score": callback.best_model_score,
        "kth_best_model_path": Path(callback.kth_best_model_path).name,
        "kth_value": callback.kth_value,
        "best_k_models": {Path(k).name: v for k, v in callback.best_k_models.items()},
    }


def test_resume_restores_scheduler_and_top_k_state(tmp_path: Path) -> None:
    def run(max_epochs: int, out: Path, ckpt_path: Path | None = None) -> L.Trainer:
        L.seed_everything(0)
        trainer = L.Trainer(
            max_epochs=max_epochs,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            callbacks=[ModelCheckpoint(dirpath=out, save_top_k=2, monitor="loss", mode="max")],
            plugins=[JabaraCheckpointIO()],
        )
        trainer.fit(Logged(), loader(), ckpt_path=None if ckpt_path is None else str(ckpt_path))
        return trainer

    full = run(4, tmp_path / "full")
    run(2, tmp_path / "first")
    resumed = run(4, tmp_path / "first", tmp_path / "first" / "epoch=1-step=8.ckpt")
    assert (
        resumed.lr_scheduler_configs[0].scheduler.state_dict() == full.lr_scheduler_configs[0].scheduler.state_dict()
    )
    assert resumed.global_step == full.global_step
    assert isinstance(resumed.checkpoint_callback, ModelCheckpoint)
    assert isinstance(full.checkpoint_callback, ModelCheckpoint)
    assert top_k_state(resumed.checkpoint_callback) == top_k_state(full.checkpoint_callback)
    assert resumed.model is not None
    assert full.model is not None
    assert_same_state(resumed.model.state_dict(), full.model.state_dict())


@pytest.mark.parametrize("jabara", [False, True])
def test_remove_checkpoint_deletes_the_files_lightning_rotates_out(tmp_path: Path, jabara: bool) -> None:
    """With `save_top_k=1`, Lightning calls `remove_checkpoint` on every checkpoint that falls out of the top 1."""
    callback = ModelCheckpoint(dirpath=tmp_path, save_top_k=1, monitor="loss")
    trainer = L.Trainer(
        max_epochs=EPOCHS,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[callback],
        plugins=[JabaraCheckpointIO()] if jabara else [],
    )
    L.seed_everything(0)
    trainer.fit(Logged(), loader())
    assert sorted(p.name for p in tmp_path.glob("*.ckpt")) == [Path(callback.best_model_path).name]
    assert len(callback.best_k_models) == 1


DIRECTORY_WARNING = (
    "JabaraCheckpointIO removed a checkpoint directory, as Lightning's TorchCheckpointIO does. The training strategy "
    "saved it with its own code, not through the plugin, so its checkpoints are not compressed. See 'Strategies' in "
    "Jabara's PyTorch Lightning guide"
)


def make_checkpoint_path(root: Path, kind: str) -> str | Path:
    """`root/x.ckpt` as `kind`, beside a file `t` and a directory `d` that links may point to. A `cwd-*` kind keeps
    `x.ckpt` a file and names `root` itself, which is then the current directory.
    """
    root.mkdir()
    (root / "t").write_bytes(b"t")
    (root / "d").mkdir()
    (root / "d" / "meta.pt").write_bytes(b"m")
    path = root / "x.ckpt"
    if kind == "file" or kind.startswith("cwd-"):
        path.write_bytes(b"x")
    elif kind == "directory":
        path.mkdir()
        (path / "meta.pt").write_bytes(b"m")
    elif kind.startswith("link-to-"):
        path.symlink_to({"link-to-file": "t", "link-to-directory": "d", "link-to-nothing": "gone"}[kind])
    return {"cwd-empty": "", "cwd-dot": ".", "cwd-absolute": str(root.resolve())}.get(kind, path)


def tree(root: Path) -> list[tuple[str, str]]:
    entries = []
    for parent, dirs, files in os.walk(root):
        for name in dirs + files:
            path = Path(parent, name)
            kind = "link" if path.is_symlink() else "dir" if path.is_dir() else "file"
            entries.append((str(path.relative_to(root)), kind))
    return sorted(entries)


@pytest.mark.parametrize(
    "kind",
    [
        "file",
        "directory",
        "link-to-file",
        "link-to-directory",
        "link-to-nothing",
        "missing",
        "cwd-empty",
        "cwd-dot",
        "cwd-absolute",
    ],
)
def test_remove_checkpoint_leaves_what_torch_checkpoint_io_leaves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Strategies that save a checkpoint as a directory with their own code (DeepSpeed, sharded FSDP,
    `ModelParallelStrategy`) still hand it to the plugin's `remove_checkpoint` when `ModelCheckpoint` rotates it out.
    Only a real directory, which the plugin cannot have written, is reported. The current directory is refused with
    `ValueError` and left whole, as `TorchCheckpointIO` leaves it.
    """
    left = {}
    for name, io in (("torch", TorchCheckpointIO()), ("jabara", JabaraCheckpointIO())):
        path = make_checkpoint_path(tmp_path / name, kind)
        # A cwd-* case deletes the current directory unless it is refused, so make it one this test owns.
        monkeypatch.chdir(tmp_path / name)
        refused = (
            pytest.raises(ValueError, match="current working directory")
            if kind.startswith("cwd-")
            else contextlib.nullcontext()
        )
        with warnings.catch_warnings(record=True) as caught, refused:
            warnings.simplefilter("always")
            io.remove_checkpoint(path)
        left[name] = tree(tmp_path / name)
        if name == "jabara":
            assert [str(w.message) for w in caught if "not compressed" in str(w.message)] == (
                [DIRECTORY_WARNING] if kind == "directory" else []
            )
    assert left["jabara"] == left["torch"]
    expected = {"link-to-nothing": "link", "cwd-empty": "file", "cwd-dot": "file", "cwd-absolute": "file"}.get(kind)
    assert dict(left["jabara"]).get("x.ckpt") == expected


@pytest.mark.parametrize(
    "name",
    [
        "~/x.ckpt",
        pytest.param(
            "file:x.ckpt",
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="on Windows the colon names a data stream of a file"
            ),
        ),
    ],
)
def test_remove_checkpoint_removes_the_archive_that_save_wrote_and_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """`save_checkpoint` reads `~` and `file:` as plain characters of a path under the current directory, as a logger's
    unexpanded `save_dir="~/logs"` reaches it. `TorchCheckpointIO` would delete `$HOME/x.ckpt` or `./x.ckpt` instead.
    """
    (tmp_path / "home").mkdir()
    (tmp_path / "work").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))  # what expanduser reads on Windows
    monkeypatch.chdir(tmp_path / "work")
    for unrelated in (tmp_path / "home" / "x.ckpt", tmp_path / "work" / "x.ckpt"):
        unrelated.write_bytes(b"not an archive")
    io = JabaraCheckpointIO()
    io.save_checkpoint(checkpoint_with(), name)
    assert (tmp_path / "work" / name).is_file()
    io.remove_checkpoint(name)
    assert not (tmp_path / "work" / name).exists()
    assert (
        (tmp_path / "home" / "x.ckpt").read_bytes() == (tmp_path / "work" / "x.ckpt").read_bytes() == b"not an archive"
    )


class Unsharded(Regressor):
    def configure_model(self) -> None:
        """`ModelParallelStrategy` requires this hook. A model left whole still gets a sharded checkpoint directory."""


@pytest.fixture
def process_group() -> Iterator[None]:
    """`ModelParallelStrategy` starts a one-process gloo group and sets `MASTER_PORT`; undo both."""
    environ = dict(os.environ)
    yield
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    os.environ.clear()
    os.environ.update(environ)


@pytest.mark.usefixtures("process_group")
def test_directory_checkpoints_of_a_strategy_rotate_out_with_a_warning(tmp_path: Path) -> None:
    trainer = L.Trainer(
        max_epochs=3,
        accelerator="cpu",
        devices=1,
        strategy=ModelParallelStrategy(),
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[ModelCheckpoint(dirpath=tmp_path, save_top_k=1, monitor="step", mode="max")],
        plugins=[JabaraCheckpointIO()],
    )
    with pytest.warns(UserWarning, match=re.escape(DIRECTORY_WARNING)):
        trainer.fit(Unsharded(), loader())
    assert [p.name for p in tmp_path.iterdir()] == ["epoch=2-step=12.ckpt"]
    # The strategy's own torch.save, not an archive: the plugin never saw this checkpoint.
    assert torch.load(tmp_path / "epoch=2-step=12.ckpt" / "meta.pt", weights_only=True)["global_step"] == 12


@pytest.mark.usefixtures("process_group")
def test_full_checkpoint_of_model_parallel_is_an_archive_that_resume_cannot_read(tmp_path: Path) -> None:
    """With `save_distributed_checkpoint=False` the save goes through the plugin, but the strategy loads the file
    with `torch.load` itself.
    """

    class Sharded(Regressor):
        def configure_model(self) -> None:
            from torch.distributed.fsdp import fully_shard

            assert self.device_mesh is not None
            fully_shard(self.net, mesh=self.device_mesh["data_parallel"])

    def trainer(epochs: int) -> L.Trainer:
        return L.Trainer(
            max_epochs=epochs,
            accelerator="cpu",
            devices=1,
            strategy=ModelParallelStrategy(save_distributed_checkpoint=False),
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            default_root_dir=tmp_path,
            plugins=[JabaraCheckpointIO()],
        )

    trainer(1).fit(Sharded(), loader())
    (path,) = tmp_path.rglob("*.ckpt")
    with Archive.open(path) as archive:
        archive.verify()
    # torch.load(path, mmap=True), which the strategy calls, refuses a file that is not a torch zip.
    with pytest.raises(RuntimeError, match="mmap can only be used with files saved with"):
        trainer(2).fit(Sharded(), loader(), ckpt_path=str(path))


def run_ddp(out: Path, epochs: int, ckpt_path: Path | None = None) -> list[dict[str, Any]]:
    """Run `lightning_ddp.py` on two CPU processes and return the events it prints."""
    env = {**os.environ, "MASTER_ADDR": "127.0.0.1", "OMP_NUM_THREADS": "1"}
    # gloo's default interface fails to accept connections on macOS. Windows has no interface named lo.
    if sys.platform != "win32":
        env["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    command = [sys.executable, str(Path(__file__).with_name("lightning_ddp.py")), str(out), str(epochs)]
    done = subprocess.run(
        [*command, *([] if ckpt_path is None else [str(ckpt_path)])],
        cwd=out.parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    return [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]


def test_ddp_saves_and_removes_on_rank_zero_and_resumes_on_every_rank(tmp_path: Path) -> None:
    full = run_ddp(tmp_path / "full", 4)
    calls = [e for e in full if "call" in e]
    assert {(e["call"], e["rank"]) for e in calls} == {("save", 0), ("remove", 0)}
    assert sorted(p.name for p in (tmp_path / "full" / "top").iterdir()) == ["epoch=3-step=8.ckpt"]

    resumed = run_ddp(tmp_path / "resumed", 4, tmp_path / "full" / "all" / "epoch=1-step=4.ckpt")
    assert sorted((e["call"], e["rank"]) for e in resumed if e.get("call") == "load") == [("load", 0), ("load", 1)]
    ends = [(e["global_step"], e["params"]) for e in [*full, *resumed] if "params" in e]
    assert len(ends) == 4
    assert len(set(ends)) == 1  # both ranks of both runs end at the same step with the same parameter bytes


def checkpoint_with(**extra: object) -> dict[str, Any]:
    return {"epoch": 0, "state_dict": {"w": torch.zeros(2)}, **extra}


@pytest.mark.parametrize(
    ("extra", "needle"),
    [
        pytest.param({"hyper_parameters": {"root": Path("/tmp")}}, "pathlib", id="path"),
        pytest.param(
            {"callbacks": {"x": {"best": np.float32(0.5)}}},
            "numpy.float32 at 'callbacks/x/best'",
            id="numpy",
        ),
        pytest.param({"loops": {"n": np.int64(3)}}, "numpy.int64 at 'loops/n'", id="numpy-int"),
    ],
)
def test_unstorable_value_names_its_path(tmp_path: Path, extra: dict[str, Any], needle: str) -> None:
    with pytest.raises(UnsupportedStateError, match=needle):
        JabaraCheckpointIO().save_checkpoint(checkpoint_with(**extra), tmp_path / "x.ckpt")


def test_state_dict_tensors_get_the_weight_role(tmp_path: Path) -> None:
    JabaraCheckpointIO().save_checkpoint(
        checkpoint_with(optimizer_states=[{"exp_avg": torch.ones(2)}]), tmp_path / "x"
    )
    with Archive.open(tmp_path / "x") as archive:
        assert {n: archive.meta(n).role for n in archive.names()} == {
            "state_dict/w": "weight",
            "optimizer_states/0/exp_avg": "adam_m",
        }


@pytest.mark.parametrize("threads", [0, -1])
def test_threads_below_one_are_refused_at_construction(threads: int) -> None:
    with pytest.raises(ValueError, match="threads"):
        JabaraCheckpointIO(threads=threads)


@pytest.mark.parametrize("url", ["s3://bucket/x.ckpt", "memory://x.ckpt", "file:///tmp/x.ckpt"])
@pytest.mark.parametrize("method", ["save", "load", "remove"])
def test_url_path_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str, method: str
) -> None:
    monkeypatch.chdir(tmp_path)
    io = JabaraCheckpointIO()
    calls: dict[str, Callable[[], object]] = {
        "save": lambda: io.save_checkpoint(checkpoint_with(), url),
        "load": lambda: io.load_checkpoint(url),
        "remove": lambda: io.remove_checkpoint(url),
    }
    with pytest.raises(ValueError, match=re.escape(url)):
        calls[method]()
    assert list(tmp_path.iterdir()) == []


def test_trainer_with_remote_default_root_dir_fails_at_first_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    trainer = L.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir="memory://plrun",
        plugins=[JabaraCheckpointIO()],
    )
    with pytest.raises(ValueError, match="memory://plrun"):
        trainer.fit(Regressor(), loader())
    assert list(tmp_path.iterdir()) == []


def test_windows_drive_and_relative_paths_are_local(tmp_path: Path) -> None:
    io = JabaraCheckpointIO()
    io.save_checkpoint(checkpoint_with(), tmp_path / "x.ckpt")
    io.save_checkpoint(checkpoint_with(), str(tmp_path / "y.ckpt"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.ckpt", "y.ckpt"]


@pytest.mark.parametrize(
    "map_location", [{"cpu": "cpu"}, lambda storage, loc: storage, torch.float16], ids=["dict", "callable", "dtype"]
)
def test_unsupported_map_location_is_refused_by_name(tmp_path: Path, map_location: object) -> None:
    io = JabaraCheckpointIO()
    io.save_checkpoint(checkpoint_with(), tmp_path / "x.ckpt")
    with pytest.raises(ValueError, match="map_location"):
        io.load_checkpoint(tmp_path / "x.ckpt", map_location=map_location)


@pytest.mark.parametrize("map_location", [None, "cpu", torch.device("cpu")])
def test_str_and_device_map_location_load(tmp_path: Path, map_location: str | torch.device | None) -> None:
    io = JabaraCheckpointIO()
    io.save_checkpoint(checkpoint_with(), tmp_path / "x.ckpt")
    assert io.load_checkpoint(tmp_path / "x.ckpt", map_location=map_location)["state_dict"]["w"].device.type == "cpu"


def test_delta_is_refused_with_the_reason() -> None:
    with pytest.raises(ValueError, match="full archives only"):
        JabaraCheckpointIO(delta="first")


def save_over_a_link(io: JabaraCheckpointIO, folder: Path, kind: str) -> tuple[bool, int, bool, int, bool]:
    """Save a checkpoint, link `last.ckpt` to it (`kind`), save another through `last.ckpt`, and return whether
    `last.ckpt` is then a symbolic link and its link count, whether the first file is the same file with the same link
    count and data as before."""
    folder.mkdir()
    other = folder / "other.ckpt"
    io.save_checkpoint({"w": torch.zeros(3)}, other)
    data, inode = other.read_bytes(), other.stat().st_ino
    name = folder / "last.ckpt"
    if kind == "symbolic":
        name.symlink_to(other)
    else:
        os.link(other, name)
    assert_same_state(io.load_checkpoint(name), {"w": torch.zeros(3)})
    io.save_checkpoint({"w": torch.ones(3)}, name)
    assert_same_state(io.load_checkpoint(name), {"w": torch.ones(3)})
    return (
        name.is_symlink(),
        name.stat().st_nlink,
        other.stat().st_ino == inode,
        other.stat().st_nlink,
        (other.read_bytes() == data),
    )


@pytest.mark.parametrize("kind", ["symbolic", "hard"])
def test_a_checkpoint_path_that_is_a_link_is_replaced_and_the_linked_file_keeps_its_data(
    tmp_path: Path, kind: str
) -> None:
    """The plugin writes a new file and renames it over the path: the name becomes a regular file, and the file that
    the link reached keeps its data under its other name. Loading reads through the link."""
    assert save_over_a_link(JabaraCheckpointIO(), tmp_path / "jabara", kind) == (False, 1, True, 1, True)
