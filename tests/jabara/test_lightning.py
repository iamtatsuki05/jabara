from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import lightning as L
import numpy as np
import pytest
import torch
from lightning.pytorch.callbacks import ModelCheckpoint, StochasticWeightAveraging, WeightAveraging
from lightning.pytorch.plugins.io import TorchCheckpointIO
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

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        x, y = batch
        loss = torch.nn.functional.mse_loss(self.net(x), y)
        self.losses.append(loss.item())
        return loss

    def configure_optimizers(self) -> Any:
        optimizer = torch.optim.AdamW(self.parameters(), lr=1e-2)
        return [optimizer], [torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)]


def loader() -> DataLoader:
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
    want = torch.load(Path(expected_trainer.checkpoint_callback.dirpath) / name, weights_only=True)
    assert list(got) == list(want)
    for key in ("state_dict", "optimizer_states", "lr_schedulers", "loops", "epoch", "global_step"):
        assert_same_state(got[key], want[key])
    assert got["state_dict"]._metadata == want["state_dict"]._metadata


def assert_same_metadata(a: Any, b: Any, path: str = "") -> None:
    """`assert_same_state` ignores `_metadata`, so compare it on every dict that carries it."""
    if isinstance(a, dict):
        assert getattr(a, "_metadata", None) == getattr(b, "_metadata", None), f"{path}: _metadata differs"
        for k in a:
            assert_same_metadata(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (list, tuple)):
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same_metadata(x, y, f"{path}/{i}")


class TeeCheckpointIO(JabaraCheckpointIO):
    """Writes each checkpoint twice, as a Jabara archive and, beside it, as `TorchCheckpointIO` would."""

    def save_checkpoint(self, checkpoint: dict[str, Any], path: Any, storage_options: Any | None = None) -> None:
        super().save_checkpoint(checkpoint, path, storage_options)
        TorchCheckpointIO().save_checkpoint(checkpoint, Path(f"{path}.torch"))


class Logged(Regressor):
    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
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
    tmp_path: Path, top_k: int | None, hparams: bool, precision: str, swa: bool | str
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
        assert_same_state(got, want)
        assert_same_metadata(got, want)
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
    assert top_k_state(resumed.checkpoint_callback) == top_k_state(full.checkpoint_callback)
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


def checkpoint_with(**extra: Any) -> dict[str, Any]:
    return {"epoch": 0, "state_dict": {"w": torch.zeros(2)}, **extra}


@pytest.mark.parametrize(
    ("extra", "needle"),
    [
        pytest.param({"hyper_parameters": {"root": Path("/tmp")}}, "pathlib", id="path"),
        pytest.param(
            {"callbacks": {"x": {"best": np.float32(0.5)}}},
            "numpy.float32 at 'checkpoint/callbacks/x/best'",
            id="numpy",
        ),
        pytest.param({"loops": {"n": np.int64(3)}}, "numpy.int64 at 'checkpoint/loops/n'", id="numpy-int"),
    ],
)
def test_unstorable_value_names_its_path(tmp_path: Path, extra: dict[str, Any], needle: str) -> None:
    with pytest.raises(UnsupportedStateError, match=needle):
        JabaraCheckpointIO().save_checkpoint(checkpoint_with(**extra), tmp_path / "x.ckpt")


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
    calls = {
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


@pytest.mark.parametrize("map_location", [{"cpu": "cpu"}, lambda storage, loc: storage], ids=["dict", "callable"])
def test_unsupported_map_location_is_refused_by_name(tmp_path: Path, map_location: Any) -> None:
    io = JabaraCheckpointIO()
    io.save_checkpoint(checkpoint_with(), tmp_path / "x.ckpt")
    with pytest.raises(ValueError, match="map_location"):
        io.load_checkpoint(tmp_path / "x.ckpt", map_location=map_location)


@pytest.mark.parametrize("map_location", [None, "cpu", torch.device("cpu")])
def test_str_and_device_map_location_load(tmp_path: Path, map_location: Any) -> None:
    io = JabaraCheckpointIO()
    io.save_checkpoint(checkpoint_with(), tmp_path / "x.ckpt")
    assert io.load_checkpoint(tmp_path / "x.ckpt", map_location=map_location)["state_dict"]["w"].device.type == "cpu"
