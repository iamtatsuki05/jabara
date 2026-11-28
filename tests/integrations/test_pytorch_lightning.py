"""Run scripts/integrations/pytorch_lightning/imagenet.py on CPU with and without --jabara, and resume from both."""

from __future__ import annotations

import importlib.util
import os
import pickle
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

from jabara.container import Archive
from jabara.torch import load_state

pytest.importorskip("jsonargparse", reason="LightningCLI needs the integrations group: uv sync --group integrations")
pytest.importorskip("torchvision", reason="imagenet.py needs the integrations group: uv sync --group integrations")

HERE = Path(__file__).parent
INTEGRATIONS = HERE.parents[1] / "scripts" / "integrations"
SCRIPT = INTEGRATIONS / "pytorch_lightning" / "imagenet.py"
# imagenet.py reads ImageNet folders; this runs it unchanged on a tiny in-memory dataset.
RUNNER = HERE / "run_lightning_small.py"
# The script's JabaraCLI on a tiny module that calls save_hyperparameters, which the ImageNet model does not.
HPARAMS_RUNNER = HERE / "run_lightning_hparams.py"
CHECKPOINT = "epoch=1-step=4.ckpt"
RESUMED = "epoch=2-step=6.ckpt"
ARGS = (
    "--model.data_path",
    "unused",
    "--model.batch_size",
    "8",
    "--model.workers",
    "0",
    "--trainer.accelerator",
    "cpu",
)


def upstream_text() -> str:
    """The script with every Jabara block removed: upstream's file, as check_upstream.py restores it."""
    spec = importlib.util.spec_from_file_location("check_upstream", INTEGRATIONS / "check_upstream.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses looks the module up by name
    spec.loader.exec_module(module)
    return str(module.restore(SCRIPT.read_text(encoding="utf-8"))[0])


def run(out: Path, *extra: str, script: Path = SCRIPT) -> subprocess.Popen[bytes]:
    """Start `fit` in its own directory `out`, where Lightning writes config.yaml and checkpoints/."""
    out.mkdir(parents=True)
    args = [sys.executable, str(RUNNER), str(script), "fit", *ARGS, *extra]
    with (out.parent / f"{out.name}.log").open("wb") as log:
        return subprocess.Popen(
            args, cwd=out, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "TERM": "dumb"}
        )


def wait(process: subprocess.Popen[bytes], out: Path, expected: int = 0) -> str:
    code = process.wait(timeout=600)
    log = (out.parent / f"{out.name}.log").read_text(errors="replace")
    assert code == expected, f"imagenet.py exited with {code}:\n{log[-4000:]}"
    return log


def run_all(*runs: tuple[Path, tuple[str, ...]]) -> list[str]:
    """Run `fit` in each directory at once; return the logs."""
    processes = [run(out, *extra) for out, extra in runs]
    return [wait(process, out) for process, (out, _) in zip(processes, runs)]


def read(path: Path, *, archive: bool) -> dict[str, object]:
    # The plain file pickles Lightning's own state too (the callbacks, for one), so it needs weights_only=False.
    checkpoint = load_state(path) if archive else torch.load(path, weights_only=False)
    assert isinstance(checkpoint, dict)
    return checkpoint


def same(a: object, b: object) -> bool:
    """Equal in type, key order, and value; tensors in dtype, shape, and every bit."""
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return (
            type(a) is type(b)
            and getattr(a, "_metadata", None) == getattr(b, "_metadata", None)
            and list(a) == list(b)
            and all(same(a[k], b[k]) for k in a)
        )
    if isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple))
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def same_checkpoint(a: dict[str, object], dir_a: Path, b: dict[str, object], dir_b: Path) -> bool:
    """`same`, except that ModelCheckpoint's state holds the absolute path of the run's directory."""

    def local(checkpoint: dict[str, object], directory: Path) -> dict[str, object]:
        return {
            key: (repr(value).replace(str(directory), "<run>") if key == "callbacks" else value)
            for key, value in checkpoint.items()
        }

    return same(local(a, dir_a), local(b, dir_b))


def roles(path: Path) -> Counter[str]:
    with Archive.open(path) as archive:
        return Counter(archive.meta(name).role for name in archive.names())


@pytest.fixture(scope="module")
def two_epochs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The same 2-epoch run three times: upstream's file, this file without the option, and this file with it."""
    root = tmp_path_factory.mktemp("two-epochs")
    upstream = root / "upstream.py"
    upstream.write_text(upstream_text(), encoding="utf-8")
    dirs = {"upstream": root / "upstream", "plain": root / "plain", "jabara": root / "jabara"}
    processes = [
        run(dirs["upstream"], "--trainer.max_epochs", "2", script=upstream),
        run(dirs["plain"], "--trainer.max_epochs", "2"),
        run(dirs["jabara"], "--trainer.max_epochs", "2", "--jabara"),
    ]
    for process, out in zip(processes, dirs.values()):
        wait(process, out)
    return dirs


def test_without_the_option_the_script_is_upstreams(two_epochs: dict[str, Path]) -> None:
    upstream, plain = two_epochs["upstream"], two_epochs["plain"]
    assert sorted(p.name for p in plain.iterdir()) == sorted(p.name for p in upstream.iterdir())
    got = read(plain / "checkpoints" / CHECKPOINT, archive=False)
    want = read(upstream / "checkpoints" / CHECKPOINT, archive=False)
    assert same_checkpoint(got, plain, want, upstream)


def test_a_jabara_run_matches_the_plain_run_and_writes_archives(two_epochs: dict[str, Path]) -> None:
    plain, packed = two_epochs["plain"], two_epochs["jabara"]
    # Same files in the same places: top-k with the default save_top_k=1 kept the best epoch and removed the other.
    assert sorted(p.name for p in packed.iterdir()) == sorted(p.name for p in plain.iterdir())
    assert [p.name for p in (packed / "checkpoints").iterdir()] == [CHECKPOINT]

    path = packed / "checkpoints" / CHECKPOINT
    got, want = read(path, archive=True), read(plain / "checkpoints" / CHECKPOINT, archive=False)
    assert same_checkpoint(got, packed, want, plain)
    with pytest.raises(pickle.UnpicklingError):
        torch.load(path, weights_only=False)  # an archive, not a file for torch.load

    # 122 tensors of the resnet18 state_dict, 62 momentum buffers of SGD, and the four scores that ModelCheckpoint keeps.
    assert roles(path) == {"weight": 122, "momentum": 62, "other": 4}
    with Archive.open(path) as archive:
        by_role = {name: archive.meta(name).role for name in archive.names()}
    assert all(name.startswith("state_dict/") for name, role in by_role.items() if role == "weight")
    assert all(name.startswith("optimizer_states/") for name, role in by_role.items() if role == "momentum")
    assert all(name.startswith("callbacks/") for name, role in by_role.items() if role == "other")
    # Lightning stores no random state and, as this model calls no save_hyperparameters, no hyper_parameters either.
    assert set(got) == {
        "epoch",
        "global_step",
        "pytorch-lightning_version",
        "state_dict",
        "loops",
        "callbacks",
        "optimizer_states",
        "lr_schedulers",
    }


def test_a_run_resumed_from_a_jabara_checkpoint_matches_one_resumed_from_a_plain_checkpoint(
    tmp_path: Path, two_epochs: dict[str, Path]
) -> None:
    # Resume from a copy in a directory of its own: ModelCheckpoint deletes the checkpoint it replaces.
    sources = {}
    for kind in ("plain", "jabara"):
        sources[kind] = tmp_path / f"{kind}-only" / CHECKPOINT
        sources[kind].parent.mkdir()
        shutil.copyfile(two_epochs[kind] / "checkpoints" / CHECKPOINT, sources[kind])

    plain, packed = tmp_path / "plain", tmp_path / "jabara"
    logs = run_all(
        (plain, ("--trainer.max_epochs", "3", "--ckpt_path", str(sources["plain"]))),
        (packed, ("--trainer.max_epochs", "3", "--ckpt_path", str(sources["jabara"]), "--jabara")),
    )
    assert all("Restored all states from the checkpoint" in log for log in logs)
    # The resumed run trains epoch 3 only: epoch 2 of the checkpoint is not trained again.
    assert [p.name for p in (packed / "checkpoints").iterdir()] == [RESUMED]

    got = read(packed / "checkpoints" / RESUMED, archive=True)
    want = read(plain / "checkpoints" / RESUMED, archive=False)
    assert got["epoch"] == 2 and got["global_step"] == 6
    assert same_checkpoint(got, packed, want, plain)
    # Not asserted: that these equal a run that never stopped. Lightning keeps the random state out of the checkpoint, so
    # the resumed script seeds again and its last epoch draws the shuffle and crops that epoch 1 drew; that holds for the
    # plain run just the same.


@pytest.mark.parametrize("save_last", ["true", "link"])
def test_save_last_behaves_as_it_does_without_jabara(tmp_path: Path, save_last: str) -> None:
    def extra(out: Path) -> tuple[str, ...]:
        # A second ModelCheckpoint, beside the script's own, that also writes last.ckpt. dirpath is absolute.
        return (
            "--trainer.max_epochs",
            "2",
            "--trainer.callbacks+=ModelCheckpoint",
            f"--trainer.callbacks.save_last={save_last}",
            f"--trainer.callbacks.dirpath={out / 'last'}",
        )

    plain, packed = tmp_path / "plain", tmp_path / "jabara"
    run_all((plain, extra(plain)), (packed, (*extra(packed), "--jabara")))

    def listing(out: Path) -> dict[str, str | None]:
        return {p.name: (os.readlink(p) if p.is_symlink() else None) for p in sorted((out / "last").iterdir())}

    names = listing(plain)
    assert "last.ckpt" in names
    assert listing(packed) == names
    assert (names["last.ckpt"] is not None) == (save_last == "link")
    # Through the link or the copy, last.ckpt is an archive that holds the same checkpoint as upstream's last.ckpt.
    got = read(packed / "last" / "last.ckpt", archive=True)
    want = read(plain / "last" / "last.ckpt", archive=False)
    assert same_checkpoint(got, packed, want, plain)
    assert roles(packed / "last" / "last.ckpt")["weight"] == 122


def test_a_remote_checkpoint_directory_is_refused_at_the_first_save(tmp_path: Path) -> None:
    out = tmp_path / "remote"
    process = run(
        out,
        "--trainer.max_epochs",
        "1",
        "--jabara",
        "--trainer.callbacks+=ModelCheckpoint",
        "--trainer.callbacks.dirpath=memory://checkpoints",
    )
    log = wait(process, out, expected=1)
    assert "memory://checkpoints/epoch=0-step=2.ckpt: JabaraCheckpointIO reads and writes local files only" in log
    assert not (out / "checkpoints").exists()


def run_tiny(out: Path, *args: str, simulate: str | None = None) -> tuple[int, str]:
    """Run `fit` of the script's JabaraCLI on `Tiny` in `out`; return the exit status and the output."""
    out.mkdir(parents=True)
    env = {**os.environ, "TERM": "dumb", **({"JABARA_TEST_LIGHTNING": simulate} if simulate else {})}
    done = subprocess.run(
        [sys.executable, str(HPARAMS_RUNNER), str(SCRIPT), "fit", *args],
        cwd=out,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    return done.returncode, done.stdout + done.stderr


def only_checkpoint(out: Path) -> Path:
    (path,) = (out / "checkpoints").glob("*.ckpt")
    return path


def test_a_jabara_resume_from_an_archive_that_holds_hyperparameters_is_refused(tmp_path: Path) -> None:
    code, log = run_tiny(tmp_path / "saved", "--model.batch_size", "4", "--jabara")
    assert code == 0, log
    archive = only_checkpoint(tmp_path / "saved")
    # The archive holds the hyperparameters; only LightningCLI's own read of them cannot open it.
    hparams = read(archive, archive=True)["hyper_parameters"]
    assert isinstance(hparams, dict) and {"batch_size": 4, "lr": 0.1}.items() <= hparams.items()

    code, log = run_tiny(
        tmp_path / "resumed",
        "--model.batch_size", "8", "--trainer.max_epochs", "2", "--ckpt_path", str(archive), "--jabara",
    )  # fmt: skip
    assert code == 1
    assert f"{archive}: LightningCLI cannot restore the hyperparameters of a Jabara archive" in log
    assert "TRAINING" not in log
    assert not (tmp_path / "resumed" / "checkpoints").exists()


def test_a_plain_resume_takes_the_hyperparameters_from_the_checkpoint_over_the_command_line(tmp_path: Path) -> None:
    # What the refusal protects: without it a --jabara resume would train with 8 here, where a plain one trains with 4.
    code, log = run_tiny(tmp_path / "saved", "--model.batch_size", "4")
    assert code == 0, log
    plain = only_checkpoint(tmp_path / "saved")
    code, log = run_tiny(
        tmp_path / "resumed", "--model.batch_size", "8", "--trainer.max_epochs", "2", "--ckpt_path", str(plain)
    )
    assert code == 0, log
    assert "TRAINING batch_size=4" in log


@pytest.mark.parametrize("simulate", ["hook-missing", "hook-signature"])
def test_a_lightning_without_the_private_hook_is_refused_with_a_message(tmp_path: Path, simulate: str) -> None:
    code, log = run_tiny(tmp_path / simulate, "--jabara", simulate=simulate)
    assert code == 1
    assert "--jabara needs Lightning 2.5.5 to 2.6.6" in log
    assert "AttributeError" not in log and "TypeError" not in log
    assert "TRAINING" not in log


def test_a_plugin_of_the_user_stays_beside_the_jabara_one(tmp_path: Path) -> None:
    plugins = ("--trainer.plugins", "lightning.pytorch.plugins.precision.DoublePrecision")
    code, log = run_tiny(tmp_path / "plain", *plugins)
    assert code == 0, log
    assert "precision=DoublePrecision checkpoint_io=TorchCheckpointIO" in log

    code, log = run_tiny(tmp_path / "jabara", *plugins, "--jabara")
    assert code == 0, log
    assert "precision=DoublePrecision checkpoint_io=JabaraCheckpointIO" in log
    assert read(only_checkpoint(tmp_path / "jabara"), archive=True)["epoch"] == 0


def test_a_checkpoint_io_of_the_user_is_refused_with_jabara(tmp_path: Path) -> None:
    code, log = run_tiny(
        tmp_path / "refused", "--trainer.plugins", "lightning.pytorch.plugins.io.TorchCheckpointIO", "--jabara"
    )
    assert code == 1
    assert "--jabara adds a CheckpointIO to the Trainer, and --trainer.plugins already holds TorchCheckpointIO" in log
    assert "TRAINING" not in log
    assert not (tmp_path / "refused" / "checkpoints").exists()
