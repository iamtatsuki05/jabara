"""Run scripts/integrations/pytorch_imagenet/main.py on CPU with and without --jabara, and resume from both."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from jabara.container import Archive
from jabara.torch import load_state, save_state

pytest.importorskip("torchvision", reason="main.py needs the integrations group: uv sync --group integrations")

HERE = Path(__file__).parent
SCRIPT = HERE.parents[1] / "scripts" / "integrations" / "pytorch_imagenet" / "main.py"
# main.py never ends an epoch on upstream's --dummy size; this runs it unchanged on a smaller FakeData.
RUNNER = HERE / "run_imagenet_small.py"
PLAIN = ("checkpoint.pth.tar", "model_best.pth.tar")
PACKED = ("checkpoint.pth.tar.jbr", "model_best.pth.tar.jbr")


def run(out: Path, *extra: str, arch: str = "resnet18") -> subprocess.Popen[bytes]:
    """Start the script in its own directory `out`, which receives the checkpoint files it writes in its cwd."""
    out.mkdir(parents=True)
    args = [sys.executable, str(RUNNER), str(SCRIPT), "--dummy", "-a", arch, "-b", "8", "-j", "0", "--no-accel"]
    args += ["--seed", "0", *extra]
    with (out.parent / f"{out.name}.log").open("wb") as log:
        return subprocess.Popen(args, cwd=out, stdout=log, stderr=subprocess.STDOUT)


def wait(process: subprocess.Popen[bytes], out: Path, expected: int = 0) -> str:
    code = process.wait(timeout=600)
    log = (out.parent / f"{out.name}.log").read_text(errors="replace")
    assert code == expected, f"main.py exited with {code}:\n{log[-4000:]}"
    return log


def read(path: Path) -> object:
    if path.suffix == ".jbr":
        return load_state(path)
    return torch.load(path, weights_only=True)


def same(a: object, b: object) -> bool:
    """Equal in type, key order, and value; tensors in dtype, shape, and every bit."""
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        # load_state_dict hands each module the `_metadata` of a state_dict, and torch.load keeps it.
        return (
            type(a) is type(b)
            and same(getattr(a, "_metadata", None), getattr(b, "_metadata", None))
            and list(a) == list(b)
            and all(same(a[k], b[k]) for k in a)
        )
    if isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple))
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def roles(path: Path) -> dict[str, str]:
    with Archive.open(path) as archive:
        return {name: archive.meta(name).role for name in archive.names()}


def test_a_jabara_run_matches_the_plain_run(tmp_path: Path) -> None:
    plain, packed = tmp_path / "plain", tmp_path / "jabara"
    processes = [run(plain, "--epochs", "2"), run(packed, "--epochs", "2", "--jabara")]
    for process, out in zip(processes, (plain, packed)):
        wait(process, out)

    assert sorted(p.name for p in plain.iterdir()) == sorted(PLAIN)
    # The Jabara run leaves archives only: no checkpoint.pth.tar or model_best.pth.tar.
    assert sorted(p.name for p in packed.iterdir()) == sorted(PACKED)

    for before, after in zip(PLAIN, PACKED):
        expected, got = read(plain / before), read(packed / after)
        assert same(got, expected)
    checkpoint = read(packed / PACKED[0])
    assert isinstance(checkpoint, dict)
    # Each non-tensor value of the checkpoint dict, and the tensor best_acc1, came back as upstream wrote it.
    assert (checkpoint["epoch"], checkpoint["arch"]) == (2, "resnet18")
    assert isinstance(checkpoint["best_acc1"], torch.Tensor)
    assert checkpoint["scheduler"]["last_epoch"] == 2

    by_role: dict[str, list[str]] = {}
    for name, role in roles(packed / PACKED[0]).items():
        by_role.setdefault(role, []).append(name)
    assert sorted(by_role) == ["momentum", "other", "weight"]
    assert all(n.startswith("state_dict/") for n in by_role["weight"])
    assert all(n.startswith("optimizer/state/") and n.endswith("/momentum_buffer") for n in by_role["momentum"])
    assert by_role["other"] == ["best_acc1"]
    assert len(by_role["momentum"]) == len([n for n in by_role["weight"] if n.endswith((".weight", ".bias"))])


# MNASNet raises on load_state_dict without the module versions in `_metadata`; resnet18 loads either way.
@pytest.mark.parametrize("arch", ["resnet18", "mnasnet0_5"])
def test_a_run_resumed_from_a_jabara_checkpoint_matches_one_resumed_from_a_plain_checkpoint(
    tmp_path: Path, arch: str
) -> None:
    first = {"plain": tmp_path / "plain1", "jabara": tmp_path / "jabara1"}
    processes = [
        run(first["plain"], "--epochs", "2", arch=arch),
        run(first["jabara"], "--epochs", "2", "--jabara", arch=arch),
    ]
    for process, out in zip(processes, first.values()):
        wait(process, out)

    # Resume from a directory that holds only the checkpoint, so a resume that reads model_best.pth.tar(.jbr), which
    # is the file of epoch 1 or 2 depending on the run, finds nothing and trains from epoch 0.
    resume = {}
    for kind, name in (("plain", PLAIN[0]), ("jabara", PACKED[0])):
        resume[kind] = tmp_path / f"{kind}-only" / name
        resume[kind].parent.mkdir()
        shutil.copyfile(first[kind] / name, resume[kind])

    second = {"plain": tmp_path / "plain2", "jabara": tmp_path / "jabara2"}
    processes = [
        run(second["plain"], "--epochs", "3", "--resume", str(resume["plain"]), arch=arch),
        run(second["jabara"], "--epochs", "3", "--resume", str(resume["jabara"]), "--jabara", arch=arch),
    ]
    logs = [wait(process, out) for process, out in zip(processes, second.values())]
    assert all("(epoch 2)" in log and "Epoch: [2]" in log and "Epoch: [1]" not in log for log in logs)

    # model_best is written only when validation accuracy beats the best one loaded from the checkpoint.
    assert {p.name for p in second["jabara"].iterdir()} <= set(PACKED) and PACKED[0] in {
        p.name for p in second["jabara"].iterdir()
    }
    checkpoint = read(second["jabara"] / PACKED[0])
    assert same(checkpoint, read(second["plain"] / PLAIN[0]))
    assert isinstance(checkpoint, dict) and checkpoint["epoch"] == 3
    # Not asserted: that these equal a run that never stopped. main.py keeps the random state out of the checkpoint, so
    # a resumed run reshuffles epoch 2 with the shuffle epoch 1 used; that holds for the plain run just the same.


@pytest.mark.parametrize("option", [["--world-size", "2", "--rank", "0"], ["--multiprocessing-distributed"]])
def test_distributed_training_is_refused_before_it_trains(tmp_path: Path, option: list[str]) -> None:
    out = tmp_path / "refused"
    # Without the refusal the script would wait on upstream's default --dist-url for the whole timeout.
    process = run(out, "--epochs", "1", "--jabara", "--dist-url", "tcp://127.0.0.1:1", *option)
    try:
        assert process.wait(timeout=60) == 2
    finally:
        process.kill()
    log = (tmp_path / "refused.log").read_text()
    assert "--jabara does not support distributed training" in log
    assert "Epoch:" not in log
    assert list(out.iterdir()) == []


def test_a_data_parallel_state_dict_round_trips(tmp_path: Path) -> None:
    # DataParallel and DistributedDataParallel put "module." in front of every key of the model's state_dict.
    wrapped = nn.DataParallel(nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4)))
    state = {"epoch": 1, "state_dict": wrapped.state_dict()}
    assert all(key.startswith("module.") for key in state["state_dict"])
    save_state(state, tmp_path / "c.jbr")
    restored = load_state(tmp_path / "c.jbr")
    assert isinstance(restored, dict)
    assert same(restored, state)
    fresh = nn.DataParallel(nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4)))
    fresh.load_state_dict(restored["state_dict"])
    assert same(fresh.state_dict(), wrapped.state_dict())
