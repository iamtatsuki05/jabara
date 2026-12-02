"""`jabara.hf` with two processes of distributed data-parallel training, on CPU with gloo (`hf_ddp.py`)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import transformers

from jabara.files import SUFFIX
from tests.jabara.test_hf import ORIGINALS

SCRIPT = Path(__file__).with_name("hf_ddp.py")
# torchrun's static rendezvous builds its TCPStore without reading USE_LIBUV, and the Windows wheels have no libuv:
# every launch stops with "DistStoreError: use_libuv was requested but PyTorch was built without libuv support", also
# with USE_LIBUV=0 (measured in CI). The in-process tests of jabara.hf in test_hf.py still run on Windows.
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="torchrun cannot start on Windows: no libuv in torch")
# Before 5.18 the Trainer loads optimizer.pt with map_location=args.device when there is more than one process, which
# on CPU is "cpu:0", and torch refuses it ("don't know how to restore data location ... (tagged with cpu:0)"): a
# 2-process CPU run cannot resume even without Jabara. Only the steps that need a resume to finish are skipped.
CPU_RESUME = tuple(int(n) for n in transformers.__version__.split(".")[:2]) >= (5, 18)
NO_CPU_RESUME = "transformers before 5.18 cannot resume a run of more than one CPU process, even without Jabara"
# A launch took 4 to 11 s on the Linux CI runners and up to 13 s on a loaded laptop. The processes keep the default
# ddp_timeout (1800 s), so a process that hangs keeps its launch running past this bound, and the test fails.
LAUNCH_SECONDS = 90


@dataclass
class Launch:
    returncode: int
    events: list[dict[str, Any]]
    output: str

    def ends(self) -> set[tuple[int, str]]:
        return {(e["step"], e["params"]) for e in self.events if "params" in e}

    def errors(self) -> dict[int, str]:
        return {e["rank"]: e["error"] for e in self.events if "error" in e}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def launch(out: Path, *args: str) -> Launch:
    """Run `hf_ddp.py` in two processes started by torchrun, and return what they printed."""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    # gloo's default interface fails to accept connections on macOS. Windows has no interface named lo.
    if sys.platform != "win32":
        env["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node=2",
        "--master_addr=127.0.0.1",
        f"--master_port={free_port()}",
        str(SCRIPT),
        str(out),
        f"--stacks-after={LAUNCH_SECONDS - 30}",
        *args,
    ]
    with subprocess.Popen(
        command, cwd=out.parent, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=LAUNCH_SECONDS)
        except subprocess.TimeoutExpired:
            # SIGTERM, not SIGKILL: torchrun starts each process in a session of its own and stops them only itself.
            process.terminate()
            try:
                stdout, stderr = process.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()
                stdout, stderr = process.communicate()
            pytest.fail(
                f"the launch did not end within {LAUNCH_SECONDS} s: a process hangs\n{stdout[-2000:]}{stderr[-12000:]}"
            )
    events = [json.loads(line) for line in stdout.splitlines() if line.startswith('{"rank"')]
    return Launch(process.returncode, events, stdout[-2000:] + stderr[-4000:])


def files(directory: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.iterdir())}


@dataclass
class Full:
    out: Path
    ends: set[tuple[int, str]]


@pytest.fixture(scope="module")
def full(tmp_path_factory: pytest.TempPathFactory) -> Full:
    """An uninterrupted 2-process run with Jabara attached: 6 steps, a checkpoint every 2, the best one loaded."""
    out = tmp_path_factory.mktemp("ddp") / "full"
    run = launch(out)
    assert run.returncode == 0, run.output
    assert len(run.ends()) == 1, run.events  # both processes end with the same parameters
    return Full(out, run.ends())


def resume_from(full: Full, tmp_path: Path, *args: str) -> tuple[Launch, Path]:
    out = tmp_path / "resumed"
    shutil.copytree(full.out, out)
    checkpoint = out / "checkpoint-4"
    return launch(out, "--resume", str(checkpoint), *args), checkpoint


def assert_compressed(checkpoint: Path) -> None:
    names = {p.name for p in checkpoint.iterdir()}
    assert {f"{n}{SUFFIX}" for n in ORIGINALS} <= names
    assert not names & set(ORIGINALS)


def test_checkpoints_of_two_processes_are_compressed(full: Full) -> None:
    assert sorted(p.name for p in full.out.glob("checkpoint-*")) == ["checkpoint-4", "checkpoint-6"]
    for checkpoint in full.out.glob("checkpoint-*"):
        assert_compressed(checkpoint)
        assert {"rng_state_0.pth", "rng_state_1.pth"} <= {p.name for p in checkpoint.iterdir()}


@pytest.mark.skipif(not CPU_RESUME, reason=NO_CPU_RESUME)
def test_a_resume_of_two_processes_matches_the_uninterrupted_run(full: Full, tmp_path: Path) -> None:
    before = files(full.out / "checkpoint-4")
    run, checkpoint = resume_from(full, tmp_path)
    assert run.returncode == 0, run.output
    assert run.ends() == full.ends
    assert files(checkpoint) == before


@pytest.mark.skipif(not CPU_RESUME, reason=NO_CPU_RESUME)
def test_a_process_late_to_open_the_files_still_finds_them(full: Full, tmp_path: Path) -> None:
    # Process 1 waits before each load until the restored files are gone, for at most a second: the owner may not
    # delete them before every process has loaded.
    before = files(full.out / "checkpoint-4")
    run, checkpoint = resume_from(full, tmp_path, "--late-rank=1", "--late-seconds=1")
    assert run.returncode == 0, run.output
    assert run.ends() == full.ends
    assert files(checkpoint) == before


def test_without_the_barriers_the_late_process_loses_its_files(full: Full, tmp_path: Path) -> None:
    # The same schedule with the barriers made no-ops: process 1 enters each loader once the owner has restored the
    # files, and then waits (up to 20 s, ending as soon as they are gone) while the owner loads and deletes them, so
    # process 1 finds nothing to load. This is the race that the barriers prevent.
    run, _ = resume_from(full, tmp_path, "--late-rank=1", "--late-seconds=20", "--no-barriers")
    assert run.returncode != 0
    assert run.errors()[1] == f"ValueError: Can't find a valid checkpoint at {tmp_path / 'resumed' / 'checkpoint-4'}"


def test_delta_checkpoints_of_two_processes_keep_their_base_and_resume(tmp_path: Path) -> None:
    out = tmp_path / "delta"
    run = launch(out, "--delta", "--limit=2")
    assert run.returncode == 0, run.output
    # The owner alone rotated: the base and the newest checkpoint stay.
    assert sorted(p.name for p in out.glob("checkpoint-*")) == ["checkpoint-2", "checkpoint-6"]
    if not CPU_RESUME:
        pytest.skip(NO_CPU_RESUME)
    resumed = tmp_path / "resumed"
    shutil.copytree(out, resumed)
    again = launch(resumed, "--delta", "--limit=2", "--resume", str(resumed / "checkpoint-6"))
    assert again.returncode == 0, again.output
    # A resume from the last step reports one step more than the run that saved it (transformers 5.24.1 does so
    # without Jabara too), so only the parameters are compared: those of the delta checkpoint, restored over its base.
    assert {params for _, params in again.ends()} == {params for _, params in run.ends()}


def test_a_process_that_dies_while_loading_leaves_a_checkpoint_the_next_resume_reads(
    full: Full, tmp_path: Path
) -> None:
    run, checkpoint = resume_from(full, tmp_path, "--exit-rank=1")
    assert run.returncode != 0
    # The owner either deleted what it restored (its barrier failed when the peer went away) or was stopped by the
    # launcher first, leaving restored originals beside their archives. Both are states a resume reads.
    names = {p.name for p in checkpoint.iterdir()}
    assert {f"{n}{SUFFIX}" for n in ORIGINALS} <= names
    assert not any(p.suffix == ".tmp" for p in checkpoint.iterdir())
    left = names & set(ORIGINALS)
    if not CPU_RESUME:
        pytest.skip(NO_CPU_RESUME)
    again = launch(checkpoint.parent, "--resume", str(checkpoint))
    assert again.returncode == 0, again.output
    assert again.ends() == full.ends
    assert {p.name for p in checkpoint.iterdir()} & set(ORIGINALS) == left  # a resume never deletes those


def test_a_damaged_archive_stops_every_process_with_the_owners_error(full: Full, tmp_path: Path) -> None:
    out = tmp_path / "resumed"
    shutil.copytree(full.out, out)
    checkpoint = out / "checkpoint-4"
    archive = checkpoint / f"optimizer.pt{SUFFIX}"
    data = bytearray(archive.read_bytes())
    data[len(data) // 3] ^= 0xFF
    archive.write_bytes(bytes(data))
    before = files(checkpoint)
    run = launch(out, "--resume", str(checkpoint), "--ignore-sigterm")
    assert run.returncode != 0
    errors = run.errors()
    assert errors[0].startswith("ChecksumError"), run.output
    assert errors[1].startswith("JabaraError"), run.output
    assert "process 0" in errors[1]
    assert files(checkpoint) == before


def test_a_loader_failing_on_one_process_does_not_hang_the_other(full: Full, tmp_path: Path) -> None:
    run, checkpoint = resume_from(full, tmp_path, "--fail-rank=1")
    assert run.returncode != 0
    assert run.errors()[1] == "RuntimeError: injected loader failure", run.output
    # Both processes passed the second barrier, so the owner deleted what it restored, unless the launcher stopped it
    # first; either way every archive is there and nothing else was left but originals.
    names = {p.name for p in checkpoint.iterdir()}
    assert {f"{n}{SUFFIX}" for n in ORIGINALS} <= names
    assert not any(p.suffix == ".tmp" for p in checkpoint.iterdir())
