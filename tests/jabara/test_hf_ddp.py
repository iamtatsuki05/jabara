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
# A launch took 4 to 11 s on the Linux CI runners and 8 to 21 s on the macOS CI runner (the first launch of a job is
# the slowest: it imports torch cold). The bound is four times the slowest launch on a CI runner, rounded up; a Mac
# laptop that other jobs loaded took 4 to 41 s, within it. The processes keep the default ddp_timeout (1800 s), so a process that hangs keeps its launch running past
# this bound, and the test fails.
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
            # torchrun looks up its own host name at start and at exit, and each connection to the store looks up the
            # peer's address: where those lookups are slow (35 s each on the macOS CI runner before tests.yml changed
            # its resolver order), the stacks stop in one of these.
            slow = "getfqdn" in stderr or "_create_c10d_store" in stderr
            hint = "hint: a process waited in a host-name lookup; are reverse lookups slow on this machine?\n"
            pytest.fail(
                f"the launch did not end within {LAUNCH_SECONDS} s: a process hangs\n"
                f"{hint if slow else ''}{stdout[-2000:]}{stderr[-12000:]}"
            )
    events = [json.loads(line) for line in stdout.splitlines() if line.startswith('{"rank"')]
    return Launch(process.returncode, events, stdout[-2000:] + stderr[-4000:])


def files(directory: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.iterdir())}


def parameters(run: Launch) -> set[str]:
    # A resume from the last step reports one step more than the run that saved it (transformers 5.24.1 does so without
    # Jabara too), so runs are compared by their parameters alone.
    return {params for _, params in run.ends()}


@dataclass
class Full:
    out: Path
    parameters: set[str]


@pytest.fixture(scope="module")
def full(tmp_path_factory: pytest.TempPathFactory) -> Full:
    """An uninterrupted 2-process run with Jabara attached and delta checkpoints: 6 steps, a checkpoint every 2, at most
    2 kept, the best one loaded at the end. Every test resumes from a copy of its last checkpoint, a delta archive."""
    out = tmp_path_factory.mktemp("ddp") / "full"
    run = launch(out, "--delta", "--limit=2")
    assert run.returncode == 0, run.output
    assert len(run.ends()) == 1, run.events  # both processes end with the same parameters
    return Full(out, parameters(run))


def resume_from(full: Full, tmp_path: Path, *args: str, damage: bool = False) -> tuple[Launch, Path, dict[str, str]]:
    out = tmp_path / "resumed"
    shutil.copytree(full.out, out)
    checkpoint = out / "checkpoint-6"
    if damage:
        archive = checkpoint / f"optimizer.pt{SUFFIX}"
        data = bytearray(archive.read_bytes())
        data[len(data) // 3] ^= 0xFF
        archive.write_bytes(bytes(data))
    before = files(checkpoint)
    return launch(out, "--delta", "--limit=2", "--resume", str(checkpoint), *args), checkpoint, before


def assert_compressed(checkpoint: Path) -> None:
    names = {p.name for p in checkpoint.iterdir()}
    assert {f"{n}{SUFFIX}" for n in ORIGINALS} <= names
    assert not names & set(ORIGINALS)


def test_checkpoints_of_two_processes_are_compressed_and_keep_their_base(full: Full) -> None:
    # The owner alone compressed and rotated: the base (the first checkpoint) and the newest one stay.
    assert sorted(p.name for p in full.out.glob("checkpoint-*")) == ["checkpoint-2", "checkpoint-6"]
    for checkpoint in full.out.glob("checkpoint-*"):
        assert_compressed(checkpoint)
        assert {"rng_state_0.pth", "rng_state_1.pth"} <= {p.name for p in checkpoint.iterdir()}


@pytest.mark.skipif(not CPU_RESUME, reason=NO_CPU_RESUME)
def test_a_resume_matches_the_uninterrupted_run_even_with_a_process_late_to_open_the_files(
    full: Full, tmp_path: Path
) -> None:
    # Process 1 waits before each load until the restored files are gone, for at most a second: the owner may not
    # delete them before every process has loaded. The delta archives are restored over their base.
    run, checkpoint, before = resume_from(full, tmp_path, "--late-rank=1", "--late-seconds=1")
    assert run.returncode == 0, run.output
    assert parameters(run) == full.parameters
    assert files(checkpoint) == before


def test_without_the_barriers_the_late_process_loses_its_files(full: Full, tmp_path: Path) -> None:
    # The same schedule with the barriers made no-ops: process 1 enters each loader once the owner has restored the
    # files, and then waits (up to 20 s, ending as soon as they are gone) while the owner loads and deletes them, so
    # process 1 finds nothing to load. This is the race that the barriers prevent.
    run, checkpoint, _ = resume_from(full, tmp_path, "--late-rank=1", "--late-seconds=20", "--no-barriers")
    assert run.returncode != 0
    assert run.errors()[1] == f"ValueError: Can't find a valid checkpoint at {checkpoint}"


def test_a_process_that_dies_while_loading_leaves_a_checkpoint_the_next_resume_reads(
    full: Full, tmp_path: Path
) -> None:
    run, checkpoint, _ = resume_from(full, tmp_path, "--exit-rank=1")
    assert run.returncode != 0
    # The owner either deleted what it restored (its barrier failed when the peer went away) or was stopped by the
    # launcher first, leaving restored originals beside their archives. Both are states a resume reads.
    names = {p.name for p in checkpoint.iterdir()}
    assert {f"{n}{SUFFIX}" for n in ORIGINALS} <= names
    assert not any(p.suffix == ".tmp" for p in checkpoint.iterdir())
    left = names & set(ORIGINALS)
    if not CPU_RESUME:
        pytest.skip(NO_CPU_RESUME)
    again = launch(checkpoint.parent, "--delta", "--limit=2", "--resume", str(checkpoint))
    assert again.returncode == 0, again.output
    assert parameters(again) == full.parameters
    assert {p.name for p in checkpoint.iterdir()} & set(ORIGINALS) == left  # a resume never deletes those


def test_a_damaged_archive_stops_every_process_with_the_owners_error(full: Full, tmp_path: Path) -> None:
    run, checkpoint, before = resume_from(full, tmp_path, "--ignore-sigterm", damage=True)
    assert run.returncode != 0
    errors = run.errors()
    assert errors[0].startswith("ChecksumError"), run.output
    assert errors[1].startswith("JabaraError"), run.output
    assert "process 0" in errors[1]
    assert files(checkpoint) == before


def test_a_loader_failing_on_one_process_does_not_hang_the_other(full: Full, tmp_path: Path) -> None:
    run, checkpoint, _ = resume_from(full, tmp_path, "--fail-rank=1")
    assert run.returncode != 0
    assert run.errors()[1] == "RuntimeError: injected loader failure", run.output
    # Both processes passed the second barrier, so the owner deleted what it restored, unless the launcher stopped it
    # first; either way every archive is there and nothing else was left but originals.
    names = {p.name for p in checkpoint.iterdir()}
    assert {f"{n}{SUFFIX}" for n in ORIGINALS} <= names
    assert not any(p.suffix == ".tmp" for p in checkpoint.iterdir())
