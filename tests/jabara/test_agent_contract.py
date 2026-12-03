"""What an agent that runs `jabara` without a terminal relies on: no command waits for input, every exit status is one
that docs/reference/cli.md documents, a failure leaves files as they were, the JSON outputs parse as their models, and
the cheap commands import no deep-learning framework. docs/how-to/use-from-an-agent.md and skills/jabara/ promise
these to agents.
"""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import TypeAdapter

from jabara import cli
from jabara.bench import BenchReport
from jabara.cli import COMMANDS, Listing, main
from jabara.container import Archive
from jabara.files import compress_file, split_archive
from jabara.formats.safetensors import write_safetensors

ROOT = Path(__file__).resolve().parents[2]
JABARA = str(Path(sys.executable).parent / "jabara")
FRAMEWORKS = ("torch", "safetensors", "transformers", "lightning", "zipnn")


def write_checkpoint(directory: Path) -> None:
    """A checkpoint directory as a Trainer leaves it, with one weight tensor; written without torch."""
    directory.mkdir()
    weight = np.random.default_rng(0).standard_normal((64, 32)).astype(np.float32)
    header = b'{"w":{"dtype":"F32","shape":[64,32],"data_offsets":[0,8192]}}'
    write_safetensors(directory / "model.safetensors", header, [weight.tobytes()])
    (directory / "trainer_state.json").write_text('{"global_step": 1}\n', encoding="utf-8")


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`ckpt/` uncompressed, `arch/` holding its archive alone, `bad/` an archive with one flipped byte, and `mixed/`
    a good archive that sorts before a bad one, `split/` the archive in two parts, and `torn/` the same with the second
    part gone."""
    root = tmp_path_factory.mktemp("agent")
    write_checkpoint(root / "ckpt")
    (root / "arch").mkdir()
    archive = root / "arch" / "model.safetensors.jbr"
    compress_file(root / "ckpt" / "model.safetensors", keep=True)
    (root / "ckpt" / "model.safetensors.jbr").rename(archive)
    data = bytearray(archive.read_bytes())
    data[100] ^= 0xFF
    (root / "bad").mkdir()
    (root / "bad" / "model.safetensors.jbr").write_bytes(bytes(data))
    (root / "mixed").mkdir()
    shutil.copy(archive, root / "mixed" / "a.safetensors.jbr")
    (root / "mixed" / "b.safetensors.jbr").write_bytes(bytes(data))
    for name in ("split", "torn"):
        (root / name).mkdir()
        shutil.copy(archive, root / name / archive.name)
        split_archive(root / name / archive.name, parts=2)
    (root / "torn" / f"{archive.name}.002").unlink()
    return root


def snapshot(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def headless(argv: list[str], cwd: Path, timeout: float = 120) -> subprocess.CompletedProcess[str]:
    """Run `argv` with no terminal and with stdin an empty pipe that stays open, so a program that read stdin or
    prompted would block until the timeout instead of seeing end of file."""
    read_end, write_end = os.pipe()
    try:
        return subprocess.run(
            argv, cwd=cwd, stdin=read_end, capture_output=True, text=True, timeout=timeout, check=False
        )
    finally:
        os.close(read_end)
        os.close(write_end)


def jabara(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return headless([JABARA, *args], cwd)


@pytest.mark.parametrize(
    "args",
    [
        ("--help",),
        ("--version",),
        ("help", "ls"),
        ("codecs",),
        ("ls", "arch"),
        ("ls", "--json", "arch"),
        ("verify", "arch"),
    ],
    ids=" ".join,
)
def test_a_closed_pipe_ends_the_command_quietly_with_status_141(workspace: Path, args: tuple[str, ...]) -> None:
    """A reader that is gone before the command writes, as `head` is once it has its lines: no traceback, no
    message, and the status a shell reports for a program that SIGPIPE ends."""
    read, write = os.pipe()
    os.close(read)
    with subprocess.Popen([JABARA, *args], cwd=workspace, stdout=write, stderr=subprocess.PIPE) as proc:
        os.close(write)
        _, err = proc.communicate(timeout=60)
    assert (proc.returncode, err) == (141, b"")


@pytest.mark.parametrize("damaged", [False, True], ids=["sound", "damaged-first"])
def test_a_recursive_compress_into_a_closed_pipe_ends_quietly_or_with_its_failure(
    tmp_path: Path, damaged: bool
) -> None:
    """In a fresh directory, so that the compress changes no file of the shared workspace. Each checkpoint's error is
    wrapped on its way out, which must not turn a closed output into a failure, or a failure into 141. Unbuffered, so
    that the first write fails inside the checkpoint's work, where main printed `[Errno 32] Broken pipe` and exited 1."""
    (tmp_path / "runs").mkdir()
    for name in ("checkpoint-1", "checkpoint-2"):
        write_checkpoint(tmp_path / "runs" / name)
    if damaged:
        (tmp_path / "runs" / "checkpoint-1" / "model.safetensors").write_bytes(b"not a safetensors file")
    read, write = os.pipe()
    os.close(read)
    argv = [JABARA, "compress", "--keep", "--recursive", "runs"]
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with subprocess.Popen(argv, cwd=tmp_path, env=env, stdout=write, stderr=subprocess.PIPE) as proc:
        os.close(write)
        _, err = proc.communicate(timeout=60)
    if damaged:
        assert proc.returncode == 1
        assert err.decode().startswith(f"jabara: {Path('runs', 'checkpoint-1')}: ")
    else:
        assert (proc.returncode, err) == (141, b"")


def test_a_failed_command_keeps_status_1_when_the_pipe_is_closed(workspace: Path) -> None:
    """A verify that finds damage must not read as output that was cut: the command's own status wins over 141."""
    read, write = os.pipe()
    os.close(read)
    with subprocess.Popen([JABARA, "verify", "mixed"], cwd=workspace, stdout=write, stderr=subprocess.PIPE) as proc:
        os.close(write)
        _, err = proc.communicate(timeout=60)
    assert proc.returncode == 1
    assert err.decode().startswith(f"jabara: {Path('mixed', 'b.safetensors.jbr')}: ")


@pytest.mark.skipif(sys.platform == "win32", reason="subprocess cannot start a process with descriptor 1 closed there")
@pytest.mark.parametrize("args", [("codecs",), ("--help",), ("verify", "arch")], ids=" ".join)
def test_no_standard_output_at_all_is_not_an_error(workspace: Path, args: tuple[str, ...]) -> None:
    """Started with descriptor 1 closed (`>&-`), Python sets sys.stdout to None; the output goes nowhere."""
    closing = "import os, sys\nos.close(1)\nos.execv(sys.argv[1], sys.argv[1:])"
    done = subprocess.run(
        [sys.executable, "-c", closing, JABARA, *args], cwd=workspace, capture_output=True, timeout=60, check=False
    )
    assert (done.returncode, done.stderr) == (0, b"")


@pytest.mark.parametrize("args", [["codecs"], ["--help"]], ids=" ".join)
def test_main_runs_without_a_standard_output(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> None:
    monkeypatch.setattr(sys, "stdout", None)
    assert exit_code(args) in (0, None)


def exit_code(args: list[str]) -> object:
    try:
        main(args)
    except SystemExit as e:
        return e.code
    return None


class _Refusing(io.RawIOBase):
    """The write end of a pipe whose reader is gone, as Windows reports it: EINVAL and no file name."""

    def writable(self) -> bool:
        return True

    def write(self, data: object) -> int:
        raise OSError(errno.EINVAL, "Invalid argument")


@pytest.mark.parametrize("args", [["codecs"], ["--help"], ["codecs", "--long"]], ids=" ".join)
def test_windows_reports_a_closed_pipe_at_the_write_to_standard_output(
    monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    monkeypatch.setattr(cli, "_WINDOWS", True)
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BufferedWriter(_Refusing(), buffer_size=64)))
    monkeypatch.setattr(os, "dup2", lambda fd, fd2: None)  # the stand-in has no descriptor to point elsewhere
    monkeypatch.setattr(sys.stdout, "fileno", lambda: -1, raising=False)
    assert exit_code(args) == 141


def test_an_einval_that_is_not_a_write_to_standard_output_is_the_commands_error(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Windows raises EINVAL for a bad file name too, and an error that names no file is not therefore a closed pipe."""

    def refused(*args: object, **kwargs: object) -> None:
        raise OSError(errno.EINVAL, "Invalid argument")

    monkeypatch.setattr(cli, "_WINDOWS", True, raising=False)
    monkeypatch.setattr(Archive, "open", refused)
    assert exit_code(["ls", str(workspace / "arch")]) == 1
    assert capsys.readouterr().err == "jabara: [Errno 22] Invalid argument\n"


def test_a_program_that_reads_stdin_would_time_out(tmp_path: Path) -> None:
    with pytest.raises(subprocess.TimeoutExpired):
        headless([sys.executable, "-c", "input()"], tmp_path, timeout=2)


# Each case runs in a fresh copy of the workspace, so a command that changes files cannot affect another case.
SUCCEEDS = [
    ("compress", "--keep", "ckpt"),
    ("compress", "ckpt"),
    ("decompress", "--keep", "arch"),
    ("ls", "arch"),
    ("ls", "--json", "arch"),
    ("verify", "arch"),
    ("verify", "split"),
    ("ls", "split"),
    ("decompress", "--keep", "split"),
    ("decompress", "--jobs", "2", "--keep", "split"),
    ("compress", "--parts", "2", "--keep", "ckpt"),
    ("split", "arch/model.safetensors.jbr", "--parts", "2"),
    ("join", "split/model.safetensors.jbr"),
    ("export-weights", "arch/model.safetensors.jbr", "weights.safetensors"),
    ("bench", "--repeats", "1", "--candidates", "raw/1", "ckpt"),
    ("bench", "--json", "--repeats", "1", "--candidates", "raw/1", "ckpt"),
    ("codecs",),
    ("--version",),
    ("--help",),
    *[(name, "--help") for name in COMMANDS],
]
FAILS = [
    ("compress", "missing"),
    ("compress", "ckpt/trainer_state.json"),
    ("decompress", "ckpt"),
    ("decompress", "--jobs", "2", "mixed"),
    ("decompress", "--keep", "arch/model.safetensors.jbr", "--base", "missing.jbr"),
    ("ls", "ckpt"),
    ("verify", "bad"),
    ("verify", "ckpt/model.safetensors"),
    ("verify", "torn"),
    ("join", "torn/model.safetensors.jbr"),
    ("join", "arch/model.safetensors.jbr"),
    ("split", "split/model.safetensors.jbr", "--parts", "2"),
    ("split", "arch/model.safetensors.jbr", "--parts", "9"),
    ("export-weights", "arch/model.safetensors.jbr", "ckpt/model.safetensors"),
    ("bench", "missing"),
    ("bench", "--candidates", "no-such-codec/1", "ckpt"),
]
USAGE = [
    ("no-such-command",),
    ("compress",),
    ("compress", ""),
    ("compress", "--no-such-flag", "ckpt"),
    ("verify", "--threads", "0", "arch"),
    ("decompress", "--jobs", "0", "arch"),
    ("split", "arch"),
    ("split", "arch", "--parts", "1"),
    ("compress", "ckpt", "--parts", "2", "--part-size", "1MB"),
    ("codecs", "--no-such-flag"),
    ("codecs", "--version"),
    ("--version", "--no-such-flag"),
    ("--no-such-flag", "--version"),
    ("--version", "codecs"),
]


def documented_statuses() -> set[int]:
    page = (ROOT / "docs" / "reference" / "cli.md").read_text(encoding="utf-8")
    table = page.split("## Exit status", 1)[1]
    return {int(n) for n in re.findall(r"^\| (\d+) \|", table, flags=re.MULTILINE)}


def test_the_cases_cover_every_documented_status() -> None:
    assert documented_statuses() == {0, 1, 2, 141}  # 141: test_a_closed_pipe_ends_the_command_quietly_with_status_141


@pytest.mark.parametrize("args", SUCCEEDS, ids=" ".join)
def test_success_exits_0_with_output_on_stdout_only(workspace: Path, tmp_path: Path, args: tuple[str, ...]) -> None:
    root = tmp_path / "w"
    shutil.copytree(workspace, root)
    done = jabara(*args, cwd=root)
    assert (done.returncode, done.stderr) == (0, "")
    assert done.stdout or args[0] == "export-weights"


@pytest.mark.parametrize("args", FAILS, ids=" ".join)
def test_failure_exits_1_with_one_line_on_stderr_and_changes_nothing(
    workspace: Path, tmp_path: Path, args: tuple[str, ...]
) -> None:
    root = tmp_path / "w"
    shutil.copytree(workspace, root)
    before = snapshot(root)
    done = jabara(*args, cwd=root)
    assert (done.returncode, done.stdout) == (1, "")
    assert done.stderr.startswith("jabara: ")
    assert len(done.stderr.splitlines()) == 1
    assert snapshot(root) == before


@pytest.mark.parametrize("args", USAGE, ids=lambda a: " ".join(a) or "(none)")
def test_usage_error_exits_2_and_changes_nothing(workspace: Path, tmp_path: Path, args: tuple[str, ...]) -> None:
    root = tmp_path / "w"
    shutil.copytree(workspace, root)
    before = snapshot(root)
    done = jabara(*args, cwd=root)
    assert (done.returncode, done.stdout) == (2, "")
    assert done.stderr.startswith("usage: jabara")
    assert "error: " in done.stderr.splitlines()[-1]
    assert snapshot(root) == before


def test_bare_jabara_prints_the_overview_on_stderr_and_exits_2(workspace: Path) -> None:
    done = jabara(cwd=workspace)
    assert (done.returncode, done.stdout) == (2, "")
    assert done.stderr.startswith("usage: jabara")
    assert "error: " not in done.stderr
    assert all(name in done.stderr for name in COMMANDS)


SKILL_FILES = ("skills/jabara/SKILL.md", "skills/jabara/reference.md", "docs/how-to/use-from-an-agent.md")


def skill_text() -> str:
    return "\n".join((ROOT / name).read_text(encoding="utf-8") for name in SKILL_FILES)


def test_the_error_messages_the_skill_quotes_are_what_the_cli_prints(workspace: Path, tmp_path: Path) -> None:
    both = tmp_path / "both"
    shutil.copytree(workspace / "ckpt", both)
    shutil.copy(workspace / "arch" / "model.safetensors.jbr", both)
    (tmp_path / "empty").mkdir()
    cases = [
        (
            ("compress", str(both)),
            (
                "holds both model.safetensors and model.safetensors.jbr, which may differ; nothing was changed; to see "
                "which to keep, run jabara compress --dry-run --keep"
            ),
        ),
        (("compress", "arch"), "no checkpoint files to compress"),
        (("ls", str(tmp_path / "empty")), "no *.jbr archives"),
        (("verify", "torn"), "part 2 of 2 is missing"),
        (("join", "arch/model.safetensors.jbr"), "is not split"),
        (("split", "split/model.safetensors.jbr", "--parts", "2"), "is already split; join it first"),
    ]
    text = skill_text()
    for args, message in cases:
        done = jabara(*args, cwd=workspace)
        assert (done.returncode, message in done.stderr) == (1, True), done.stderr
        quoted = message.replace("model.safetensors and model.safetensors.jbr", "X and X.jbr")
        assert message in text or quoted in text


def first_column(table: str) -> list[str]:
    return [line.split("|")[1] for line in table.splitlines() if line.startswith("| `")]


def test_the_command_list_in_the_reference_is_the_cli(workspace: Path) -> None:
    page = (ROOT / "skills/jabara/reference.md").read_text(encoding="utf-8")
    table = page.split("## The command contract", 1)[1].split("Exit status:", 1)[0]
    assert {cell.split()[0].strip("`") for cell in first_column(table)} == set(COMMANDS)


def test_the_options_in_the_reference_are_the_ones_of_each_command(workspace: Path) -> None:
    page = (ROOT / "skills/jabara/reference.md").read_text(encoding="utf-8")
    table = page.split("## The command contract", 1)[1].split("Exit status:", 1)[0]
    for cell in first_column(table):
        name = cell.split()[0].strip("`")
        documented = set(re.findall(r"--[a-z][a-z-]*", cell))
        usage = jabara(name, "-h", cwd=workspace).stdout.split("\n\n", 1)[0]
        assert documented == set(re.findall(r"--[a-z][a-z-]*", usage)) - {"--help"}, name


def test_the_codec_ids_in_the_reference_are_the_registered_ones(workspace: Path) -> None:
    page = (ROOT / "skills/jabara/reference.md").read_text(encoding="utf-8")
    table = page.split("## Codecs", 1)[1].split("`jabara codecs` lists", 1)[0]
    listed = {i for cell in first_column(table) for i in re.findall(r"`([a-z0-9-]+/\d+)`", cell)}
    assert listed == set(jabara("codecs", cwd=workspace).stdout.split())


def test_verify_of_a_directory_reports_the_archives_before_the_failure(workspace: Path) -> None:
    # The one documented exception to "status 1 leaves stdout empty".
    done = jabara("verify", "mixed", cwd=workspace)
    assert (done.returncode, done.stdout) == (1, f"ok {Path('mixed', 'a.safetensors.jbr')}\n")
    assert done.stderr.startswith(f"jabara: {Path('mixed', 'b.safetensors.jbr')}: ")
    assert len(done.stderr.splitlines()) == 1


def test_json_outputs_parse_as_their_models(workspace: Path) -> None:
    listing = jabara("ls", "--json", "arch", cwd=workspace)
    [item] = TypeAdapter(list[Listing]).validate_json(listing.stdout)
    assert item.path == str(Path("arch", "model.safetensors.jbr"))
    assert [t.meta.name for t in item.tensors] == ["w"]

    # The published schema (docs/reference/schemas.md) is BenchReport.model_json_schema(); test_reference pins it.
    bench = jabara("bench", "--json", "--repeats", "1", "--candidates", "raw/1,zstd/1", "ckpt", cwd=workspace)
    assert len(bench.stdout.splitlines()) == 1
    report = BenchReport.model_validate_json(bench.stdout)
    assert [(r.candidate, r.role, r.bit_exact) for r in report.rows] == [
        ("raw/1", "weight", True),
        ("zstd/1", "weight", True),
    ]


@pytest.mark.parametrize(
    "args", [("--help",), ("codecs",), ("no-such-command",), *[(name, "--help") for name in COMMANDS]], ids=" ".join
)
def test_cheap_commands_import_no_framework(args: tuple[str, ...]) -> None:
    code = (
        "import sys\n"
        "from jabara.cli import main\n"
        "try:\n"
        "    main(sys.argv[1:])\n"
        "except SystemExit:\n"
        "    pass\n"
        f"loaded = [m for m in {FRAMEWORKS!r} if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, *args], stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


MANIFESTS = (".claude-plugin/marketplace.json", ".cursor-plugin/marketplace.json")


def skill_name() -> str:
    frontmatter = (ROOT / "skills/jabara/SKILL.md").read_text(encoding="utf-8").split("---", 2)[1]
    match = re.search(r"^name: (.+)$", frontmatter, flags=re.MULTILINE)
    assert match
    return match.group(1).strip()


@pytest.mark.parametrize("manifest", MANIFESTS)
def test_every_plugin_manifest_points_at_the_one_skill(manifest: str) -> None:
    # .claude-plugin/ serves Claude Code, Codex, and Copilot CLI; .cursor-plugin/ serves Cursor. Both rely on the
    # default skills/ discovery, so a manifest that names another source or a skills path would load something else.
    data = json.loads((ROOT / manifest).read_text(encoding="utf-8"))
    assert data["name"] == skill_name()
    assert data["plugins"]
    for plugin in data["plugins"]:
        root = (ROOT / manifest).parent.parent / plugin["source"]
        assert root.resolve() == ROOT
        assert plugin["name"] == skill_name()
        assert (root / "skills" / plugin["name"] / "SKILL.md").is_file()
        assert "skills" not in plugin


def test_the_claude_plugin_manifest_names_files_that_exist() -> None:
    data = json.loads((ROOT / ".claude-plugin/plugin.json").read_text(encoding="utf-8"))
    assert data["name"] == skill_name()
    assert (ROOT / "skills" / data["name"] / "SKILL.md").is_file()
