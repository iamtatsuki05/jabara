"""Statements that the pages make about the command (export-weights, and messages they quote), checked against it."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jabara.schemas import WeightsSchema
from jabara.torch import save_state

torch = pytest.importorskip("torch")

JABARA = str(Path(sys.executable).parent / "jabara")


def _run(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([JABARA, *args], cwd=cwd, capture_output=True, text=True, check=False)


def test_export_weights_refuses_a_compressed_model_pt(tmp_path: Path) -> None:
    state = torch.nn.Linear(4, 4).state_dict()
    torch.save(state, tmp_path / "model.pt")
    assert _run("compress", "model.pt", cwd=tmp_path).returncode == 0
    assert "weight float32 [4, 4] other" in _run("ls", "model.pt.jbr", cwd=tmp_path).stdout
    result = _run("export-weights", "model.pt.jbr", "out.safetensors", cwd=tmp_path)
    assert (result.returncode, result.stdout) == (1, "")
    assert result.stderr == "jabara: model.pt.jbr: no tensors with role 'weight'\n"


def test_export_weights_accepts_save_state_with_the_weights_schema(tmp_path: Path) -> None:
    save_state(torch.nn.Linear(4, 4).state_dict(), tmp_path / "w.jbr", schema=WeightsSchema())
    assert _run("export-weights", "w.jbr", "out.safetensors", cwd=tmp_path).returncode == 0
    assert (tmp_path / "out.safetensors").is_file()


@pytest.mark.skipif(os.name != "posix", reason="Windows files have no permission bits")
def test_export_weights_restores_the_bits_of_a_safetensors_archive_and_writes_any_other_as_a_new_file(
    tmp_path: Path,
) -> None:
    safetensors = pytest.importorskip("safetensors.torch")
    safetensors.save_file({"w": torch.zeros(4)}, str(tmp_path / "m.safetensors"))
    assert _run("compress", "m.safetensors", cwd=tmp_path).returncode == 0
    save_state({"w": torch.zeros(4)}, tmp_path / "w.jbr", schema=WeightsSchema())
    (tmp_path / "new").write_bytes(b"")  # the mode that a new file gets here
    for archive in ("m.safetensors.jbr", "w.jbr"):
        (tmp_path / archive).chmod(0o600)
        assert _run("export-weights", archive, f"{archive}.out", cwd=tmp_path).returncode == 0
    bits = {p: (tmp_path / p).stat().st_mode & 0o777 for p in ("m.safetensors.jbr.out", "w.jbr.out", "new")}
    assert bits["m.safetensors.jbr.out"] == 0o600
    assert bits["w.jbr.out"] == bits["new"]


def test_bench_header_and_what_the_seconds_cover(tmp_path: Path) -> None:
    safetensors = pytest.importorskip("safetensors.torch")
    safetensors.save_file({"w": torch.zeros(8, 8)}, str(tmp_path / "m.safetensors"))
    result = _run("bench", "m.safetensors", "--repeats", "2", "--candidates", "raw/1,zstd/1", cwd=tmp_path)
    header, *rows = result.stdout.splitlines()
    assert header.endswith("threads, best of 2, 1 warm-up, chunk 16777216 bytes")
    assert [r.split(" ")[0] for r in rows] == ["raw/1", "zstd/1"]
    page = (Path(__file__).parents[2] / "docs" / "reference" / "cli.md").read_text(encoding="utf-8")
    assert "`<n> threads, best of <repeats>, <w> warm-up, chunk <size> bytes`" in page


ROOT = Path(__file__).parents[2]


def _as_quoted(line: str) -> str:
    """The line as the pages quote it: the long list of file names in its first parentheses written as `...`."""
    return re.sub(r" \([^)]*\)", " (...)", line.strip(), count=1)


def _write_safetensors(path: Path) -> None:
    numpy_file = pytest.importorskip("safetensors.numpy")
    path.parent.mkdir(parents=True, exist_ok=True)
    numpy_file.save_file({"w": np.zeros(2, dtype="float32")}, str(path))


@pytest.mark.parametrize("page", ["docs/how-to/use-from-an-agent.md", "docs/ja/how-to/use-from-an-agent.md"])
def test_a_keep_rerun_after_the_originals_are_deleted_prints_what_the_page_quotes(tmp_path: Path, page: str) -> None:
    _write_safetensors(tmp_path / "checkpoint-1000" / "model.safetensors")
    assert _run("compress", "checkpoint-1000", cwd=tmp_path).returncode == 0  # only the archive is left
    result = _run("compress", "--keep", "checkpoint-1000", cwd=tmp_path)
    assert result.returncode == 1
    assert f"`{_as_quoted(result.stderr)}`" in (ROOT / page).read_text(encoding="utf-8")


@pytest.mark.parametrize("page", ["docs/how-to/compress-many-runs.md", "docs/ja/how-to/compress-many-runs.md"])
def test_compress_on_a_run_prints_what_the_page_quotes(tmp_path: Path, page: str) -> None:
    for checkpoint in ("checkpoint-2", "checkpoint-4"):
        _write_safetensors(tmp_path / "runs" / "seed-0" / checkpoint / "model.safetensors")
    result = _run("compress", "runs/seed-0", cwd=tmp_path)
    assert result.returncode == 1
    # The command prints the path with the platform's separator; the page spells it as typed on Linux and macOS.
    printed = result.stderr.replace(f"jabara: {Path('runs/seed-0')}: ", "jabara: runs/seed-0: ", 1)
    assert f"`{_as_quoted(printed)}`" in (ROOT / page).read_text(encoding="utf-8")


def test_a_pair_is_checked_by_naming_its_file_and_the_directory_form_passes_over_a_npy_pair(tmp_path: Path) -> None:
    page = " ".join((ROOT / "docs" / "reference" / "cli.md").read_text(encoding="utf-8").split())
    assert (
        "Check the pair before you remove either: `jabara compress --dry-run --keep <file>`, naming the file" in page
    )
    assert "passes over a pair such as `x.npy` beside `x.npy.jbr`" in page
    np.save(tmp_path / "x.npy", np.arange(8, dtype="float32"))
    assert _run("compress", "--keep", "x.npy", cwd=tmp_path).returncode == 0
    with (tmp_path / "x.npy").open("ab") as f:  # the file changes after it was compressed
        f.write(b"x")
    _write_safetensors(tmp_path / "model.safetensors")
    directory = _run("compress", "--dry-run", "--keep", ".", cwd=tmp_path)
    assert directory.returncode == 0
    assert "x.npy" not in directory.stdout + directory.stderr
    named = _run("compress", "--dry-run", "--keep", "x.npy", cwd=tmp_path)
    assert named.returncode == 1
    assert "holds both x.npy and x.npy.jbr, and x.npy is not what was compressed" in named.stderr


def _as_pattern(quoted: str) -> str:
    """A message as the pages quote it, with `<archive>`, `<name>`, `<path>`, `<c>`, `<d>` and `<reason>` standing for
    what varies."""
    parts = re.split(r"(<archive>|<name>|<path>|<c>|<d>|<reason>)", quoted)
    wild = {"<archive>": r"\S+", "<name>": r"\S+", "<path>": r"\S+", "<c>": r"\d+", "<d>": r"\d+", "<reason>": r".+"}
    return "".join(wild.get(p, re.escape(p)) for p in parts)


@pytest.mark.parametrize("page", ["docs/reference/cli.md", "docs/ja/reference/cli.md"])
def test_a_missing_and_a_damaged_base_print_what_the_page_quotes(tmp_path: Path, page: str) -> None:
    text = (ROOT / page).read_text(encoding="utf-8")
    missing = "base <name> (index crc <c>) is missing or changed"
    damaged = "<archive>: base <name> (index crc <c>) is damaged: <reason>"
    assert f"`{missing}`" in text
    assert f"`{damaged}`" in text
    for step in (1, 2):
        _write_safetensors(tmp_path / "run" / f"checkpoint-{step}" / "model.safetensors")
    assert _run("compress", "run", "--recursive", "--delta", "first", cwd=tmp_path).returncode == 0
    base = tmp_path / "run" / "checkpoint-1" / "model.safetensors.jbr"
    delta = str(Path("run") / "checkpoint-2" / "model.safetensors.jbr")
    data = bytearray(base.read_bytes())
    data[len(data) - 30] ^= 0xFF  # inside the index, which the trailer after it still records
    base.write_bytes(bytes(data))
    result = _run("verify", "run", "--recursive", cwd=tmp_path)
    failed = next(ln for ln in result.stdout.splitlines() if ln.startswith(f"FAILED {delta}: "))
    assert re.fullmatch("FAILED " + _as_pattern(damaged), failed), failed
    base.unlink()
    result = _run("verify", "run", "--recursive", cwd=tmp_path)
    failed = next(ln for ln in result.stdout.splitlines() if ln.startswith(f"FAILED {delta}: "))
    assert re.fullmatch(f"FAILED {re.escape(delta)}: " + _as_pattern(missing), failed), failed


@pytest.mark.parametrize("page", ["docs/reference/cli.md", "docs/ja/reference/cli.md"])
def test_a_wrong_base_prints_what_the_page_quotes(tmp_path: Path, page: str) -> None:
    wrong = "<archive>: written against base '<name>' (index crc <c>), got '<path>' (index crc <d>)"
    assert f"`{wrong}`" in (ROOT / page).read_text(encoding="utf-8")
    for step in (1, 2):
        _write_safetensors(tmp_path / "run" / f"checkpoint-{step}" / "model.safetensors")
    assert _run("compress", "run", "--recursive", "--delta", "first", cwd=tmp_path).returncode == 0
    numpy_file = pytest.importorskip("safetensors.numpy")
    numpy_file.save_file({"v": np.ones(3, dtype="float32")}, str(tmp_path / "other.safetensors"))
    assert _run("compress", "other.safetensors", cwd=tmp_path).returncode == 0
    delta = str(Path("run") / "checkpoint-2" / "model.safetensors.jbr")
    result = _run("verify", delta, "--base", "other.safetensors.jbr", cwd=tmp_path)
    assert result.returncode == 1
    assert re.fullmatch("jabara: " + _as_pattern(wrong) + "\n", result.stderr), result.stderr
