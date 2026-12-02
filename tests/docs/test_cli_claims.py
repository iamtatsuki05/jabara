"""Statements that docs/reference/cli.md makes about export-weights, checked against the command."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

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
