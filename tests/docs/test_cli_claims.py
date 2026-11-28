"""Statements that docs/reference/cli.md makes about export-weights, checked against the command."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from jabara.schemas import WeightsSchema
from jabara.torch import save_state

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
