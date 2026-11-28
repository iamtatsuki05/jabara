"""Statements on the guides that no executed block covers."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from jabara.files import compress_file

DOCS = Path(__file__).resolve().parents[2] / "docs"
ROOT = Path(__file__).resolve().parents[2]
HF = ROOT / "src" / "jabara" / "hf.py"
CONTAINER = ROOT / "src" / "jabara" / "container.py"


def test_trainer_guide_quotes_the_deepspeed_and_fsdp_refusals() -> None:
    # Only a built Trainer reports these, so the guide's messages are checked against the source.
    page = (DOCS / "how-to" / "hugging-face-trainer.md").read_text(encoding="utf-8")
    source = HF.read_text(encoding="utf-8")
    quoted = re.findall(r"`(jabara\.hf does not support [^`]+)`", page)
    assert len(quoted) == 2
    for message in quoted:
        assert f'"{message}"' in source


def test_export_weights_command_refuses_an_existing_out(tmp_path: Path) -> None:
    # The guide says the command refuses an existing OUT, and quotes the message.
    page = (DOCS / "how-to" / "export-weights.md").read_text(encoding="utf-8")
    quoted = re.search(r"it prints `(jabara: OUT: already exists)` and exits with status 1", page)
    assert quoted
    source = tmp_path / "model.safetensors"
    source.write_bytes(b"\x08\x00\x00\x00\x00\x00\x00\x00{}      ")  # a safetensors file with no tensor
    compress_file(source, keep=True)
    command = [str(Path(sys.executable).parent / "jabara"), "export-weights", str(tmp_path / "model.safetensors.jbr")]
    out = tmp_path / "out.safetensors"
    first = subprocess.run([*command, str(out)], capture_output=True, text=True, check=False)
    second = subprocess.run([*command, str(out)], capture_output=True, text=True, check=False)
    assert first.returncode == 0, first.stderr
    assert second.returncode == 1
    assert second.stderr.strip() == quoted.group(1).replace("OUT", str(out))


def test_delta_guide_quotes_the_missing_base_message() -> None:
    page = (DOCS / "how-to" / "delta-checkpoints.md").read_text(encoding="utf-8")
    quoted = re.search(r"`jabara: <archive>: (tensor '<name>' is a delta and needs its base archive)`", page)
    assert quoted
    assert quoted.group(1).replace("'<name>'", "{name!r}") in CONTAINER.read_text(encoding="utf-8")
