"""Statements on the guides that no executed block covers."""

from __future__ import annotations

import ast
import re
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from jabara.bench import BenchReport, candidates_for, compare
from jabara.files import compress_file, load_records

DOCS = Path(__file__).resolve().parents[2] / "docs"
ROOT = Path(__file__).resolve().parents[2]
HF = ROOT / "src" / "jabara" / "hf.py"
CONTAINER = ROOT / "src" / "jabara" / "container.py"


def test_trainer_guide_quotes_the_deepspeed_and_fsdp_refusals() -> None:
    # Only a built Trainer reports these, so the guide's messages are checked against the source.
    page = (DOCS / "how-to" / "hugging-face-trainer.md").read_text(encoding="utf-8")
    # The parsed constants, so that a message the source splits over lines counts as one string.
    strings = {n.value for n in ast.walk(ast.parse(HF.read_text(encoding="utf-8"))) if isinstance(n, ast.Constant)}
    quoted = re.findall(r"`(jabara\.hf does not support [^`]+)`", page)
    assert len(quoted) == 4
    for message in quoted:
        assert message in strings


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


def test_compare_guide_runs_one_candidate_per_process_with_the_results_of_one_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # tests/docs/test_pages.py runs the guide's commands; this checks what the guide says of their reports.
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    page = (DOCS / "how-to" / "compare-codecs.md").read_text(encoding="utf-8")
    section = page.split("## Measure each candidate in its own process")[1].split("\n## ")[0]
    commands = re.findall(r"^\$ (jabara bench .+ --candidates (\S+) .+)$", section, re.MULTILINE)
    assert len(commands) == 2
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(DOCS / "_snippets" / "make_checkpoint.py"))
    jabara = str(Path(sys.executable).parent / "jabara")
    names = [name for _, name in commands]
    together = compare(load_records("checkpoint-1000/model.safetensors"), candidates_for(names), threads=1)
    timings = {"encode_seconds", "encode_seconds_all", "decode_seconds", "decode_seconds_all"}
    for command, name in commands:
        argv = [jabara, *command.split()[1:], "--json"]
        alone = BenchReport.model_validate_json(subprocess.run(argv, capture_output=True, check=True).stdout)
        assert {r.candidate for r in alone.rows} == {name}
        assert [r.model_dump(exclude=timings) for r in alone.rows] == [
            r.model_dump(exclude=timings) for r in together.rows if r.candidate == name
        ]
