"""Statements on the guides that no executed block covers."""

from __future__ import annotations

import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[2] / "docs"
HF = Path(__file__).resolve().parents[2] / "src" / "jabara" / "hf.py"


def test_trainer_guide_quotes_the_deepspeed_and_fsdp_refusals() -> None:
    # Only a built Trainer reports these, so the guide's messages are checked against the source.
    page = (DOCS / "how-to" / "hugging-face-trainer.md").read_text(encoding="utf-8")
    source = HF.read_text(encoding="utf-8")
    quoted = re.findall(r"`(jabara\.hf does not support [^`]+)`", page)
    assert len(quoted) == 2
    for message in quoted:
        assert f'"{message}"' in source
