"""The pinned download and the save steps that both training stages take from `common.checkpoints`."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from jabara_experiments.common.checkpoints import fetch_pinned, save_steps


def test_a_download_gets_its_name_only_when_it_has_the_pinned_hash(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"the bytes")
    target = tmp_path / "raw" / "data.bin"
    with pytest.raises(ValueError, match="differs from the pinned"):
        fetch_pinned(source.as_uri(), target, "0" * 64)
    assert not list(target.parent.iterdir())
    fetch_pinned(source.as_uri(), target, hashlib.sha256(b"the bytes").hexdigest())
    assert [p.name for p in target.parent.iterdir()] == ["data.bin"]
    assert target.read_bytes() == b"the bytes"


def test_saves_are_evenly_spaced_and_must_divide_the_steps() -> None:
    assert save_steps(300, 3) == [100, 200, 300]
    with pytest.raises(ValueError, match=r"steps \(10\) must be a multiple of saves \(3\)"):
        save_steps(10, 3)
