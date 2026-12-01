"""The codec fields of an index (`codec`, `params`, `lossless`, `max_abs_err`) are checked when the archive opens."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from jabara.assign import CodecChoice
from jabara.container import Archive, write_archive
from jabara.errors import ArchiveFormatError, UnknownCodecError
from jabara.types import TensorMeta, TensorRecord
from tests.jabara.conftest import Fixed, make_record
from tests.jabara.test_container import rewrite_index
from tests.jabara.test_delta_archive import delta, perturbed

Edit = Callable[[dict[str, Any]], object]


def tensor(index: dict[str, Any]) -> dict[str, Any]:
    entry: dict[str, Any] = index["tensors"][0]
    return entry


def write(path: Path, codec_id: str) -> None:
    data = np.linspace(-1, 1, 64, dtype="<f4").tobytes()
    record = TensorRecord(TensorMeta(name="w", dtype="float32", shape=(64,)), data)
    write_archive(path, [record], assign=Fixed(CodecChoice(codec_id=codec_id)), allow_lossy=True)


EDITS: dict[str, tuple[str, Edit]] = {
    "params of the wrong type": ("zstd/1", lambda i: tensor(i)["params"].update(level="high")),
    "a param the codec does not have": ("zstd/1", lambda i: tensor(i)["params"].update(window=1)),
    "lossless on a lossy codec": ("quant8-linear/1", lambda i: tensor(i).update(lossless=True, max_abs_err=None)),
    "lossy on a lossless codec": ("zstd/1", lambda i: tensor(i).update(lossless=False, max_abs_err=0.0)),
    "no error bound on a lossy codec": ("quant8-linear/1", lambda i: tensor(i).update(max_abs_err=None)),
    "an error bound on a lossless codec": ("zstd/1", lambda i: tensor(i).update(max_abs_err=0.0)),
}


@pytest.mark.parametrize("case", EDITS)
def test_codec_fields_that_contradict_the_codec_are_refused_at_open(tmp_path: Path, case: str) -> None:
    codec_id, edit = EDITS[case]
    path = tmp_path / "a.jbr"
    write(path, codec_id)
    rewrite_index(path, edit)
    with pytest.raises(ArchiveFormatError, match="'w'"):
        Archive.open(path)


def test_a_delta_whose_inner_codec_is_lossy_is_refused_at_open(tmp_path: Path) -> None:
    old = [make_record("w", "float32", (64,), seed=1)]
    write_archive(tmp_path / "base.jbr", old)
    with Archive.open(tmp_path / "base.jbr") as base:
        write_archive(tmp_path / "d.jbr", [perturbed(r, 2) for r in old], assign=delta("xor-delta/1"), base=base)
    rewrite_index(tmp_path / "d.jbr", lambda i: tensor(i)["params"].update(inner="quant8-linear/1"))
    with Archive.open(tmp_path / "base.jbr") as base, pytest.raises(ArchiveFormatError, match="'w'"):
        Archive.open(tmp_path / "d.jbr", base=base)


def test_an_unregistered_codec_still_opens_and_fails_on_read(tmp_path: Path) -> None:
    path = tmp_path / "a.jbr"
    write(path, "zstd/1")
    rewrite_index(path, lambda i: tensor(i).update(codec="ghost/1"))
    with Archive.open(path) as archive:
        assert [s.codec for s in archive.stats()] == ["ghost/1"]
        with pytest.raises(UnknownCodecError, match="ghost/1"):
            archive.read("w")


@pytest.mark.parametrize("codec_id", ["zstd/1", "quant8-linear/1"])
def test_an_index_that_agrees_with_its_codec_opens(tmp_path: Path, codec_id: str) -> None:
    path = tmp_path / "a.jbr"
    write(path, codec_id)
    with Archive.open(path) as archive:
        (stats,) = archive.stats()
        assert stats.lossless is (codec_id == "zstd/1")
        archive.verify()
