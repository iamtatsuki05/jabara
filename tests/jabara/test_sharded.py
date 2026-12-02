"""A checkpoint whose weights Hugging Face splits over several safetensors files, as `save_pretrained` writes it."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from jabara.cli import main
from jabara.container import Archive
from jabara.files import compress_dir, decompress_dir, load_records
from tests.jabara.statecmp import assert_same_state

INDEX = "model.safetensors.index.json"


def tiny_model() -> GPT2LMHeadModel:
    torch.manual_seed(0)
    return GPT2LMHeadModel(GPT2Config(vocab_size=64, n_positions=16, n_embd=32, n_layer=2, n_head=2))


def digests(directory: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.iterdir())}


@pytest.fixture
def sharded(tmp_path: Path) -> tuple[Path, list[str]]:
    """A directory written by `save_pretrained` with a small `max_shard_size`, and its shard file names."""
    out = tmp_path / "model"
    tiny_model().save_pretrained(out, max_shard_size="40KB")
    shards = sorted(p.name for p in out.glob("model-*-of-*.safetensors"))
    assert len(shards) >= 2
    assert (out / INDEX).is_file()
    return out, shards


def test_each_shard_is_compressed_and_restored_byte_identical(sharded: tuple[Path, list[str]]) -> None:
    out, shards = sharded
    before = digests(out)
    infos = compress_dir(out)
    assert [Path(i.path).name for i in infos] == [f"{s}.jbr" for s in shards]
    after = digests(out)
    assert sorted(after) == sorted([*(f"{s}.jbr" for s in shards), *(n for n in before if n not in shards)])
    assert {n: after[n] for n in before if n not in shards} == {n: before[n] for n in before if n not in shards}
    for shard in shards:
        with Archive.open(out / f"{shard}.jbr") as archive:
            archive.verify()
    assert decompress_dir(out) == [out / s for s in shards]
    assert digests(out) == before


def test_restored_directory_loads_with_from_pretrained(sharded: tuple[Path, list[str]]) -> None:
    out, _ = sharded
    compress_dir(out)
    decompress_dir(out)
    assert_same_state(GPT2LMHeadModel.from_pretrained(out).state_dict(), tiny_model().state_dict())


def test_load_records_reads_every_shard_of_a_compressed_directory(sharded: tuple[Path, list[str]]) -> None:
    out, shards = sharded
    # Copied out: the records are views of a map of each file, and Windows refuses to delete a file that is mapped.
    want = [(r.meta, bytes(r.data)) for r in load_records(out)]
    compress_dir(out)
    got = load_records(out)
    assert {r.meta.name.split("/")[0] for r in got} == set(shards)
    assert [(r.meta, bytes(r.data)) for r in got] == want


def test_command_line_lists_and_verifies_each_shard(
    sharded: tuple[Path, list[str]], capsys: pytest.CaptureFixture[str]
) -> None:
    out, shards = sharded
    before = digests(out)
    main(["compress", str(out)])
    assert [ln.split(": ")[0] for ln in capsys.readouterr().out.splitlines()] == [
        str(out / f"{s}.jbr") for s in shards
    ]
    main(["ls", str(out)])
    listed = [ln.split(": ")[0] for ln in capsys.readouterr().out.splitlines() if not ln.startswith("  ")]
    assert listed == [str(out / f"{s}.jbr") for s in shards]
    main(["verify", str(out)])
    assert capsys.readouterr().out.splitlines() == [f"ok {out / f'{s}.jbr'}" for s in shards]
    main(["decompress", str(out)])
    assert capsys.readouterr().out.splitlines() == [str(out / s) for s in shards]
    assert digests(out) == before
