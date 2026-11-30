"""Delta coding of a checkpoint directory against the directory of an earlier checkpoint (`--base DIR`)."""

from __future__ import annotations

import contextlib
import hashlib
import shutil
from pathlib import Path
from typing import Literal

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from jabara.cli import main
from jabara.container import Archive, ArchiveIndex, BaseRef
from jabara.errors import BaseMismatchError, JabaraError, MissingBaseError
from jabara.files import SUFFIX, compress_dir, decompress_dir
from tests.jabara.statecmp import raw_bytes
from tests.jabara.test_torch import stepped

Capture = pytest.CaptureFixture[str]


def digests(directory: Path) -> dict[str, object]:
    """The bytes of every file, and for `optimizer.pt` its state: a restored torch file holds an equal state, not the
    same bytes (pickling is redone)."""
    out: dict[str, object] = {}
    for p in sorted(directory.iterdir()):
        if p.name == "optimizer.pt":
            out[p.name] = raw_state(torch.load(p, weights_only=True))
        else:
            out[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def raw_state(state: object) -> object:
    if isinstance(state, torch.Tensor):
        return (state.dtype, tuple(state.shape), raw_bytes(state))
    if isinstance(state, dict):
        return [(k, raw_state(v)) for k, v in state.items()]
    if isinstance(state, (list, tuple)):
        return [raw_state(v) for v in state]
    return state


def checkpoint(directory: Path, *, step: int, shard: str) -> None:
    """A sharded GPT-2 after `step` small updates, with an `optimizer.pt`, as a Trainer checkpoint holds them."""
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=64, n_positions=16, n_embd=32, n_layer=2, n_head=2))
    g = torch.Generator().manual_seed(step)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1e-3 * step * torch.randn(p.shape, generator=g))
    model.save_pretrained(directory, max_shard_size=shard)
    torch.save(stepped("adamw").state_dict(), directory / "optimizer.pt")


@pytest.fixture
def old(tmp_path: Path) -> Path:
    d = tmp_path / "checkpoint-100"
    checkpoint(d, step=1, shard="40KB")
    compress_dir(d)
    return d


def bases_of(directory: Path) -> dict[str, list[str]]:
    out = {}
    for p in sorted(directory.glob(f"*{SUFFIX}")):
        with Archive.open(p) as archive:
            out[p.name] = [r.name for r in archive.index.base_refs()]
    return out


@pytest.mark.parametrize("shard", ["40KB", "70KB"], ids=["same-shards", "other-shards"])
def test_directory_round_trips_through_the_base_directory(old: Path, tmp_path: Path, shard: str) -> None:
    new = tmp_path / "checkpoint-200"
    checkpoint(new, step=2, shard=shard)
    before = digests(new)
    compress_dir(new, base=old)
    for p in new.glob(f"*{SUFFIX}"):
        with Archive.open(p) as archive:
            refs = archive.index.base_refs()
            assert archive.index.format == (2 if len(refs) > 1 else 1)
            float_codecs = {s.codec for s in archive.stats() if s.meta.dtype == "float32"}
        assert refs  # every file has tensors in the base
        assert float_codecs == {"xor-delta/1"}  # every float tensor found its reference, whatever the shard layout
    old_shards = {f"{s}{SUFFIX}" for s in before if s.startswith("model-")}
    if shard == "40KB":
        assert bases_of(new) == {name: [name] for name in [*sorted(old_shards), f"optimizer.pt{SUFFIX}"]}
    else:
        assert any(len(refs) > 1 for refs in bases_of(new).values())
    assert decompress_dir(new, base=old)
    assert digests(new) == before
    assert all(p.suffix == SUFFIX for p in old.iterdir() if p.name.startswith(("model-", "optimizer")))


def test_a_single_file_takes_a_base_directory_too(old: Path, tmp_path: Path) -> None:
    new = tmp_path / "checkpoint-200"
    checkpoint(new, step=2, shard="70KB")
    before = digests(new)
    main(["compress", str(new / "optimizer.pt"), "--base", str(old)])
    main(["decompress", str(new / f"optimizer.pt{SUFFIX}"), "--base", str(old)])
    assert digests(new) == before


def test_missing_and_wrong_bases_change_nothing(old: Path, tmp_path: Path) -> None:
    new = tmp_path / "checkpoint-200"
    checkpoint(new, step=2, shard="70KB")
    compress_dir(new, base=old)
    wrong = tmp_path / "checkpoint-300"
    checkpoint(wrong, step=3, shard="40KB")
    compress_dir(wrong)
    before = digests(new)
    with pytest.raises(MissingBaseError):
        decompress_dir(new)
    with pytest.raises(BaseMismatchError, match="index crc"):
        decompress_dir(new, base=wrong)
    with pytest.raises(BaseMismatchError, match="index crc"):
        decompress_dir(new, base=old / f"optimizer.pt{SUFFIX}")
    assert digests(new) == before


def test_a_base_directory_missing_one_archive_fails_clearly(old: Path, tmp_path: Path) -> None:
    new = tmp_path / "checkpoint-200"
    checkpoint(new, step=2, shard="70KB")
    compress_dir(new, base=old)
    before = digests(new)
    (old / f"model-00001-of-00004.safetensors{SUFFIX}").unlink()
    with pytest.raises(BaseMismatchError, match="model-00001-of-00004"):
        decompress_dir(new, base=old)
    assert digests(new) == before


@pytest.mark.parametrize(
    ("problem", "error", "message"),
    [
        ("uncompressed", ValueError, "without an archive"),
        ("itself", ValueError, "is the directory being compressed"),
        ("itself-compressed", ValueError, "is the directory being compressed"),
        ("delta", BaseMismatchError, "not among the archives beside it"),
        ("empty", FileNotFoundError, "no \\*\\.jbr archives"),
        ("dangling", FileNotFoundError, "symbolic link to nothing"),
    ],
)
def test_an_unusable_base_directory_is_refused_before_anything_is_written(
    old: Path, tmp_path: Path, problem: str, error: type[Exception], message: str
) -> None:
    new = tmp_path / "checkpoint-200"
    checkpoint(new, step=2, shard="40KB")
    base = tmp_path / "base"
    if problem == "uncompressed":
        shutil.copytree(old, base)
        torch.save(stepped("sgd").state_dict(), base / "optimizer.pt")  # beside its archive: fine
        (base / f"optimizer.pt{SUFFIX}").unlink()  # now without one
    elif problem in ("itself", "itself-compressed"):
        base = new
        if problem == "itself-compressed":  # only archives left, so only the same-directory check can stop it
            compress_dir(new)
    elif problem == "delta":  # delta archives whose own base is not beside them
        base = tmp_path / "elsewhere" / "base"
        checkpoint(base, step=1, shard="40KB")
        compress_dir(base, base=old)
    elif problem == "empty":
        base.mkdir()
    elif problem == "dangling":
        shutil.copytree(old, base)
        (base / f"extra{SUFFIX}").symlink_to(tmp_path / "nowhere.jbr")
    before = digests(new)
    with pytest.raises(error, match=message):
        compress_dir(new, base=base)
    assert digests(new) == before


def test_a_base_archive_that_is_an_output_is_refused_before_any_archive_is_replaced(old: Path, tmp_path: Path) -> None:
    new = tmp_path / "checkpoint-200"
    checkpoint(new, step=2, shard="40KB")
    compress_dir(new, keep=True)  # archives beside every original, as an interrupted save leaves them
    base = tmp_path / "base"
    shutil.copytree(old, base)
    last = new / f"model-00004-of-00004.safetensors{SUFFIX}"
    (base / last.name).unlink()
    (base / last.name).symlink_to(last)
    before = digests(new)
    with pytest.raises(ValueError, match="would replace the base it needs"):
        compress_dir(new, base=base)
    assert digests(new) == before


def test_the_reader_finds_each_reference_whatever_order_the_bases_are_given_in(old: Path, tmp_path: Path) -> None:
    new = tmp_path / "checkpoint-200"
    checkpoint(new, step=2, shard="70KB")
    compress_dir(new, base=old)
    archive = new / f"model-00001-of-00002.safetensors{SUFFIX}"
    with Archive.open(archive) as a:
        names = [r.name for r in a.index.base_refs()]
    assert len(names) > 1
    with contextlib.ExitStack() as stack:
        given = [stack.enter_context(Archive.open(old / n)) for n in reversed(names)]
        with Archive.open(archive, base=given) as a:
            a.verify()


def test_a_failure_part_way_leaves_the_directory_as_it_was(old: Path, tmp_path: Path) -> None:
    new = tmp_path / "checkpoint-200"
    checkpoint(new, step=2, shard="40KB")
    (new / "model-00004-of-00004.safetensors").write_bytes(b"\x08" + bytes(7))  # truncated: fails to parse
    before = digests(new)
    with pytest.raises(JabaraError, match="model-00004-of-00004"):
        compress_dir(new, base=old)
    assert digests(new) == before


def test_command_line_with_a_base_directory(old: Path, tmp_path: Path, capsys: Capture) -> None:
    new = tmp_path / "checkpoint-200"
    checkpoint(new, step=2, shard="70KB")
    before = digests(new)
    main(["compress", str(new), "--base", str(old)])
    archives = sorted(new.glob(f"*{SUFFIX}"))
    assert [ln.split(": ")[0] for ln in capsys.readouterr().out.splitlines()] == [str(p) for p in archives]
    with pytest.raises(SystemExit) as exc:
        main(["verify", str(new)])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert err.startswith("jabara: ")
    assert "needs its base archive" in err
    main(["verify", str(new), "--base", str(old)])
    assert capsys.readouterr().out.splitlines() == [f"ok {p}" for p in archives]
    main(["decompress", str(new), "--base", str(old)])
    capsys.readouterr()
    assert digests(new) == before


def index(fmt: Literal[1, 2], base: BaseRef | list[BaseRef] | None) -> ArchiveIndex:
    return ArchiveIndex(format=fmt, writer="jabara test", tensors=[], skeleton=None, source=None, base=base)


def test_format_1_holds_one_base_and_format_2_a_list_of_several() -> None:
    one = BaseRef(name="a.jbr", index_crc=1)
    two = [one, BaseRef(name="b.jbr", index_crc=2)]
    assert index(1, one).base_refs() == [one]
    assert index(2, two).base_refs() == two
    bad: list[tuple[Literal[1, 2], BaseRef | list[BaseRef] | None]] = [(1, two), (2, one), (2, [one]), (2, None)]
    for fmt, base in bad:
        with pytest.raises(ValueError, match="format"):
            index(fmt, base)
