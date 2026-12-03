"""A parent directory of several checkpoints: `--recursive`, `--dry-run`, and `--delta first`."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from jabara._bases import Scan
from jabara.assign import CodecChoice, UniformAssigner
from jabara.cli import main
from jabara.container import Archive
from jabara.errors import JabaraError
from jabara.files import (
    SUFFIX,
    Mismatch,
    archive_differs,
    checkpoint_dirs,
    compress_dir,
    compress_file,
    open_bases,
)
from tests.jabara.test_directory_base import checkpoint, raw_state
from tests.jabara.test_files import write_safetensors_file

Capture = pytest.CaptureFixture[str]
STEP = ["checkpoint-200", "checkpoint-1000", "checkpoint-30"]
NATURAL = ["checkpoint-30", "checkpoint-200", "checkpoint-1000"]


def make(parent: Path, names: list[str]) -> list[Path]:
    dirs = [parent / n for n in names]
    for i, d in enumerate(dirs, start=1):
        checkpoint(d, step=i, shard="40KB")
    return dirs


def digests(directory: Path) -> dict[str, object]:
    """The files directly in `directory`: bytes, and for `optimizer.pt` its state (pickling is redone on restore)."""
    return {
        p.name: raw_state(torch.load(p, weights_only=True))
        if p.name == "optimizer.pt"
        else hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(directory.iterdir())
        if p.is_file()
    }


def snapshot(root: Path) -> dict[str, str]:
    """The bytes of every regular file under `root`, symbolic links not followed."""
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.is_symlink()
    }


def run(capsys: Capture, *argv: str) -> list[str]:
    capsys.readouterr()
    main(list(argv))
    return capsys.readouterr().out.splitlines()


def fails(capsys: Capture, *argv: str, code: int = 1) -> tuple[list[str], str]:
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        main(list(argv))
    assert exc.value.code == code
    captured = capsys.readouterr()
    return captured.out.splitlines(), captured.err


@pytest.fixture
def mixed(tmp_path: Path) -> Path:
    """A Hugging Face `output_dir`: checkpoints in no name order, the final model beside them, and what is not ours."""
    parent = tmp_path / "run"
    make(parent, STEP)
    checkpoint(parent, step=9, shard="40KB")  # the final model
    checkpoint(parent / ".trash", step=5, shard="40KB")
    (parent / "logs").mkdir()
    (parent / "logs" / "events.txt").write_text("loss\n")
    outside = tmp_path / "elsewhere" / "checkpoint-5"
    checkpoint(outside, step=6, shard="40KB")
    (parent / "link-5").symlink_to(outside, target_is_directory=True)
    return parent


def test_checkpoint_dirs_are_the_checkpoints_in_natural_order_then_the_parent(mixed: Path) -> None:
    assert checkpoint_dirs(mixed) == [mixed / n for n in NATURAL] + [mixed]


def test_a_directory_without_checkpoint_files_has_no_checkpoint_dirs(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.txt").write_text("x")
    assert checkpoint_dirs(tmp_path) == []
    with pytest.raises(FileNotFoundError):
        checkpoint_dirs(tmp_path / "nope")
    with pytest.raises(NotADirectoryError):
        checkpoint_dirs(tmp_path / "a" / "x.txt")


def test_compress_and_decompress_a_parent(mixed: Path, tmp_path: Path, capsys: Capture) -> None:
    untouched = {p: snapshot(p) for p in [mixed / ".trash", mixed / "logs", tmp_path / "elsewhere"]}
    before = {d: digests(d) for d in checkpoint_dirs(mixed)}
    lines = run(capsys, "compress", str(mixed), "--recursive")
    dirs = [mixed / n for n in NATURAL] + [mixed]
    summaries = [ln for ln in lines if re.fullmatch(r".+: \d+ archives, \d+ -> \d+ bytes \(.+\)", ln)]
    assert [ln.split(": ")[0] for ln in summaries] == [str(d) for d in dirs]
    per_file = [ln for ln in lines if ln not in summaries and not ln.startswith("total: ")]
    assert len(per_file) == 5 * 4
    assert all(ln.split(": ")[0].endswith(SUFFIX) for ln in per_file)
    assert re.fullmatch(r"total: 4 checkpoints, 0 skipped, \d+ -> \d+ bytes \(.+\)", lines[-1])
    for d in dirs:
        assert not list(d.glob("*.safetensors"))
        assert not (d / "optimizer.pt").exists()
    assert {p: snapshot(p) for p in untouched} == untouched  # hidden, non-checkpoint, and linked-out directories
    assert (mixed / "link-5").is_symlink()
    assert (mixed / "link-5" / "optimizer.pt").exists()

    restored = run(capsys, "decompress", str(mixed), "--recursive")
    assert re.fullmatch(r"total: 4 checkpoints, 0 skipped, \d+ -> \d+ bytes \(.+\)", restored[-1])
    assert {d: digests(d) for d in dirs} == before
    assert not list(mixed.glob(f"*/*{SUFFIX}"))
    assert not list(mixed.glob(f"*{SUFFIX}"))


def test_a_second_run_skips_everything_and_changes_nothing(mixed: Path, capsys: Capture) -> None:
    compress_dir(mixed / NATURAL[0])  # compressed earlier, by hand
    run(capsys, "compress", str(mixed), "--recursive")
    done = snapshot(mixed)
    lines = run(capsys, "compress", str(mixed), "--recursive")
    assert lines == [
        *(f"{mixed / n}: skipped, already compressed" for n in NATURAL),
        f"{mixed}: skipped, already compressed",
        "total: 4 checkpoints, 4 skipped, 0 -> 0 bytes (empty)",
    ]
    assert snapshot(mixed) == done
    run(capsys, "decompress", str(mixed), "--recursive")
    done = snapshot(mixed)
    lines = run(capsys, "decompress", str(mixed), "--recursive")
    assert lines[0] == f"{mixed / NATURAL[0]}: skipped, already decompressed"
    assert lines[-1] == "total: 4 checkpoints, 4 skipped, 0 -> 0 bytes (empty)"
    assert snapshot(mixed) == done


def test_the_first_failure_stops_there_and_leaves_the_rest_as_it_was(tmp_path: Path, capsys: Capture) -> None:
    dirs = make(tmp_path / "run", [f"checkpoint-{i}" for i in (1, 2, 3, 4)])
    (dirs[2] / "model-00004-of-00004.safetensors").write_bytes(b"\x08" + bytes(7))  # truncated: fails to parse
    before = [snapshot(d) for d in dirs]
    out, err = fails(capsys, "compress", str(tmp_path / "run"), "--recursive")
    assert [ln.split(": ")[0] for ln in out if "archives" in ln] == [str(d) for d in dirs[:2]]
    assert len(err.splitlines()) == 1
    assert err.startswith(f"jabara: {dirs[2]}: ")
    assert err.endswith(
        "; stopped there: 2 checkpoints done or skipped before it, this one and 1 after it left as they were\n"
    )
    assert not list(dirs[2].glob(f"*{SUFFIX}"))
    assert not list(dirs[3].glob(f"*{SUFFIX}"))
    assert snapshot(dirs[2]) == before[2]
    assert snapshot(dirs[3]) == before[3]
    assert all(list(d.glob(f"*{SUFFIX}")) and not list(d.glob("*.safetensors")) for d in dirs[:2])


def test_a_single_directory_prints_what_it_printed_before(tmp_path: Path, capsys: Capture) -> None:
    (d,) = make(tmp_path / "run", ["checkpoint-200"])
    sources = sorted([*d.glob("*.safetensors"), d / "optimizer.pt"])
    lines = run(capsys, "compress", str(d))
    assert [ln.split(": ")[0] for ln in lines] == [f"{p}{SUFFIX}" for p in sources]
    assert all(re.fullmatch(r".+: \d+ -> \d+ bytes \(\d+\.\d% of original\)", ln) for ln in lines)
    assert run(capsys, "decompress", str(d)) == [str(p) for p in sources]


def test_a_parent_without_recursive_is_still_an_error_that_names_the_way(mixed: Path, capsys: Capture) -> None:
    empty = mixed.parent / "empty-parent"
    (empty / "checkpoint-1").mkdir(parents=True)
    (empty / "checkpoint-1" / "optimizer.pt").write_bytes(b"")
    before = snapshot(empty)
    for command in ("compress", "decompress", "ls", "verify"):
        _, err = fails(capsys, command, str(empty))
        assert len(err.splitlines()) == 1
        assert "checkpoint-1" in err
        assert "--recursive" in err
    assert snapshot(empty) == before


def test_dry_run_lists_the_files_and_changes_nothing(mixed: Path, capsys: Capture) -> None:
    before = snapshot(mixed)
    lines = run(capsys, "compress", str(mixed), "--recursive", "--dry-run", "--delta", "first")
    size = sum(
        f.stat().st_size
        for d in checkpoint_dirs(mixed)
        for f in d.iterdir()
        if f.is_file() and (f.suffix == ".safetensors" or f.name == "optimizer.pt")
    )
    assert lines[-1] == f"total: 4 checkpoints, 0 skipped, 20 files, {size} bytes on disk"
    assert sum(ln.startswith(f"{mixed / NATURAL[1]}{os.sep}") and "would compress, " in ln for ln in lines) == 5
    assert f"{mixed / NATURAL[0]}: 5 files," in lines[5]
    assert "delta" not in lines[5]
    assert lines[11].endswith(f", delta against {mixed / NATURAL[0]}")
    assert snapshot(mixed) == before
    single = run(capsys, "compress", str(mixed / NATURAL[0]), "--dry-run")
    assert len(single) == 6
    assert single[-1].startswith("total: 5 files, ")
    assert snapshot(mixed) == before


def test_dry_run_refuses_what_a_real_run_refuses(mixed: Path, capsys: Capture) -> None:
    compress_file(mixed / NATURAL[1] / "optimizer.pt", keep=True)  # a file beside its archive
    before = snapshot(mixed)
    for extra in ([], ["--dry-run"]):
        _, err = fails(capsys, "compress", str(mixed), "--recursive", *extra)
        assert "holds both optimizer.pt and optimizer.pt.jbr" in err
    assert snapshot(mixed) == before


@pytest.fixture
def delta(mixed: Path, capsys: Capture) -> Path:
    run(capsys, "compress", str(mixed), "--recursive", "--delta", "first")
    return mixed


def test_delta_first_codes_every_other_checkpoint_against_the_first(delta: Path, capsys: Capture) -> None:
    crcs = {}
    for p in (delta / NATURAL[0]).glob(f"*{SUFFIX}"):
        with Archive.open(p) as archive:
            assert not archive.index.base_refs()
            crcs[p.name] = archive.index_crc
    for d in [delta / NATURAL[1], delta / NATURAL[2], delta]:
        for p in d.glob(f"*{SUFFIX}"):
            with Archive.open(p) as archive:
                refs = archive.index.base_refs()
            assert refs
            assert all(r.index_crc == crcs[r.name] for r in refs)
    out = run(capsys, "verify", str(delta), "--recursive")
    assert len(out) == 20
    assert all(ln.startswith("ok ") for ln in out)


def test_delta_first_round_trips_byte_identical_and_restores_in_dependency_order(
    tmp_path: Path, capsys: Capture
) -> None:
    dirs = make(tmp_path / "run", ["checkpoint-1", "checkpoint-2", "checkpoint-10"])
    before = [digests(d) for d in dirs]
    run(capsys, "compress", str(tmp_path / "run"), "--recursive", "--delta", "first")
    lines = run(capsys, "decompress", str(tmp_path / "run"), "--recursive")
    summaries = [ln.split(": ")[0] for ln in lines if " archives, " in ln]
    assert summaries == [str(dirs[1]), str(dirs[2]), str(dirs[0])]  # the first checkpoint is the base: last
    assert [digests(d) for d in dirs] == before
    assert not list((tmp_path / "run").glob(f"*/*{SUFFIX}"))


def test_a_missing_base_fails_every_dependant_and_decompress_touches_nothing(delta: Path, capsys: Capture) -> None:
    first = delta / NATURAL[0]
    gone = first / f"model-00001-of-00004.safetensors{SUFFIX}"
    gone.unlink()
    before = snapshot(delta)
    out, err = fails(capsys, "verify", str(delta), "--recursive")
    failed = [ln for ln in out if ln.startswith("FAILED ")]
    pattern = r"FAILED (.+): base model-00001-of-00004\.safetensors\.jbr \(index crc \d+\) is missing or changed"
    assert len(failed) == 3
    assert {re.fullmatch(pattern, ln).group(1) for ln in failed if re.fullmatch(pattern, ln)} == {  # type: ignore[union-attr]
        str(d / f"model-00001-of-00004.safetensors{SUFFIX}") for d in [delta / NATURAL[1], delta / NATURAL[2], delta]
    }
    assert sum(ln.startswith("ok ") for ln in out) == len(out) - 3
    assert err == "jabara: 3 of 19 archives failed\n"
    _, err = fails(capsys, "decompress", str(delta), "--recursive")
    assert "is missing or changed" in err
    assert len(err.splitlines()) == 1
    assert snapshot(delta) == before


def test_decompressing_a_base_is_refused_while_dependants_exist(delta: Path, capsys: Capture) -> None:
    first = delta / NATURAL[0]
    before = snapshot(delta)
    _, err = fails(capsys, "decompress", str(first))
    assert "decompress those first, or pass --keep" in err
    assert "checkpoint-" in err
    _, err = fails(capsys, "decompress", str(first / f"optimizer.pt{SUFFIX}"))
    assert "decompress those first, or pass --keep" in err
    assert snapshot(delta) == before
    run(capsys, "decompress", str(first), "--keep")  # the archives stay, so nothing is orphaned
    assert (first / f"optimizer.pt{SUFFIX}").exists()
    assert (first / "optimizer.pt").exists()
    for d in [delta / NATURAL[1], delta / NATURAL[2], delta]:
        run(capsys, "decompress", str(d), "--base", str(first))
    (first / "optimizer.pt").unlink()
    run(capsys, "decompress", str(first / f"optimizer.pt{SUFFIX}"))  # now no dependant is left


def test_decompressing_a_base_is_allowed_while_a_copy_of_it_remains_in_a_sibling(delta: Path, capsys: Capture) -> None:
    first = delta / NATURAL[0]
    copy = delta / "backup"
    copy.mkdir()
    for p in first.glob(f"*{SUFFIX}"):
        (copy / p.name).write_bytes(p.read_bytes())
    restored = run(capsys, "decompress", str(first))
    assert restored
    assert not list(first.glob(f"*{SUFFIX}"))
    out = run(capsys, "verify", str(delta), "--recursive")  # the dependants now read the copy
    assert out
    assert all(ln.startswith("ok ") for ln in out)


def test_decompressing_a_base_through_a_link_from_elsewhere_is_refused(
    delta: Path, tmp_path: Path, capsys: Capture
) -> None:
    link = tmp_path / "home" / "current"
    link.parent.mkdir()
    link.symlink_to(delta / NATURAL[0], target_is_directory=True)
    before = snapshot(delta)
    _, err = fails(capsys, "decompress", str(link))
    assert "decompress those first, or pass --keep" in err
    _, err = fails(capsys, "decompress", str(link / f"optimizer.pt{SUFFIX}"))
    assert "decompress those first, or pass --keep" in err
    assert snapshot(delta) == before


def test_decompress_recursive_restores_a_parent_whose_own_files_are_deltas(mixed: Path, capsys: Capture) -> None:
    dirs = [mixed / n for n in NATURAL] + [mixed]
    before = [digests(d) for d in dirs]
    run(capsys, "compress", str(mixed), "--recursive", "--delta", "first")
    lines = run(capsys, "decompress", str(mixed), "--recursive")
    summaries = [ln.split(": ")[0] for ln in lines if " archives, " in ln]
    assert summaries[-1] == str(dirs[0])  # the base of every other one goes last
    assert [digests(d) for d in dirs] == before
    assert not [p for d in dirs for p in d.glob(f"*{SUFFIX}")]


def test_python_does_not_replace_an_archive_that_is_a_base(delta: Path) -> None:
    first = delta / NATURAL[0]
    shard = first / "model-00001-of-00004.safetensors"
    shard.write_bytes(b"not a checkpoint")
    before = (first / f"{shard.name}{SUFFIX}").read_bytes()
    with pytest.raises(ValueError, match="is the base of"):
        compress_file(shard, keep=True)
    assert (first / f"{shard.name}{SUFFIX}").read_bytes() == before


def test_a_first_checkpoint_that_holds_a_delta_archive_is_refused(tmp_path: Path, capsys: Capture) -> None:
    parent = tmp_path / "run"
    a, b, c = make(parent, ["checkpoint-1", "checkpoint-2", "checkpoint-3"])
    compress_dir(b)
    compress_dir(a, base=b)  # a holds delta archives against b
    before = snapshot(parent)
    _, err = fails(capsys, "compress", str(parent), "--recursive", "--delta", "first")
    assert "is a delta archive" in err
    assert "must hold full archives" in err
    assert snapshot(parent) == before
    assert c.joinpath("optimizer.pt").exists()


def test_delta_first_on_a_parent_with_the_first_already_compressed(tmp_path: Path, capsys: Capture) -> None:
    parent = tmp_path / "run"
    dirs = make(parent, ["checkpoint-1", "checkpoint-2"])
    before = [digests(d) for d in dirs]
    compress_dir(dirs[0])
    lines = run(capsys, "compress", str(parent), "--recursive", "--delta", "first")
    assert lines[0] == f"{dirs[0]}: skipped, already compressed"
    with Archive.open(dirs[1] / f"optimizer.pt{SUFFIX}") as archive:
        assert archive.index.base_refs()
    run(capsys, "decompress", str(parent), "--recursive")
    assert [digests(d) for d in dirs] == before


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["compress", "x", "--delta", "first"], "--delta needs --recursive"),
        (["compress", "x", "--recursive", "--delta", "first", "--base", "y"], "do not combine it with --base"),
        (["compress", "x", "--recursive", "--delta", "chain"], "must be one of"),
        (["compress", "x", "--recursive", "--base", "y"], "do not combine it with --base"),
        (["decompress", "x", "--recursive", "--base", "y"], "do not combine it with --base"),
        (["verify", "x", "--recursive", "--base", "y"], "do not combine it with --base"),
        (["decompress", "x", "--dry-run"], "unrecognized arguments: --dry-run"),
        (["bench", "x", "--recursive"], "unrecognized arguments: --recursive"),
    ],
)
def test_misused_flags_are_usage_errors(argv: list[str], message: str, capsys: Capture) -> None:
    _, err = fails(capsys, *argv, code=2)
    assert message in err


def test_ls_recursive_keeps_the_json_shape(delta: Path, capsys: Capture) -> None:
    listing = json.loads("\n".join(run(capsys, "ls", str(delta), "--recursive", "--json")))
    assert len(listing) == 20
    assert all(set(item) == {"path", "tensors"} for item in listing)
    assert [item["path"] for item in listing[:5]] == [str(p) for p in sorted((delta / NATURAL[0]).glob(f"*{SUFFIX}"))]
    text = run(capsys, "ls", str(delta), "--recursive")
    assert sum(ln.startswith(str(delta)) for ln in text) == 20


def test_recursive_needs_a_directory(tmp_path: Path, capsys: Capture) -> None:
    f = tmp_path / "x.safetensors"
    f.write_bytes(b"")
    for command in ("compress", "decompress", "ls", "verify"):
        _, err = fails(capsys, command, str(f), "--recursive")
        assert "not a directory" in err


def test_open_bases_takes_several_paths(delta: Path) -> None:
    first = delta / NATURAL[0]
    with open_bases([first / f"optimizer.pt{SUFFIX}", first / f"model-00001-of-00004.safetensors{SUFFIX}"]) as bases:
        assert [Path(b.path).name for b in bases] == [
            f"optimizer.pt{SUFFIX}",
            f"model-00001-of-00004.safetensors{SUFFIX}",
        ]
    with open_bases([]) as bases:
        assert bases == []


def test_the_restore_order_puts_dependants_first_whatever_their_names(tmp_path: Path) -> None:
    parent = tmp_path / "run"
    a, b, c = make(parent, ["a", "b", "c"])
    compress_dir(b)
    compress_dir(a, base=b)
    compress_dir(c, base=b)
    scan = Scan()
    assert scan.restore_order([a, b, c]) == [a, c, b]

    def bases(d: Path) -> list[Path]:
        return [x for y in scan.archives(d) for x in scan.bases(y)]

    assert sorted(bases(a)) == sorted(bases(c))
    assert {p.parent for p in bases(a)} == {b}


def test_recursive_decompress_protects_what_sits_beside_its_own_directory(tmp_path: Path, capsys: Capture) -> None:
    base, other = make(tmp_path, ["base", "other"])
    compress_dir(base)
    compress_dir(other, base=base)
    before = snapshot(tmp_path)
    _, err = fails(capsys, "decompress", str(base), "--recursive")
    assert "decompress those first, or pass --keep" in err
    assert snapshot(tmp_path) == before
    run(capsys, "decompress", str(base), "--recursive", "--keep")
    assert (base / "optimizer.pt").exists()


def test_the_refusal_to_delete_a_base_names_the_dependants_as_the_path_was_given(
    delta: Path, capsys: Capture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(delta)
    _, err = fails(capsys, "decompress", NATURAL[0])
    assert err.startswith(f"jabara: {NATURAL[0]}: checkpoint-")
    assert str(delta) not in err


# --- --keep: a rerun skips what its archives already hold ---

SHARD = "model-00004-of-00004.safetensors"
REFUSED = "and the archive does not give that file back: "
AGAIN = "the file is what was compressed, so remove the archive to compress the file again"
CHANGED = (
    "the archive still holds what was compressed, so delete neither until you have compared them (copy the archive to "
    "an empty directory and run jabara decompress there)"
)
BASE_ADVICE = {
    False: "pass --base with the archives it was written against",
    True: "compress that checkpoint on its own with --base, or put the checkpoint that holds its base back in the parent",
}
DAMAGED_BASE = "the archive cannot be checked until an intact copy of that base is back in its place; delete neither"
NEITHER = "and neither gives the checkpoint back: "
KEEP_BOTH = "delete neither, and get the checkpoint from another copy"
UNCHECKED = (
    "and the archive does not give that file back, nor can the file be compared with what was compressed: ",
    "delete neither until you have checked the file another way: removing the archive would leave it as the only copy",
)
NO_PACKAGE = (
    "and the archive does not give that file back, and the file cannot be examined here: ",
    "install that package and run again; delete neither until then",
)


def keep_run_stopped_at(parent: Path, stop: int, *flags: str, capsys: Capture) -> list[Path]:
    """Three checkpoints compressed with --keep and `flags` until the run stops at checkpoint `stop` (1 to 3), whose
    damaged shard is then put back as it was."""
    dirs = make(parent, [f"checkpoint-{i}" for i in (1, 2, 3)])
    shard = dirs[stop - 1] / SHARD
    good = shard.read_bytes()
    shard.write_bytes(b"\x08" + bytes(7))  # truncated: fails to parse
    _, err = fails(capsys, "compress", str(parent), "--recursive", "--keep", *flags)
    assert err.startswith(f"jabara: {dirs[stop - 1]}: ")
    shard.write_bytes(good)
    return dirs


@pytest.mark.parametrize("flags", [[], ["--parts", "2"]], ids=["one file", "parts"])
def test_a_keep_run_resumes_after_a_stop_and_deletes_nothing(
    tmp_path: Path, capsys: Capture, flags: list[str]
) -> None:
    parent = tmp_path / "run"
    dirs = keep_run_stopped_at(parent, 2, *flags, capsys=capsys)
    before = snapshot(parent)
    capsys.readouterr()
    main(["compress", str(parent), "--recursive", "--keep", *flags])
    out, err = capsys.readouterr()
    lines = out.splitlines()
    assert err == ""
    assert lines[0] == f"{dirs[0]}: skipped, already compressed"
    assert [ln.split(": ")[0] for ln in lines if re.fullmatch(r".+: \d+ archives, .+", ln)] == [
        str(d) for d in dirs[1:]
    ]
    assert re.fullmatch(r"total: 3 checkpoints, 1 skipped, \d+ -> \d+ bytes \(.+\)", lines[-1])
    after = snapshot(parent)
    # Nothing deleted, and checkpoint-1, archives included, is as it was: skipped, not written again.
    assert {k: after[k] for k in before} == before
    assert all(f"{SUFFIX}" in k for k in set(after) - set(before))
    assert all((d / f"{SHARD}{SUFFIX}").exists() and (d / SHARD).exists() for d in dirs)
    assert all(ln.startswith("ok ") for ln in run(capsys, "verify", str(parent), "--recursive"))
    # Once done, a rerun and a dry run skip every checkpoint and change nothing.
    for extra in ([], ["--dry-run"]):
        lines = run(capsys, "compress", str(parent), "--recursive", "--keep", *flags, *extra)
        assert lines[:3] == [f"{d}: skipped, already compressed" for d in dirs]
        assert lines[3].startswith("total: 3 checkpoints, 3 skipped, ")
        assert snapshot(parent) == after


@pytest.mark.parametrize("mode", ["first", "previous"])
def test_a_keep_rerun_codes_the_next_checkpoint_against_the_skipped_one(
    tmp_path: Path, capsys: Capture, mode: str
) -> None:
    parent = tmp_path / "run"
    dirs = keep_run_stopped_at(parent, 3, "--delta", mode, capsys=capsys)
    lines = run(capsys, "compress", str(parent), "--recursive", "--keep", "--delta", mode)
    assert lines[:2] == [f"{d}: skipped, already compressed" for d in dirs[:2]]
    base = dirs[0] if mode == "first" else dirs[1]
    crcs = {}
    for p in base.glob(f"*{SUFFIX}"):
        with Archive.open(p) as archive:
            crcs[p.name] = archive.index_crc
    for p in dirs[2].glob(f"*{SUFFIX}"):
        with Archive.open(p) as archive:
            refs = archive.index.base_refs()
        assert refs
        assert all(r.index_crc == crcs[r.name] for r in refs)
    assert all(ln.startswith("ok ") for ln in run(capsys, "verify", str(parent), "--recursive"))


@pytest.mark.parametrize("dry_run", [False, True], ids=["compress", "--dry-run"])
@pytest.mark.parametrize("change", ["tensor", "header"])
def test_a_keep_rerun_refuses_a_file_that_its_archive_does_not_hold(
    tmp_path: Path, capsys: Capture, change: str, dry_run: bool
) -> None:
    parent = tmp_path / "run"
    (first, later) = make(parent, ["checkpoint-1", "checkpoint-2"])
    compress_dir(first, keep=True)
    shard = first / SHARD
    tensors = load_file(shard)
    metadata = {"format": "pt"}
    if change == "tensor":
        name = min(tensors)
        tensors[name] = tensors[name] + 1
    else:
        metadata["note"] = "changed"
    save_file(tensors, shard, metadata=metadata)
    before = snapshot(parent)
    flags = ["--dry-run"] if dry_run else []
    _, err = fails(capsys, "compress", str(parent), "--recursive", "--keep", *flags)
    assert re.fullmatch(
        re.escape(f"jabara: {first}: holds both {SHARD} and {SHARD}{SUFFIX}, and {SHARD} is not what was compressed: ")
        + r"the archive restores \d+ bytes with CRC-32 [0-9a-f]{8}, not the \d+ bytes with CRC-32 [0-9a-f]{8} of the file"
        + re.escape(f"; {CHANGED}\n"),
        err,
    )
    assert snapshot(parent) == before
    assert not list(later.glob(f"*{SUFFIX}"))


def test_a_keep_rerun_of_one_directory_or_one_file(tmp_path: Path, capsys: Capture) -> None:
    (d,) = make(tmp_path / "run", ["checkpoint-1"])
    sources = sorted([*d.glob("*.safetensors"), d / "optimizer.pt"])
    run(capsys, "compress", str(d / SHARD), "--keep")
    held = snapshot(d)[f"{SHARD}{SUFFIX}"]
    # One file is done, the others not: only the others are compressed, and nothing is deleted.
    lines = run(capsys, "compress", str(d), "--keep")
    assert [ln.split(": ")[0] for ln in lines] == [f"{p}{SUFFIX}" for p in sources if p.name != SHARD]
    assert all(p.exists() for p in sources)
    assert snapshot(d)[f"{SHARD}{SUFFIX}"] == held
    done = snapshot(d)
    for extra in ([], ["--dry-run"]):
        assert run(capsys, "compress", str(d), "--keep", *extra) == [f"{d}: skipped, already compressed"]
        assert run(capsys, "compress", str(d / SHARD), "--keep", *extra) == [
            f"{d / SHARD}: skipped, already compressed"
        ]
    assert snapshot(d) == done
    # Without --keep, a file beside its archive is refused as before.
    _, err = fails(capsys, "compress", str(d))
    assert err.startswith(f"jabara: {d}: holds both ")
    first = min(d.glob("*.safetensors"))
    assert err.endswith(
        f"; to see which to keep, run jabara compress --dry-run --keep {first}, with --base for a delta archive\n"
    )


def test_a_keep_rerun_leaves_linked_files_alone(tmp_path: Path, capsys: Capture) -> None:
    parent = tmp_path / "run"
    (d,) = make(parent, ["checkpoint-1"])
    (tmp_path / "blobs").mkdir()
    blob = (d / SHARD).rename(tmp_path / "blobs" / SHARD)
    (d / SHARD).symlink_to(blob)
    message = f"jabara: {d / SHARD}: is a symbolic link; left alone\n"
    run(capsys, "compress", str(parent), "--recursive", "--keep")
    done = snapshot(tmp_path)
    capsys.readouterr()
    main(["compress", str(parent), "--recursive", "--keep"])
    out, err = capsys.readouterr()
    assert out.splitlines()[0] == f"{d}: skipped, already compressed"
    assert err == message
    assert (d / SHARD).is_symlink()
    assert not (d / f"{SHARD}{SUFFIX}").exists()
    assert snapshot(tmp_path) == done


def refused(capsys: Capture, root: Path, pair: Path, *argv: str, middle: str = REFUSED, advice: str = AGAIN) -> str:
    """Run a compress --keep that must refuse the file `pair` beside its archive, with `middle` and `advice`, and
    change nothing under `root`; return what the refusal says is wrong."""
    before = snapshot(root)
    out, err = fails(capsys, "compress", *argv, "--keep")
    assert out == []
    prefix = f"jabara: {pair.parent}: holds both {pair.name} and {pair.name}{SUFFIX}, {middle}"
    assert err.startswith(prefix), err
    assert err.endswith(f"; {advice}\n"), err
    assert snapshot(root) == before
    return err[len(prefix) : -len(f"; {advice}\n")]


def chunk_at(archive: Path) -> int:
    """The offset in the file of the first stored byte of the archive's largest chunk."""
    with Archive.open(archive) as a:
        return max((c for t in a.index.tensors for c in t.chunks), key=lambda c: c.length).offset


@pytest.mark.parametrize("damage", ["flipped byte", "zeroed payload", "flipped part"])
@pytest.mark.parametrize("recursive", [False, True], ids=["directory", "--recursive"])
def test_a_keep_rerun_refuses_an_archive_that_does_not_give_the_file_back(
    tmp_path: Path, capsys: Capture, damage: str, recursive: bool
) -> None:
    parent = tmp_path / "run"
    (d,) = make(parent, ["checkpoint-1"])
    flags = ["--parts", "2"] if damage == "flipped part" else []
    run(capsys, "compress", str(d), "--keep", *flags)
    archive = d / f"{SHARD}{SUFFIX}"
    raw = bytearray(archive.read_bytes())
    if damage == "flipped byte":
        raw[chunk_at(archive) + 1] ^= 0x01
        archive.write_bytes(raw)
    elif damage == "zeroed payload":
        start = chunk_at(archive)
        raw[start : start + 1000] = bytes(1000)
        archive.write_bytes(raw)
    else:
        part = archive.with_name(archive.name + ".002")
        second = bytearray(part.read_bytes())
        second[60] ^= 0x01
        part.write_bytes(second)
    target = [str(parent), "--recursive"] if recursive else [str(d)]
    for extra in ([], ["--dry-run"]):
        refused(capsys, parent, d / SHARD, *target, *flags, *extra)
    # The advice is safe: without the damaged archive, the rerun compresses the original, which stayed.
    _parts_of(archive)
    run(capsys, "compress", *target, "--keep", *flags)
    assert all(ln.startswith("ok ") for ln in run(capsys, "verify", str(d)))


def _parts_of(archive: Path) -> None:
    for p in [archive, *archive.parent.glob(f"{archive.name}.0*")]:
        p.unlink()


def change_tensor_bytes(path: Path) -> None:
    """Change one byte of the first tensor's data, leaving the file's structure as it was."""
    raw = bytearray(path.read_bytes())
    if path.suffix == ".safetensors":
        at = 8 + int.from_bytes(raw[:8], "little") + 4
    else:  # a torch zip file, whose members are stored as they are
        with zipfile.ZipFile(path) as z:
            member = next(i for i in z.infolist() if "/data/" in i.filename and i.file_size > 8)
        at = member.header_offset + 30 + len(member.filename.encode()) + len(member.extra) + 4
    raw[at] ^= 0x55
    path.write_bytes(raw)


@pytest.mark.parametrize("change", ["truncated", "empty", "tensor bytes", "a byte appended"])
@pytest.mark.parametrize("name", [SHARD, "optimizer.pt"])
@pytest.mark.parametrize("recursive", [False, True], ids=["directory", "--recursive"])
def test_a_keep_rerun_deletes_neither_when_the_file_is_damaged_too(
    tmp_path: Path, capsys: Capture, change: str, name: str, recursive: bool
) -> None:
    # A crash during a save can leave the original cut short or empty, and the archive beside it can be damaged too:
    # removing the archive, as for a damaged archive beside a good file, would leave a broken file as the only copy.
    parent = tmp_path / "run"
    (d,) = make(parent, ["checkpoint-1"])
    run(capsys, "compress", str(d), "--keep")
    original, archive = d / name, d / f"{name}{SUFFIX}"
    raw = bytearray(archive.read_bytes())
    raw[chunk_at(archive) + 1] ^= 0x01
    archive.write_bytes(raw)
    if change == "tensor bytes":
        change_tensor_bytes(original)  # the file still reads as its format, but is not what was compressed
    elif change == "a byte appended":
        original.write_bytes(original.read_bytes() + b"\0")  # its tensors are as they were, its bytes outside them not
    else:
        original.write_bytes(original.read_bytes()[: original.stat().st_size // 2] if change == "truncated" else b"")
    target = [str(parent), "--recursive"] if recursive else [str(d)]
    for extra in ([], ["--dry-run"]):
        why = refused(capsys, tmp_path, original, *target, *extra, middle=NEITHER, advice=KEEP_BOTH)
        file_why = re.escape(f"{original}") + {
            ("tensor bytes", SHARD): r" is not what was compressed: tensor '.+' differs",
            ("a byte appended", "optimizer.pt"): r" is not what was compressed: it differs outside its tensors",
        }.get((change, name), ".+")
        assert re.fullmatch(re.escape(f"{archive}: tensor ") + r".+, and " + file_why, why), why
    assert archive_differs(original, archive) == Mismatch(side="both", reason=why)
    # Deleting neither keeps what can still be read: the archive gives back every tensor but the damaged one.
    with Archive.open(archive) as a:
        readable = 0
        for t in a.names():
            try:
                a.read(t)
            except JabaraError:
                continue
            readable += 1
        assert 0 < readable < len(a.names())


def damage_chunk(archive: Path) -> None:
    raw = bytearray(archive.read_bytes())
    raw[chunk_at(archive) + 1] ^= 0x01
    archive.write_bytes(raw)


@pytest.mark.parametrize(
    "case", ["a damaged index", "a lossy archive", "a file Jabara does not take", "a torch file read without torch"]
)
def test_a_keep_rerun_deletes_neither_when_the_file_cannot_be_compared(
    tmp_path: Path, capsys: Capture, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    # The file reads as its format (or is refused for what it is, not for damage), but nothing tells whether it is what
    # was compressed: it is not called the good copy, and nothing is to be deleted until it has been checked.
    (d,) = make(tmp_path / "run", ["checkpoint-1"])
    original, archive = d / SHARD, d / f"{SHARD}{SUFFIX}"
    if case == "a lossy archive":
        compress_file(
            original, keep=True, assign=UniformAssigner(CodecChoice(codec_id="quant8-linear/1")), allow_lossy=True
        )
    else:
        run(capsys, "compress", str(original), "--keep")
    if case == "a damaged index":
        raw = bytearray(archive.read_bytes())
        raw[len(raw) - 60] ^= 0x01
        archive.write_bytes(raw)
    elif case == "a torch file read without torch":
        # Without torch, the format names the storages of an intact file otherwise than the archive records them.
        original, archive = d / "optimizer.pt", d / f"optimizer.pt{SUFFIX}"
        run(capsys, "compress", str(original), "--keep")
        damage_chunk(archive)
        monkeypatch.setitem(sys.modules, "torch", None)
    elif case == "a file Jabara does not take":
        # np.savez_compressed: compress refuses it for what it is, so the archive beside it is not of this file.
        damage_chunk(archive)
        original = d / "w.npz"
        np.savez_compressed(original, a=np.zeros(10))
        archive = Path(shutil.copyfile(archive, d / f"w.npz{SUFFIX}"))
    why = refused(capsys, tmp_path, original, str(original), middle=UNCHECKED[0], advice=UNCHECKED[1])
    expected = {
        "a damaged index": re.escape(
            f"{archive}: index checksum mismatch, and without its index {original} cannot be compared with what was "
            "compressed"
        ),
        "a lossy archive": r"tensor '.+' is stored lossy, so the archive cannot give the file back, and "
        + re.escape(f"{original} cannot be compared with a lossy archive"),
        "a file Jabara does not take": re.escape(f"{archive}: tensor ")
        + r".+, and "
        + re.escape(f"{original}: ")
        + r".*np\.savez_compressed deflates its members.*",
        "a torch file read without torch": re.escape(f"{archive}: tensor ")
        + r".+, and "
        + re.escape(
            f"{original} is taken apart into other tensors than the archive records, so it cannot be compared"
        ),
    }[case]
    assert re.fullmatch(expected, why), why
    assert archive_differs(original, archive) == Mismatch(side="unchecked", reason=why)


def test_a_keep_rerun_says_which_package_is_missing_to_examine_the_file(
    tmp_path: Path, capsys: Capture, monkeypatch: pytest.MonkeyPatch
) -> None:
    (d,) = make(tmp_path / "run", ["checkpoint-1"])
    run(capsys, "compress", str(d / SHARD), "--keep")
    archive = d / f"{SHARD}{SUFFIX}"
    damage_chunk(archive)
    h5 = d / "model.weights.h5"
    h5.write_bytes(b"not read without h5py")
    archive = archive.rename(d / f"{h5.name}{SUFFIX}")
    monkeypatch.setitem(sys.modules, "h5py", None)  # as when the hdf5 extra is not installed
    why = refused(capsys, tmp_path, h5, str(h5), middle=NO_PACKAGE[0], advice=NO_PACKAGE[1])
    assert re.fullmatch(
        re.escape(f"{archive}: tensor ")
        + r".+"
        + re.escape(f", and {h5}: reading an HDF5 file needs h5py: pip install 'jabara[hdf5]'"),
        why,
    ), why


@pytest.mark.parametrize("given", ["its own later part", "a later part of another archive", "a renamed later part"])
def test_a_keep_rerun_names_a_later_part_given_as_the_base(tmp_path: Path, capsys: Capture, given: str) -> None:
    first, later, other = make(tmp_path / "run", ["checkpoint-1", "checkpoint-2", "checkpoint-3"])
    run(capsys, "compress", str(first), "--keep", "--parts", "2")
    base = first / f"{SHARD}{SUFFIX}"
    run(capsys, "compress", str(later), "--keep", "--base", str(base))
    part = base.with_name(f"{base.name}.002")
    if given == "a later part of another archive":
        # Beside it is a first part of the same name, but of another archive: it is not the one to name.
        run(capsys, "compress", str(other), "--keep", "--parts", "2")
        shutil.copyfile(other / f"{SHARD}{SUFFIX}.002", tmp_path / part.name)
        shutil.copyfile(other / f"{SHARD}{SUFFIX}", tmp_path / base.name)
        part = tmp_path / part.name
    elif given == "a renamed later part":
        part = Path(shutil.copyfile(part, tmp_path / "lone.bin"))
    pair = later / SHARD  # its archive is written against the base
    why = refused(capsys, tmp_path, pair, str(pair), "--base", str(part), middle=NO_BASE[0], advice=NO_BASE[1])
    own = given == "its own later part"
    which = f"{base.name} beside it, the base this archive was written against" if own else "the .jbr file"
    assert why == f"{part} is part 2 of 2 of a split archive, and a split base is given by its first part, {which}"
    # Following the advice: with the first part as the base, the archives give the files back and the rerun skips.
    assert run(capsys, "compress", str(later), "--keep", "--base", str(base)) == [
        f"{later}: skipped, already compressed"
    ]


@pytest.mark.parametrize("change", ["truncated", "empty"])
def test_a_keep_rerun_says_a_changed_file_is_not_what_its_intact_archive_holds(
    tmp_path: Path, capsys: Capture, change: str
) -> None:
    # A crash during a save can leave the original cut short or empty: the archive is then the good copy.
    (d,) = make(tmp_path / "run", ["checkpoint-1"])
    run(capsys, "compress", str(d), "--keep")
    shard = d / SHARD
    shard.write_bytes(shard.read_bytes()[: shard.stat().st_size // 2] if change == "truncated" else b"")
    size = shard.stat().st_size
    for extra in ([], ["--dry-run"]):
        why = refused(
            capsys, tmp_path, shard, str(d), *extra, middle=f"and {SHARD} is not what was compressed: ", advice=CHANGED
        )
        assert re.fullmatch(
            rf"the archive restores \d+ bytes with CRC-32 [0-9a-f]{{8}}, not the {size} bytes with CRC-32 "
            r"[0-9a-f]{8} of the file",
            why,
        )
    # Nothing was deleted, and the archive still restores.
    assert (d / f"{SHARD}{SUFFIX}").exists()
    assert all(ln.startswith("ok ") for ln in run(capsys, "verify", str(d)))


NO_BASE = ("and the archive cannot be checked without its base: ", BASE_ADVICE[False])
BASE_DAMAGED = ("and its base is damaged: ", DAMAGED_BASE)


@pytest.mark.parametrize(
    "given",
    [
        "no base",
        "a damaged chunk in the base",
        "a damaged index in the base",
        "a file that is not an archive",
        "a checkpoint file as the base",
    ],
)
def test_a_keep_rerun_blames_the_base_not_the_archive(tmp_path: Path, capsys: Capture, given: str) -> None:
    first, later = make(tmp_path / "run", ["checkpoint-1", "checkpoint-2"])
    run(capsys, "compress", str(first), "--keep")
    run(capsys, "compress", str(later), "--keep", "--base", str(first))
    pair = later / min(p.name for p in later.glob("*.safetensors"))
    base = first / f"{pair.name}{SUFFIX}"
    good = base.read_bytes()
    raw = bytearray(good)
    junk = tmp_path / "junk.jbr"
    junk.write_bytes(b"junk\n")
    flags, (middle, advice), says = {
        "no base": ([], NO_BASE, "is missing or changed"),
        "a damaged chunk in the base": (["--base", str(first)], BASE_DAMAGED, f"{base}: tensor "),
        "a damaged index in the base": (["--base", str(first)], BASE_DAMAGED, f"{base}: index checksum mismatch"),
        "a file that is not an archive": (["--base", str(junk)], NO_BASE, str(junk)),
        "a checkpoint file as the base": (["--base", str(first / pair.name)], NO_BASE, "not a Jabara archive"),
    }[given]
    if given == "a damaged chunk in the base":
        raw[chunk_at(base) + 1] ^= 0x01
    elif given == "a damaged index in the base":
        raw[len(raw) - 60] ^= 0x01
    base.write_bytes(raw)
    why = refused(capsys, tmp_path, pair, str(later), *flags, middle=middle, advice=advice)
    assert says in why, why
    # With an intact base, the archive gives the file back and the rerun skips it.
    base.write_bytes(good)
    assert run(capsys, "compress", str(later), "--keep", "--base", str(first)) == [
        f"{later}: skipped, already compressed"
    ]


def test_a_keep_rerun_blames_a_damaged_archive_that_has_no_base_even_beside_a_damaged_base(
    tmp_path: Path, capsys: Capture
) -> None:
    first, later = make(tmp_path / "run", ["checkpoint-1", "checkpoint-2"])
    run(capsys, "compress", str(first), "--keep")
    run(capsys, "compress", str(later), "--keep")  # not a delta: it records no base
    for d in (first, later):
        archive = d / f"{SHARD}{SUFFIX}"
        raw = bytearray(archive.read_bytes())
        raw[chunk_at(archive) + 1] ^= 0x01
        archive.write_bytes(raw)
    why = refused(capsys, tmp_path, later / SHARD, str(later), "--base", str(first))
    assert why.startswith(f"{later / SHARD}{SUFFIX}: tensor "), why


@pytest.mark.parametrize("damage", ["chunk", "index"])
def test_a_keep_rerun_names_the_damaged_base_among_the_checkpoints_of_a_parent(
    tmp_path: Path, capsys: Capture, damage: str
) -> None:
    parent = tmp_path / "run"
    first, later = make(parent, ["checkpoint-1", "checkpoint-2"])
    run(capsys, "compress", str(parent), "--recursive", "--keep", "--delta", "previous")
    for f in first.glob("*.safetensors"):
        f.unlink()  # checkpoint-1 holds only its archives, so the rerun checks checkpoint-2 alone
    base = first / f"{SHARD}{SUFFIX}"
    raw = bytearray(base.read_bytes())
    raw[chunk_at(base) + 1 if damage == "chunk" else len(raw) - 60] ^= 0x01
    base.write_bytes(raw)
    why = refused(
        capsys, tmp_path, later / SHARD, str(parent), "--recursive", middle=BASE_DAMAGED[0], advice=BASE_DAMAGED[1]
    )
    assert why.startswith(f"{base}: tensor ") if damage == "chunk" else why == f"{base}: index checksum mismatch", why


@pytest.mark.parametrize("recursive", [False, True], ids=["directory", "--recursive"])
def test_a_keep_rerun_refuses_a_delta_archive_without_its_base(
    tmp_path: Path, capsys: Capture, recursive: bool
) -> None:
    dirs = make(tmp_path / "run", ["checkpoint-1", "checkpoint-2"])
    run(capsys, "compress", str(tmp_path / "run"), "--recursive", "--keep", "--delta", "previous")
    lone = tmp_path / "lone" / "checkpoint-2"
    shutil.copytree(dirs[1], lone)  # as when a rotation deletes checkpoint-1
    first = lone / min(p.name for p in lone.glob("*.safetensors"))
    with Archive.open(first.with_name(first.name + SUFFIX)) as archive:
        crcs = {str(r.index_crc) for r in archive.index.base_refs()}
    target = [str(lone.parent), "--recursive"] if recursive else [str(lone)]
    why = refused(
        capsys,
        tmp_path,
        first,
        *target,
        middle="and the archive cannot be checked without its base: ",
        advice=BASE_ADVICE[recursive],
    )
    assert "base" in why
    assert any(crc in why for crc in crcs)


def test_a_keep_rerun_refuses_an_archive_that_is_a_link(tmp_path: Path, capsys: Capture) -> None:
    (d,) = make(tmp_path / "run", ["checkpoint-1"])
    run(capsys, "compress", str(d), "--keep")
    (tmp_path / "elsewhere").mkdir()
    archive = d / f"{SHARD}{SUFFIX}"
    archive.rename(tmp_path / "elsewhere" / archive.name)
    archive.symlink_to(tmp_path / "elsewhere" / archive.name)
    why = refused(capsys, tmp_path, d / SHARD, str(d))
    assert why == "the archive is a symbolic link, which decompress leaves alone"


def test_a_failed_keep_rerun_leaves_every_earlier_archive_in_place(tmp_path: Path, capsys: Capture) -> None:
    (d,) = make(tmp_path / "run", ["checkpoint-1"])
    run(capsys, "compress", str(d), "--keep")
    done = snapshot(d)
    (d / "zz.safetensors").write_bytes(b"\x08" + bytes(7))  # truncated, and compressed last
    _, err = fails(capsys, "compress", str(d), "--keep")
    assert err.startswith(f"jabara: {d / 'zz.safetensors'}: ")
    assert {k: v for k, v in snapshot(d).items() if k != "zz.safetensors"} == done
    assert all(ln.startswith("ok ") for ln in run(capsys, "verify", str(d)))


def test_a_keep_rerun_adds_a_file_to_a_checkpoint_that_is_a_base(tmp_path: Path, capsys: Capture) -> None:
    parent = tmp_path / "run"
    dirs = make(parent, ["checkpoint-1", "checkpoint-2"])
    run(capsys, "compress", str(parent), "--recursive", "--keep", "--delta", "previous")
    done = snapshot(parent)
    write_safetensors_file(dirs[0] / "added.safetensors")
    size = (dirs[0] / "added.safetensors").stat().st_size
    assert run(capsys, "compress", str(parent), "--recursive", "--keep", "--delta", "previous", "--dry-run") == [
        f"{dirs[0] / 'added.safetensors'}: would compress, {size} bytes on disk",
        f"{dirs[0]}: 1 file, {size} bytes on disk",
        f"{dirs[1]}: skipped, already compressed",
        f"total: 2 checkpoints, 1 skipped, 1 file, {size} bytes on disk",
    ]
    lines = run(capsys, "compress", str(parent), "--recursive", "--keep", "--delta", "previous")
    assert lines[0].startswith(f"{dirs[0] / 'added.safetensors.jbr'}: ")
    assert lines[1].startswith(f"{dirs[0]}: 1 archive, ")
    assert lines[2] == f"{dirs[1]}: skipped, already compressed"
    after = snapshot(parent)
    assert {k: after[k] for k in done} == done
    assert all(ln.startswith("ok ") for ln in run(capsys, "verify", str(parent), "--recursive"))
