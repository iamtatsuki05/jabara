"""Which base archive each entry point finds, across directory layouts: the acceptance test of one base resolver.

A delta archive records its base by file name and index CRC-32, and several entry points find that base, or decide
that a file needs one or may serve as one, each in its own way. This module builds a table of directory layouts from
real archives and runs every entry point that applies on each, recording what a user observes: the bytes restored or
the archive verified, or the exception type, or the command's exit status, with a key phrase of the message. The
outcomes in `EXPECTED` are those of the code as it is; where two entry points answer the same layout differently for
no reason their purposes give, the pair is listed in `KNOWN_DIVERGENCES`. A change that unifies the resolvers
updates both tables, and `test_each_known_divergence_still_differs` fails until it does.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import shutil
import struct
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from jabara.cli import main
from jabara.container import MAX_CHAIN, Archive
from jabara.files import (
    SUFFIX,
    compress_dir,
    compress_file,
    decompress_dir,
    decompress_file,
    export_weights,
    open_bases,
)

NAME = "model.safetensors"
NEW = 999  # the step of a checkpoint that an entry point adds, after every step of a layout
TORCH = "pytorch_model.bin"  # the Trainer's other weights file, which jabara.hf restores too
TENSORS = ("a", "b", "c", "d")
TRAILER = 20  # index length (8 bytes), index CRC-32 (4), end magic (8)


# --- sources and templates -------------------------------------------------------------------------------------------


def write_source(path: Path, step: int, names: tuple[str, ...] = TENSORS) -> None:
    """A safetensors file whose tensors drift a little with `step`, so a later step is a small delta of an earlier."""
    rng = np.random.default_rng(0)
    drift = np.random.default_rng(step).standard_normal(64).astype("<f4") * np.float32(1e-3 * step)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({n: (rng.standard_normal(64).astype("<f4") * np.float32(0.02)) + drift for n in names}, str(path))


def write_torch(path: Path, step: int) -> None:
    """A torch file with the tensors of `write_source`: its archive is written against the base's safetensors
    archive, which holds tensors of the same names, dtypes, and shapes."""
    import torch

    torch.save({n: torch.from_numpy(v.copy()) for n, v in load_file(str(path.with_name(NAME))).items()}, path)


def write_checkpoint(directory: Path, step: int, *, with_torch: bool = True) -> None:
    write_source(directory / NAME, step)
    if with_torch:
        write_torch(directory / TORCH, step)


def run_of(root: Path, steps: list[int], mode: str, *, sources: Path, with_torch: bool = True) -> list[Path]:
    """`root/checkpoint-<step>/` for each step, holding `model.safetensors.jbr` and `pytorch_model.bin.jbr`,
    compressed as `compress --recursive --delta MODE` lays them out; the files each was made from are kept in
    `sources/<step>/`."""
    dirs: list[Path] = []
    for i, step in enumerate(steps):
        d = root / f"checkpoint-{step}"
        write_checkpoint(sources / str(step), step, with_torch=with_torch)
        shutil.copytree(sources / str(step), d)
        base = None if i == 0 else (dirs[0] if mode == "first" else dirs[-1])
        compress_dir(d, base=base)
        dirs.append(d)
    return dirs


@dataclass
class Templates:
    """Runs built once per test process and copied for each case; building a chain of 100 costs seconds."""

    home: Path
    built: dict[str, Path] = field(default_factory=dict)

    def get(self, name: str, build: Callable[[Path], None]) -> Path:
        if name not in self.built:
            build(self.home / name)
            self.built[name] = self.home / name
        return self.built[name]


@pytest.fixture(scope="module")
def templates(tmp_path_factory: pytest.TempPathFactory) -> Templates:
    return Templates(tmp_path_factory.mktemp("templates"))


# --- layouts ---------------------------------------------------------------------------------------------------------


@dataclass
class Layout:
    """A directory tree and what the entry points are pointed at. `roles` names the archives the outcomes speak of."""

    root: Path
    parent: Path  # what --recursive is given
    target: Path  # the delta archive under test
    given: Path | None  # what --base and bases= name; None when a user has nothing to name
    roles: dict[str, Path]
    sources: dict[str, Path]  # role -> the directory of the files that archive's checkpoint was compressed from
    mode: str = "first"

    @property
    def base(self) -> Path | None:
        return self.roles.get("base")


def copy_run(t: Templates, root: Path, mode: str, steps: tuple[int, ...] = (1, 2, 3)) -> Layout:
    def build(home: Path) -> None:
        run_of(home / "run", list(steps), mode, sources=home / "sources")

    shutil.copytree(t.get(f"{mode}-{len(steps)}", build), root, symlinks=True)
    run = root / "run"
    roles = {f"c{s}": run / f"checkpoint-{s}" / f"{NAME}{SUFFIX}" for s in steps}
    roles |= {f"t{s}": run / f"checkpoint-{s}" / f"{TORCH}{SUFFIX}" for s in steps}
    sources = {f"c{s}": root / "sources" / str(s) for s in steps}
    target = roles[f"c{steps[-1]}"]
    base = roles[f"c{steps[0]}"] if mode == "first" else roles[f"c{steps[-2]}"]
    return Layout(root, run, target, base, {**roles, "base": base}, sources, mode)


def flip(path: Path, offset: int) -> None:
    data = bytearray(path.read_bytes())
    data[offset] ^= 0xFF
    path.write_bytes(bytes(data))


def index_span(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    (length,) = struct.unpack("<Q", data[-TRAILER : -TRAILER + 8])
    end = len(data) - TRAILER
    return end - length, end


def damage_data(path: Path) -> None:
    """Flip a byte of the first chunk: the index still opens, and reading that chunk fails its CRC-32."""
    with Archive.open(path) as a:
        offset = a.index.tensors[0].chunks[0].offset
    flip(path, offset + 1)


def damage_index(path: Path) -> None:
    """Flip a byte inside the index: the trailer still records the index CRC-32, which the index no longer has."""
    lo, hi = index_span(path)
    flip(path, (lo + hi) // 2)


def move(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src.rename(dst)
    return dst


def symlink(link: Path, target: Path) -> None:
    """A symbolic link, or a skip where the platform refuses one (Windows without the privilege), naming why."""
    try:
        link.symlink_to(target)
    except OSError as e:
        pytest.skip(f"cannot create a symbolic link here: {e}")


def hardlink(link: Path, target: Path) -> None:
    try:
        os.link(target, link)
    except OSError as e:
        pytest.skip(f"cannot create a hard link here: {e}")


def first(t: Templates, root: Path) -> Layout:
    return copy_run(t, root, "first")


def previous(t: Templates, root: Path) -> Layout:
    return copy_run(t, root, "previous")


def missing(t: Templates, root: Path) -> Layout:
    lay = first(t, root)
    lay.roles.pop("base").unlink()
    lay.given = None
    return lay


def renamed(t: Templates, root: Path) -> Layout:
    lay = first(t, root)
    lay.roles["base"] = lay.given = move(lay.roles["c1"], lay.roles["c1"].with_name(f"renamed.safetensors{SUFFIX}"))
    return lay


def moved_beside(t: Templates, root: Path) -> Layout:
    """The base moved to another directory of the same parent, under its own name."""
    lay = first(t, root)
    lay.roles["base"] = lay.given = move(lay.roles["c1"], lay.parent / "store" / lay.roles["c1"].name)
    return lay


def moved_away(t: Templates, root: Path) -> Layout:
    """The base moved out of the parent."""
    lay = first(t, root)
    lay.roles["base"] = lay.given = move(lay.roles["c1"], root / "elsewhere" / lay.roles["c1"].name)
    return lay


def beside_target(t: Templates, root: Path) -> Layout:
    """The base moved into the delta archive's own directory, under another name."""
    lay = first(t, root)
    lay.roles["base"] = lay.given = move(lay.roles["c1"], lay.target.with_name(f"base.safetensors{SUFFIX}"))
    return lay


def hidden(t: Templates, root: Path) -> Layout:
    """The base moved to a hidden directory of the parent, which the scans skip."""
    lay = first(t, root)
    lay.roles["base"] = lay.given = move(lay.roles["c1"], lay.parent / ".store" / lay.roles["c1"].name)
    return lay


def other_content(t: Templates, root: Path) -> Layout:
    """The base replaced, under its name, by an archive of other content: another index CRC-32."""
    lay = first(t, root)
    base = lay.roles["base"]
    base.unlink()
    write_source(base.with_suffix(""), 7)
    compress_file(base.with_suffix(""))
    return lay


def rewritten(t: Templates, root: Path) -> Layout:
    """The base compressed again from the same file: Jabara writes the same index, so the CRC-32 is the same."""
    lay = first(t, root)
    base = lay.roles["base"]
    base.unlink()
    shutil.copyfile(lay.sources["c1"] / NAME, base.with_suffix(""))
    compress_file(base.with_suffix(""))
    return lay


def damaged_data(t: Templates, root: Path) -> Layout:
    lay = first(t, root)
    damage_data(lay.roles["base"])
    return lay


def damaged_index(t: Templates, root: Path) -> Layout:
    lay = first(t, root)
    damage_index(lay.roles["base"])
    return lay


def truncated(t: Templates, root: Path) -> Layout:
    lay = first(t, root)
    base = lay.roles["base"]
    base.write_bytes(base.read_bytes()[: base.stat().st_size // 2])
    return lay


def split(t: Templates, root: Path) -> Layout:
    """The base split into three parts: `model.safetensors.jbr`, `.002`, `.003`."""
    from jabara.files import split_archive

    lay = first(t, root)
    parts = [Path(p) for p in split_archive(lay.roles["base"], parts=3)]
    lay.roles.update({"part2": parts[1], "part3": parts[2]})
    return lay


def split_part_missing(t: Templates, root: Path) -> Layout:
    lay = split(t, root)
    lay.roles.pop("part2").unlink()
    return lay


def split_part_damaged(t: Templates, root: Path) -> Layout:
    """A byte of chunk data in the second part flipped; its header and the index are intact."""
    lay = split(t, root)
    part2 = lay.roles["part2"]
    flip(part2, part2.stat().st_size - 2)
    return lay


def later_part_given(t: Templates, root: Path) -> Layout:
    """The base split, and its second part named as the base."""
    lay = split(t, root)
    lay.given = lay.roles["part2"]
    return lay


def two_copies(t: Templates, root: Path) -> Layout:
    """A copy of the base, with the same name and CRC-32, in another directory of the parent: both serve."""
    lay = first(t, root)
    copy = lay.parent / "copy" / lay.roles["base"].name
    copy.parent.mkdir()
    shutil.copyfile(lay.roles["base"], copy)
    lay.roles["copy"] = copy
    return lay


def two_copies_original_damaged(t: Templates, root: Path) -> Layout:
    """Two copies with the right CRC-32, the one where the base was written has damaged data: which one is read
    shows in whether the read fails."""
    lay = two_copies(t, root)
    damage_data(lay.roles["base"])
    return lay


def two_copies_copy_damaged(t: Templates, root: Path) -> Layout:
    lay = two_copies(t, root)
    damage_data(lay.roles["copy"])
    return lay


def renamed_copy_original_damaged(t: Templates, root: Path) -> Layout:
    """A copy under another name in another directory, and the base under its own name damaged in its data."""
    lay = first(t, root)
    copy = lay.parent / "copy" / f"renamed.safetensors{SUFFIX}"
    copy.parent.mkdir()
    shutil.copyfile(lay.roles["base"], copy)
    damage_data(lay.roles["base"])
    lay.roles["copy"] = copy
    return lay


def chain_base_missing(t: Templates, root: Path) -> Layout:
    """`--delta previous`: the base is a delta archive whose own base is gone."""
    lay = previous(t, root)
    lay.roles.pop("c1").unlink()
    return lay


def chain_renamed(t: Templates, root: Path) -> Layout:
    """`--delta previous`: the base of the base renamed in its directory."""
    lay = previous(t, root)
    lay.roles["c1"] = move(lay.roles["c1"], lay.roles["c1"].with_name(f"renamed.safetensors{SUFFIX}"))
    return lay


def chain_decoy(t: Templates, root: Path) -> Layout:
    """`--delta previous`: a damaged copy of the base of the base, under another name, in a directory whose name
    sorts first (`run/a-copy`); the intact one is where it was written. Which one is read shows."""
    lay = previous(t, root)
    decoy = lay.parent / "a-copy" / f"renamed.safetensors{SUFFIX}"
    decoy.parent.mkdir()
    shutil.copyfile(lay.roles["c1"], decoy)
    damage_data(decoy)
    lay.roles["decoy"] = decoy
    return lay


def chain_replaced_renamed_copy(t: Templates, root: Path) -> Layout:
    """`--delta previous`: the base of the base replaced under its name by other content, and the original kept
    under another name in another directory of the parent."""
    lay = previous(t, root)
    c1 = lay.roles["c1"]
    lay.roles["copy"] = move(c1, lay.parent / "store" / f"renamed.safetensors{SUFFIX}")
    write_source(c1.with_suffix(""), 7)
    compress_file(c1.with_suffix(""))
    return lay


def chain_unreadable_neighbour(t: Templates, root: Path) -> Layout:
    """`--delta previous` with an unrelated archive that does not open in another directory of the parent."""
    lay = previous(t, root)
    junk = lay.parent / "junk" / f"junk.safetensors{SUFFIX}"
    junk.parent.mkdir()
    shutil.copyfile(lay.roles["c3"], junk)
    junk.write_bytes(junk.read_bytes()[: junk.stat().st_size // 2])
    lay.roles["junk"] = junk
    return lay


def chain_base_in_parent(t: Templates, root: Path) -> Layout:
    """`--delta previous` with the base of the base moved into the parent directory itself."""
    lay = previous(t, root)
    lay.roles["c1"] = move(lay.roles["c1"], lay.parent / lay.roles["c1"].name)
    return lay


def chain_hidden(t: Templates, root: Path) -> Layout:
    """`--delta previous` with the base of the base moved into a hidden directory of the parent."""
    lay = previous(t, root)
    lay.roles["c1"] = move(lay.roles["c1"], lay.parent / ".store" / lay.roles["c1"].name)
    return lay


def linked_delta_beside_base(t: Templates, root: Path) -> Layout:
    """The base moved into the delta's directory, and the delta there is a symbolic link to the archive kept
    outside the parent: `decompress` leaves the link alone, so it must not delete the base the link needs."""
    lay = beside_target(t, root)
    stored = move(lay.target, root / "store" / lay.target.name)
    symlink(lay.target, stored)
    lay.roles["stored"] = stored
    return lay


def symlinked(t: Templates, root: Path) -> Layout:
    """The base is a symbolic link to the archive, which lives outside the parent."""
    lay = first(t, root)
    stored = move(lay.roles["base"], root / "store" / lay.roles["base"].name)
    symlink(lay.roles["base"], stored)
    lay.roles["stored"] = stored
    return lay


def hardlinked(t: Templates, root: Path) -> Layout:
    """The base has a second hard link outside the parent."""
    lay = first(t, root)
    other = root / "store" / lay.roles["base"].name
    other.parent.mkdir()
    hardlink(other, lay.roles["base"])
    lay.roles["stored"] = other
    return lay


def symlinked_dir(t: Templates, root: Path) -> Layout:
    """The base's checkpoint directory is a symbolic link to a directory outside the parent."""
    lay = first(t, root)
    d = lay.roles["base"].parent
    stored = move(d, root / "store" / d.name)
    symlink(d, stored)
    return lay


def nested(t: Templates, root: Path) -> Layout:
    """A run inside a run: `run/nested/checkpoint-*` beside the outer checkpoints, with archives of the same names
    and other content. The delta archive under test is in the nested run; `--recursive` is given the outer run."""
    outer = first(t, root)
    inner = run_of(outer.parent / "nested", [4, 5, 6], "first", sources=root / "sources")
    roles = {**outer.roles, **{f"n{i}": d / f"{NAME}{SUFFIX}" for i, d in enumerate(inner, start=1)}}
    roles["base"] = roles["n1"]
    sources = {**outer.sources, "n3": root / "sources" / "6"}
    return Layout(root, outer.parent, roles["n3"], roles["n1"], roles, sources)


def top_level(t: Templates, root: Path) -> Layout:
    """A Hugging Face `output_dir`: the final model beside the checkpoints, a delta against the first."""
    lay = first(t, root)
    write_checkpoint(root / "sources" / "9", 9)
    for name in (NAME, TORCH):
        shutil.copyfile(root / "sources" / "9" / name, lay.parent / name)
    compress_dir(lay.parent, base=lay.roles["base"].parent)
    lay.roles["final"] = lay.target = lay.parent / f"{NAME}{SUFFIX}"
    lay.sources["final"] = root / "sources" / "9"
    return lay


def file_and_archive(t: Templates, root: Path) -> Layout:
    """The delta archive's checkpoint directory also holds the file it was made from (a `--keep` run)."""
    lay = first(t, root)
    shutil.copyfile(lay.sources["c3"] / NAME, lay.target.with_suffix(""))
    return lay


def base_file_and_archive(t: Templates, root: Path) -> Layout:
    """The base's checkpoint directory also holds the file the base was made from."""
    lay = first(t, root)
    shutil.copyfile(lay.sources["c1"] / NAME, lay.roles["base"].with_suffix(""))
    return lay


def base_decompressed(t: Templates, root: Path) -> Layout:
    """The base restored to the file it was made from, and its archive gone; the base named by its directory."""
    lay = first(t, root)
    base = lay.roles.pop("base")
    shutil.copyfile(lay.sources["c1"] / NAME, base.with_suffix(""))
    base.unlink()
    lay.given = base.parent
    return lay


def given_directory(t: Templates, root: Path) -> Layout:
    """The base named by its directory, as `--delta first` writes against it."""
    lay = first(t, root)
    lay.given = lay.roles["base"].parent
    return lay


def given_wrong(t: Templates, root: Path) -> Layout:
    """The wrong archive named as the base (the second checkpoint), while the right one sits where it was written."""
    lay = first(t, root)
    lay.given = lay.roles["c2"]
    return lay


def given_wrong_directory(t: Templates, root: Path) -> Layout:
    lay = first(t, root)
    lay.given = lay.roles["c2"].parent
    return lay


def given_missing(t: Templates, root: Path) -> Layout:
    """The base named by a path where nothing is."""
    lay = first(t, root)
    lay.given = lay.parent / "checkpoint-0" / lay.roles["base"].name
    return lay


def format2(t: Templates, root: Path) -> Layout:
    """A format 2 archive: the base checkpoint keeps its tensors in two shards, the later one in one file."""

    def build(home: Path) -> None:
        run, sources = home / "run", home / "sources"
        write_source(sources / "1" / "model-00001-of-00002.safetensors", 1, TENSORS[:2])
        write_source(sources / "1" / "model-00002-of-00002.safetensors", 1, TENSORS[2:])
        write_checkpoint(sources / "2", 2)
        shutil.copytree(sources / "1", run / "checkpoint-1")
        shutil.copytree(sources / "2", run / "checkpoint-2")
        compress_dir(run / "checkpoint-1")
        compress_dir(run / "checkpoint-2", base=run / "checkpoint-1")

    shutil.copytree(t.get("format2", build), root)
    run = root / "run"
    shards = sorted((run / "checkpoint-1").glob(f"*{SUFFIX}"))
    roles = {"base": shards[0], "base2": shards[1], "c2": run / "checkpoint-2" / f"{NAME}{SUFFIX}"}
    return Layout(root, run, roles["c2"], run / "checkpoint-1", roles, {"c2": root / "sources" / "2"})


def format2_one_missing(t: Templates, root: Path) -> Layout:
    lay = format2(t, root)
    lay.roles.pop("base2").unlink()
    return lay


def format2_bases_beside(t: Templates, root: Path) -> Layout:
    """A format 2 archive with both its bases moved into its own directory, under their own names."""
    lay = format2(t, root)
    for role in ("base", "base2"):
        lay.roles[role] = move(lay.roles[role], lay.target.with_name(lay.roles[role].name))
    lay.given = lay.target.parent
    return lay


def chain_of(t: Templates, root: Path, behind: int) -> Layout:
    """`--delta previous` with `behind` archives behind the last one (at most `MAX_CHAIN + 1`); the chain is written
    past `MAX_CHAIN` as an older version could, with the limit lifted while writing."""

    def build(home: Path) -> None:
        run, sources = home / "run", home / "sources"
        previous: list[Archive] = []
        with pytest.MonkeyPatch.context() as m, contextlib.ExitStack() as opened:
            m.setattr("jabara.container.MAX_CHAIN", 10**6)
            m.setattr("jabara.files.MAX_CHAIN", 10**6)
            # For speed only: each link gets its base open, instead of opening the whole chain behind it again.
            # Without this the same archives are written, in seconds more.
            m.setattr(
                "jabara.files.open_bases", lambda base, **_: contextlib.nullcontext(previous[-1:]), raising=False
            )
            for step in range(MAX_CHAIN + 2):
                write_checkpoint(sources / str(step), step, with_torch=False)
                shutil.copytree(sources / str(step), run / f"checkpoint-{step}")
                src = run / f"checkpoint-{step}" / NAME
                compress_file(src, base=run / f"checkpoint-{step - 1}" if step else None)
                previous.append(opened.enter_context(Archive.open(f"{src}{SUFFIX}", base=previous[-1:])))

    shutil.copytree(t.get("chain", build), root)
    run = root / "run"
    for step in range(behind + 1, MAX_CHAIN + 2):
        shutil.rmtree(run / f"checkpoint-{step}")
    roles = {"c0": run / "checkpoint-0" / f"{NAME}{SUFFIX}", "c1": run / "checkpoint-1" / f"{NAME}{SUFFIX}"}
    roles["base"] = run / f"checkpoint-{behind - 1}" / f"{NAME}{SUFFIX}"
    roles["last"] = run / f"checkpoint-{behind}" / f"{NAME}{SUFFIX}"
    sources = {"last": root / "sources" / str(behind)}
    return Layout(root, run, roles["last"], roles["base"], roles, sources, "previous")


def chain_at_limit(t: Templates, root: Path) -> Layout:
    return chain_of(t, root, MAX_CHAIN)


def chain_beyond_limit(t: Templates, root: Path) -> Layout:
    return chain_of(t, root, MAX_CHAIN + 1)


LAYOUTS: dict[str, Callable[[Templates, Path], Layout]] = {
    f.__name__.replace("_", "-"): f
    for f in (
        first,
        previous,
        missing,
        renamed,
        moved_beside,
        moved_away,
        beside_target,
        hidden,
        other_content,
        rewritten,
        damaged_data,
        damaged_index,
        truncated,
        split,
        split_part_missing,
        split_part_damaged,
        later_part_given,
        two_copies,
        two_copies_original_damaged,
        two_copies_copy_damaged,
        renamed_copy_original_damaged,
        chain_base_missing,
        chain_renamed,
        chain_decoy,
        chain_replaced_renamed_copy,
        chain_unreadable_neighbour,
        chain_base_in_parent,
        chain_hidden,
        linked_delta_beside_base,
        symlinked,
        hardlinked,
        symlinked_dir,
        nested,
        top_level,
        file_and_archive,
        base_file_and_archive,
        base_decompressed,
        given_directory,
        given_wrong,
        given_wrong_directory,
        given_missing,
        format2,
        format2_one_missing,
        format2_bases_beside,
        chain_at_limit,
        chain_beyond_limit,
    )
}


# --- outcomes --------------------------------------------------------------------------------------------------------

#: Phrases that say in which situation a command refused: an outcome quotes each one its message contains.
CONTEXTS = (
    "holds both",
    "cannot be checked without its base",
    "its base is damaged",
    "nothing was restored",
    "stopped there",
)

#: Phrases that say why, most specific first: an outcome quotes the first one its message contains. A message with
#: none of them is quoted whole, with paths replaced by roles, so that a new message shows in the failure.
REASONS = (
    "is more than 100 archives down a chain of bases",
    "more than the 100 Jabara writes",
    "which is not among the archives beside it",
    "is missing or changed",
    "given base archives has that index crc",
    "written against base",
    "is a delta and needs its base archive",
    "opened with its own base",
    "is a delta archive; the first checkpoint is the base of the others",
    "is part 2 of 3 of a split archive",
    "part 2 of 3 is missing",
    "decode failed",
    "index checksum mismatch",
    "checksum mismatch",
    "bad end magic",
    "written against archives that this would delete",
    "are linked delta archives",
    "is the base of",
    "would replace the base it needs",
    "already exists",
    "remove one",
    "No such file or directory",
    "the archive is a symbolic link",
    "base directory holds model.safetensors without an archive",
    "archives failed",
)


def phrase(message: str, lay: Layout) -> str:
    context = [p for p in CONTEXTS if p in message]
    reason = next((p for p in REASONS if p in message), None)
    if reason is None:
        reason = message
        for role, path in sorted(lay.roles.items(), key=lambda kv: -len(os.fspath(kv[1]))):
            reason = reason.replace(os.fspath(path), f"<{role}>")
        reason = re.sub(r"\d{6,}", "<n>", reason.replace(os.fspath(lay.root), "<root>"))
    return " / ".join([*context, reason])


def failure(e: BaseException, lay: Layout) -> str:
    return f"{type(e).__name__}: {phrase(str(e), lay)}"


@dataclass
class Command:
    status: int
    out: list[str]
    err: str


def command(*argv: str | Path) -> Command:
    out, err = io.StringIO(), io.StringIO()
    status = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            main([os.fspath(a) for a in argv])
        except SystemExit as e:
            status = int(e.code or 0)
    return Command(status, out.getvalue().splitlines(), err.getvalue())


def said(c: Command, lay: Layout) -> str:
    if c.status == 0:
        return "exit 0"
    lines = [ln.removeprefix("jabara: ") for ln in c.err.splitlines() if ln.startswith("jabara: ")]
    return f"exit {c.status}: {phrase(lines[-1] if lines else c.err, lay)}"


def restored(out: Path, lay: Layout, role: str) -> str:
    """`ok` when `out` holds the bytes the archive of `role` was compressed from."""
    return "ok" if out.read_bytes() == (lay.sources[role] / out.name).read_bytes() else "WRONG BYTES"


def target_role(lay: Layout) -> str:
    return next(r for r, p in lay.roles.items() if p == lay.target and r in lay.sources)


def archives_named(given: Path | None) -> list[Path]:
    if given is None:
        return []
    return sorted(given.glob(f"*{SUFFIX}")) if given.is_dir() else [given]


def with_base(lay: Layout) -> list[str | Path]:
    return [] if lay.given is None else ["--base", lay.given]


def crc_role(lay: Layout, crc: int) -> str:
    """The role of the archive with index CRC-32 `crc` among the layout's archives that open."""
    for role, p in sorted(lay.roles.items(), key=lambda kv: kv[0] == "base"):
        with contextlib.suppress(Exception), Archive.open(p) as a:
            if a.index_crc == crc:
                return role
    return "an archive not in the layout"


def bases_of(lay: Layout, archive: Path) -> str:
    with Archive.open(archive) as a:
        refs = a.index.base_refs()
    return "full" if not refs else "against " + ", ".join(crc_role(lay, r.index_crc) for r in refs)


# --- entry points ----------------------------------------------------------------------------------------------------
# Each takes a layout and a scratch directory and returns the outcome as a user sees it. "n/a" when the layout gives
# the entry point nothing to work on.

Entry = Callable[[Layout, Path], str]


def entry_archive_open(lay: Layout, scratch: Path) -> str:
    """`Archive.open(target, base=...)` with the archives the user names, each opened on its own, then `verify`."""
    try:
        with contextlib.ExitStack() as stack:
            bases = [stack.enter_context(Archive.open(p)) for p in archives_named(lay.given)]
            stack.enter_context(Archive.open(lay.target, base=bases)).verify()
    except Exception as e:  # noqa: BLE001 - the outcome is the exception, whatever it is
        return failure(e, lay)
    return "ok"


def entry_open_bases(lay: Layout, scratch: Path) -> str:
    """`files.open_bases(given)`, which opens a delta base with the bases found beside it, then `verify`."""
    try:
        with open_bases(lay.given) as bases, Archive.open(lay.target, base=bases) as a:
            a.verify()
    except Exception as e:  # noqa: BLE001 - the outcome is the exception, whatever it is
        return failure(e, lay)
    return "ok"


def entry_load_state(lay: Layout, scratch: Path) -> str:
    """`jabara.torch.load_state` of the torch file's archive beside the target, which has the same base, with the
    archives the user names, each opened on its own."""
    from jabara.torch import load_state

    target = lay.target.with_name(f"{TORCH}{SUFFIX}")
    if not target.exists():
        return "n/a"
    try:
        with contextlib.ExitStack() as stack:
            bases = [stack.enter_context(Archive.open(p)) for p in archives_named(lay.given)]
            state = load_state(target, base=bases)
            assert isinstance(state, dict)
    except Exception as e:  # noqa: BLE001 - the outcome is the exception, whatever it is
        return failure(e, lay)
    want = load_file(str(lay.sources[target_role(lay)] / NAME))
    same = all(np.array_equal(state[k].numpy(), v) for k, v in want.items())
    return "ok" if same else "WRONG TENSORS"


def entry_decompress_file(lay: Layout, scratch: Path) -> str:
    try:
        out = decompress_file(lay.target, keep=True, base=lay.given)
    except Exception as e:  # noqa: BLE001 - the outcome is the exception, whatever it is
        return failure(e, lay)
    return restored(out, lay, target_role(lay))


def entry_decompress_dir(lay: Layout, scratch: Path) -> str:
    """`decompress_dir(<the delta's directory>, base=given)`, without keep: it deletes what it restored from."""
    try:
        decompress_dir(lay.target.parent, base=lay.given)
    except Exception as e:  # noqa: BLE001 - the outcome is the exception, whatever it is
        return failure(e, lay)
    return restored(lay.target.with_suffix(""), lay, target_role(lay))


def entry_cli_verify(lay: Layout, scratch: Path) -> str:
    return said(command("verify", lay.target, *with_base(lay)), lay)


def entry_cli_decompress(lay: Layout, scratch: Path) -> str:
    """`jabara decompress <the delta's directory> --base <given>`, without --keep."""
    c = command("decompress", lay.target.parent, *with_base(lay))
    return said(c, lay) if c.status else restored(lay.target.with_suffix(""), lay, target_role(lay))


def entry_export_weights(lay: Layout, scratch: Path) -> str:
    """`export_weights` takes no base at all."""
    try:
        export_weights(lay.target, scratch / "out.safetensors")
    except Exception as e:  # noqa: BLE001 - the outcome is the exception, whatever it is
        return failure(e, lay)
    return restored(scratch / "out.safetensors", lay, target_role(lay))


def entry_compress_against(lay: Layout, scratch: Path) -> str:
    """`compress_file(new, base=given)`: may the named base serve to write a new delta archive?"""
    new = scratch / "new" / NAME
    write_source(new, 8)
    try:
        compress_file(new, base=lay.given)
    except Exception as e:  # noqa: BLE001 - the outcome is the exception, whatever it is
        return failure(e, lay)
    return "ok, " + bases_of(lay, new.with_name(new.name + SUFFIX))


def entry_cli_verify_recursive(lay: Layout, scratch: Path) -> str:
    """`jabara verify PARENT --recursive`: the line of the delta archive under test, and the exit status."""
    c = command("verify", lay.parent, "--recursive")
    mine = [ln for ln in c.out if ln.endswith(os.fspath(lay.target)) or f"{os.fspath(lay.target)}: " in ln]
    line = "not listed" if not mine else "ok" if mine[0].startswith("ok ") else "FAILED: " + phrase(mine[0], lay)
    return f"{line}; {said(c, lay)}"


def entry_cli_decompress_recursive(lay: Layout, scratch: Path) -> str:
    """`jabara decompress PARENT --recursive`, without --keep: the status, and whether the target came back."""
    c = command("decompress", lay.parent, "--recursive")
    out = lay.target.with_suffix("")
    if c.status:
        return said(c, lay) + ("" if not out.exists() else "; target restored")
    return restored(out, lay, target_role(lay)) if out.exists() else "exit 0; target not restored"


def entry_cli_compress_keep_rerun(lay: Layout, scratch: Path) -> str:
    """`jabara compress PARENT --recursive --keep` with the delta archive's original back beside it: does the rerun
    find the base that checks the archive?"""
    original = lay.target.with_suffix("")
    if not original.exists():
        shutil.copyfile(lay.sources[target_role(lay)] / NAME, original)
    c = command("compress", lay.parent, "--recursive", "--keep")
    if c.status:
        return said(c, lay)
    return "exit 0" + ("; skipped" if any(ln.endswith("skipped, already compressed") for ln in c.out) else "")


def entry_cli_compress_delta_recursive(lay: Layout, scratch: Path) -> str:
    """`jabara compress PARENT --recursive --delta MODE` after a new checkpoint is added: which base does it take?"""
    new = lay.parent / f"checkpoint-{NEW}" / NAME
    write_source(new, 8)
    c = command("compress", lay.parent, "--recursive", "--delta", lay.mode)
    if c.status:
        return said(c, lay)
    return "exit 0, " + bases_of(lay, new.with_name(new.name + SUFFIX))


def entry_cli_decompress_base(lay: Layout, scratch: Path) -> str:
    """`jabara decompress <the base archive>` without --keep: is the base protected while a delta needs it?"""
    base = lay.base
    if base is None or not (base.exists() or base.is_symlink()) or base.is_dir():
        return "n/a"
    return said(command("decompress", base), lay)


def entry_compress_over_base(lay: Layout, scratch: Path) -> str:
    """`compress_file` of a file whose archive would replace the base: is the base protected?"""
    base = lay.base
    if base is None or not base.exists() or base.is_symlink() or base.suffix != SUFFIX:
        return "n/a"
    src = base.with_suffix("")
    if not src.exists():
        write_source(src, 7)
    try:
        compress_file(src, keep=True)
    except Exception as e:  # noqa: BLE001 - the outcome is the exception, whatever it is
        return failure(e, lay)
    return "replaced"


def hf_trainer(output_dir: Path, **kwargs: Any) -> Any:  # noqa: ANN401 - a transformers Trainer, imported lazily
    from tests.jabara.test_hf import make_trainer

    return make_trainer(output_dir, jabara=False, **kwargs)


def entry_hf_restore(lay: Layout, scratch: Path) -> str:
    """`jabara.hf` with `delta="first"` resuming from the delta archive's checkpoint: the bytes the Trainer's own
    loader finds in `model.safetensors`, or the error. The loader is replaced by one that reads the file."""
    from jabara.hf import attach

    if not lay.target.name.endswith(f".safetensors{SUFFIX}"):
        return "n/a"
    trainer = hf_trainer(scratch / "hf")
    seen: list[bytes] = []
    trainer.__dict__["_load_from_checkpoint"] = lambda path, model=None: seen.append(
        (Path(path) / lay.target.with_suffix("").name).read_bytes()
    )
    attach(trainer, delta="first")
    try:
        trainer._load_from_checkpoint(os.fspath(lay.target.parent))
    except Exception as e:  # noqa: BLE001 - the outcome is the exception, whatever it is
        return failure(e, lay)
    beside = lay.target.with_suffix("").exists()
    ok = seen == [(lay.sources[target_role(lay)] / NAME).read_bytes()]
    return ("ok" if ok else "WRONG BYTES") + ("; the original beside it stays" if beside else "")


def entry_hf_save(lay: Layout, scratch: Path) -> str:
    """`jabara.hf` with `delta="first"` and `save_total_limit=2` saving a new checkpoint in the run: which earlier
    checkpoint is its base, and which checkpoints does its rotation keep? The Trainer's own save is replaced by one
    that writes `model.safetensors`."""
    from jabara.hf import attach

    trainer = hf_trainer(lay.parent, save_total_limit=2)
    new = lay.parent / f"checkpoint-{NEW}" / NAME
    trainer.__dict__["_save_checkpoint"] = lambda model, trial: write_source(new, 8)
    attach(trainer, delta="first")
    trainer.state.global_step = NEW
    try:
        trainer._save_checkpoint(trainer.model, None)
    except Exception as e:  # noqa: BLE001 - the outcome is the exception, whatever it is
        return failure(e, lay)
    kept = sorted(int(d.name.removeprefix("checkpoint-")) for d in lay.parent.glob("checkpoint-*"))
    shown = " ".join(map(str, kept)) if len(kept) <= 5 else f"all {len(kept)}"
    return f"ok, {bases_of(lay, new.with_name(new.name + SUFFIX))}; kept {shown}"


ENTRIES: dict[str, Entry] = {
    f.__name__.removeprefix("entry_").replace("_", "-"): f
    for f in (
        entry_archive_open,
        entry_open_bases,
        entry_load_state,
        entry_decompress_file,
        entry_decompress_dir,
        entry_cli_verify,
        entry_cli_decompress,
        entry_export_weights,
        entry_compress_against,
        entry_cli_verify_recursive,
        entry_cli_decompress_recursive,
        entry_cli_compress_keep_rerun,
        entry_cli_compress_delta_recursive,
        entry_cli_decompress_base,
        entry_compress_over_base,
        entry_hf_restore,
        entry_hf_save,
    )
}


def saved_in_step_order(parent: Path) -> None:
    """Give the checkpoint directories of `parent` modification times in the order of their steps, as a Trainer that
    saved them would. `jabara.hf` rotates by these times, and the edits that build a layout would otherwise decide
    the order by how fast they ran."""
    for d in parent.glob("checkpoint-*"):
        if d.is_dir() and not d.is_symlink() and (step := d.name.removeprefix("checkpoint-")).isdigit():
            ns = 1_700_000_000 * 10**9 + int(step) * 10**9
            os.utime(d, ns=(ns, ns))


def outcome(t: Templates, layout: str, entry: str, scratch: Path) -> str:
    lay = LAYOUTS[layout](t, scratch / "tree")
    saved_in_step_order(lay.parent)
    (scratch / "work").mkdir()
    return ENTRIES[entry](lay, scratch / "work")


# --- the table -------------------------------------------------------------------------------------------------------

#: The outcome of every entry point on every layout, as the code gives it today.
EXPECTED: dict[str, dict[str, str]] = {
    "first": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c1",
        "cli-verify-recursive": "ok; exit 0",
        "cli-decompress-recursive": "ok",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c1",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against c1; kept 1 999",
    },
    "previous": {
        "archive-open": "MissingBaseError: is a delta and needs its base archive",
        "open-bases": "ok",
        "load-state": "MissingBaseError: is a delta and needs its base archive",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c2",
        "cli-verify-recursive": "ok; exit 0",
        "cli-decompress-recursive": "ok",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c3",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against c1; kept 1 2 999",
    },
    "missing": {
        "archive-open": "MissingBaseError: is a delta and needs its base archive",
        "open-bases": "MissingBaseError: is a delta and needs its base archive",
        "load-state": "MissingBaseError: is a delta and needs its base archive",
        "decompress-file": "MissingBaseError: is a delta and needs its base archive",
        "decompress-dir": "MissingBaseError: is a delta and needs its base archive",
        "cli-verify": "exit 1: is a delta and needs its base archive",
        "cli-decompress": "exit 1: is a delta and needs its base archive",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, full",
        "cli-verify-recursive": "FAILED: is missing or changed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: nothing was restored / is missing or changed",
        "cli-compress-keep-rerun": "exit 1: holds both / cannot be checked without its base / is missing or changed",
        "cli-compress-delta-recursive": "exit 0, against t1",
        "cli-decompress-base": "n/a",
        "compress-over-base": "n/a",
        "hf-restore": "BaseMismatchError: is missing or changed",
        "hf-save": "ok, against t1; kept 1 999",
    },
    "renamed": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against base",
        "cli-verify-recursive": "FAILED: is missing or changed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: nothing was restored / is missing or changed",
        "cli-compress-keep-rerun": "exit 1: holds both / cannot be checked without its base / is missing or changed",
        "cli-compress-delta-recursive": "exit 0, against t1",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "BaseMismatchError: is missing or changed",
        "hf-save": "ok, against t1; kept 1 999",
    },
    "moved-beside": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against base",
        "cli-verify-recursive": "ok; exit 0",
        "cli-decompress-recursive": "ok",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against t1",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against t1; kept 1 999",
    },
    "moved-away": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against base",
        "cli-verify-recursive": "FAILED: is missing or changed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: nothing was restored / is missing or changed",
        "cli-compress-keep-rerun": "exit 1: holds both / cannot be checked without its base / is missing or changed",
        "cli-compress-delta-recursive": "exit 0, against t1",
        "cli-decompress-base": "exit 0",
        "compress-over-base": "replaced",
        "hf-restore": "BaseMismatchError: is missing or changed",
        "hf-save": "ok, against t1; kept 1 999",
    },
    "beside-target": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "exit 1: written against archives that this would delete",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against base",
        "cli-verify-recursive": "FAILED: is missing or changed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: nothing was restored / is missing or changed",
        "cli-compress-keep-rerun": "exit 1: holds both / cannot be checked without its base / is missing or changed",
        "cli-compress-delta-recursive": "exit 0, against t1",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "BaseMismatchError: is missing or changed",
        "hf-save": "ok, against t1; kept 1 999",
    },
    "hidden": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against base",
        "cli-verify-recursive": "FAILED: is missing or changed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: nothing was restored / is missing or changed",
        "cli-compress-keep-rerun": "exit 1: holds both / cannot be checked without its base / is missing or changed",
        "cli-compress-delta-recursive": "exit 0, against t1",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "BaseMismatchError: is missing or changed",
        "hf-save": "ok, against t1; kept 1 999",
    },
    "other-content": {
        "archive-open": "BaseMismatchError: written against base",
        "open-bases": "BaseMismatchError: written against base",
        "load-state": "BaseMismatchError: written against base",
        "decompress-file": "BaseMismatchError: written against base",
        "decompress-dir": "BaseMismatchError: written against base",
        "cli-verify": "exit 1: written against base",
        "cli-decompress": "exit 1: written against base",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c1",
        "cli-verify-recursive": "FAILED: is missing or changed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: nothing was restored / is missing or changed",
        "cli-compress-keep-rerun": "exit 1: holds both / cannot be checked without its base / is missing or changed",
        "cli-compress-delta-recursive": "exit 0, against c1",
        "cli-decompress-base": "exit 0",
        "compress-over-base": "replaced",
        "hf-restore": "BaseMismatchError: is missing or changed",
        "hf-save": "ok, against c1; kept 1 999",
    },
    "rewritten": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c1",
        "cli-verify-recursive": "ok; exit 0",
        "cli-decompress-recursive": "ok",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c1",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against c1; kept 1 999",
    },
    "damaged-data": {
        "archive-open": "ChecksumError: decode failed",
        "open-bases": "ChecksumError: decode failed",
        "load-state": "ChecksumError: decode failed",
        "decompress-file": "ChecksumError: decode failed",
        "decompress-dir": "ChecksumError: decode failed",
        "cli-verify": "exit 1: decode failed",
        "cli-decompress": "exit 1: decode failed",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ChecksumError: decode failed",
        "cli-verify-recursive": "FAILED: decode failed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: stopped there / decode failed",
        "cli-compress-keep-rerun": "exit 1: holds both / its base is damaged / decode failed",
        "cli-compress-delta-recursive": "exit 1: stopped there / decode failed",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ChecksumError: decode failed",
        "hf-save": "ChecksumError: decode failed",
    },
    "damaged-index": {
        "archive-open": "ArchiveFormatError: index checksum mismatch",
        "open-bases": "ArchiveFormatError: index checksum mismatch",
        "load-state": "ArchiveFormatError: index checksum mismatch",
        "decompress-file": "ArchiveFormatError: index checksum mismatch",
        "decompress-dir": "ArchiveFormatError: index checksum mismatch",
        "cli-verify": "exit 1: index checksum mismatch",
        "cli-decompress": "exit 1: index checksum mismatch",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ArchiveFormatError: index checksum mismatch",
        "cli-verify-recursive": "FAILED: is missing or changed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: nothing was restored / is missing or changed",
        "cli-compress-keep-rerun": "exit 1: holds both / its base is damaged / index checksum mismatch",
        "cli-compress-delta-recursive": "exit 1: index checksum mismatch",
        "cli-decompress-base": "exit 1: index checksum mismatch",
        "compress-over-base": "replaced",
        "hf-restore": "BaseMismatchError: is missing or changed",
        "hf-save": "ok, full; kept 3 999",
    },
    "truncated": {
        "archive-open": "ArchiveFormatError: bad end magic",
        "open-bases": "ArchiveFormatError: bad end magic",
        "load-state": "ArchiveFormatError: bad end magic",
        "decompress-file": "ArchiveFormatError: bad end magic",
        "decompress-dir": "ArchiveFormatError: bad end magic",
        "cli-verify": "exit 1: bad end magic",
        "cli-decompress": "exit 1: bad end magic",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ArchiveFormatError: bad end magic",
        "cli-verify-recursive": "FAILED: is missing or changed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: nothing was restored / is missing or changed",
        "cli-compress-keep-rerun": "exit 1: holds both / cannot be checked without its base / is missing or changed",
        "cli-compress-delta-recursive": "exit 1: bad end magic",
        "cli-decompress-base": "exit 1: bad end magic",
        "compress-over-base": "replaced",
        "hf-restore": "BaseMismatchError: is missing or changed",
        "hf-save": "ok, full; kept 3 999",
    },
    "split": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c1",
        "cli-verify-recursive": "ok; exit 0",
        "cli-decompress-recursive": "ok",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c1",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against c1; kept 1 999",
    },
    "split-part-missing": {
        "archive-open": "ArchiveFormatError: part 2 of 3 is missing",
        "open-bases": "ArchiveFormatError: part 2 of 3 is missing",
        "load-state": "ArchiveFormatError: part 2 of 3 is missing",
        "decompress-file": "ArchiveFormatError: part 2 of 3 is missing",
        "decompress-dir": "ArchiveFormatError: part 2 of 3 is missing",
        "cli-verify": "exit 1: part 2 of 3 is missing",
        "cli-decompress": "exit 1: part 2 of 3 is missing",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ArchiveFormatError: part 2 of 3 is missing",
        "cli-verify-recursive": "FAILED: is missing or changed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: nothing was restored / is missing or changed",
        "cli-compress-keep-rerun": "exit 1: holds both / its base is damaged / part 2 of 3 is missing",
        "cli-compress-delta-recursive": "exit 1: part 2 of 3 is missing",
        "cli-decompress-base": "exit 1: part 2 of 3 is missing",
        "compress-over-base": "replaced",
        "hf-restore": "BaseMismatchError: is missing or changed",
        "hf-save": "ok, full; kept 3 999",
    },
    "split-part-damaged": {
        "archive-open": "ChecksumError: checksum mismatch",
        "open-bases": "ChecksumError: checksum mismatch",
        "load-state": "ChecksumError: checksum mismatch",
        "decompress-file": "ChecksumError: checksum mismatch",
        "decompress-dir": "ChecksumError: checksum mismatch",
        "cli-verify": "exit 1: checksum mismatch",
        "cli-decompress": "exit 1: checksum mismatch",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ChecksumError: checksum mismatch",
        "cli-verify-recursive": "FAILED: checksum mismatch; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: stopped there / checksum mismatch",
        "cli-compress-keep-rerun": "exit 1: holds both / its base is damaged / checksum mismatch",
        "cli-compress-delta-recursive": "exit 1: stopped there / checksum mismatch",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ChecksumError: checksum mismatch",
        "hf-save": "ChecksumError: checksum mismatch",
    },
    "later-part-given": {
        "archive-open": "ArchiveFormatError: is part 2 of 3 of a split archive",
        "open-bases": "ArchiveFormatError: is part 2 of 3 of a split archive",
        "load-state": "ArchiveFormatError: is part 2 of 3 of a split archive",
        "decompress-file": "ArchiveFormatError: is part 2 of 3 of a split archive",
        "decompress-dir": "ArchiveFormatError: is part 2 of 3 of a split archive",
        "cli-verify": "exit 1: is part 2 of 3 of a split archive",
        "cli-decompress": "exit 1: is part 2 of 3 of a split archive",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ArchiveFormatError: is part 2 of 3 of a split archive",
        "cli-verify-recursive": "ok; exit 0",
        "cli-decompress-recursive": "ok",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c1",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against c1; kept 1 999",
    },
    "two-copies": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c1",
        "cli-verify-recursive": "ok; exit 0",
        "cli-decompress-recursive": "ok",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c1",
        "cli-decompress-base": "exit 0",
        "compress-over-base": "replaced",
        "hf-restore": "ok",
        "hf-save": "ok, against c1; kept 1 999",
    },
    "two-copies-original-damaged": {
        "archive-open": "ChecksumError: decode failed",
        "open-bases": "ChecksumError: decode failed",
        "load-state": "ChecksumError: decode failed",
        "decompress-file": "ChecksumError: decode failed",
        "decompress-dir": "ChecksumError: decode failed",
        "cli-verify": "exit 1: decode failed",
        "cli-decompress": "exit 1: decode failed",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ChecksumError: decode failed",
        "cli-verify-recursive": "FAILED: decode failed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: stopped there / decode failed",
        "cli-compress-keep-rerun": "exit 1: holds both / its base is damaged / decode failed",
        "cli-compress-delta-recursive": "exit 1: stopped there / decode failed",
        "cli-decompress-base": "exit 1: decode failed",
        "compress-over-base": "replaced",
        "hf-restore": "ChecksumError: decode failed",
        "hf-save": "ChecksumError: decode failed",
    },
    "two-copies-copy-damaged": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c1",
        "cli-verify-recursive": "ok; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: stopped there / decode failed; target restored",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c1",
        "cli-decompress-base": "exit 0",
        "compress-over-base": "replaced",
        "hf-restore": "ok",
        "hf-save": "ok, against c1; kept 1 999",
    },
    "renamed-copy-original-damaged": {
        "archive-open": "ChecksumError: decode failed",
        "open-bases": "ChecksumError: decode failed",
        "load-state": "ChecksumError: decode failed",
        "decompress-file": "ChecksumError: decode failed",
        "decompress-dir": "ChecksumError: decode failed",
        "cli-verify": "exit 1: decode failed",
        "cli-decompress": "exit 1: decode failed",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ChecksumError: decode failed",
        "cli-verify-recursive": "FAILED: decode failed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: stopped there / decode failed",
        "cli-compress-keep-rerun": "exit 1: holds both / its base is damaged / decode failed",
        "cli-compress-delta-recursive": "exit 1: stopped there / decode failed",
        "cli-decompress-base": "exit 1: decode failed",
        "compress-over-base": "replaced",
        "hf-restore": "ChecksumError: decode failed",
        "hf-save": "ChecksumError: decode failed",
    },
    "chain-base-missing": {
        "archive-open": "MissingBaseError: is a delta and needs its base archive",
        "open-bases": "BaseMismatchError: which is not among the archives beside it",
        "load-state": "MissingBaseError: is a delta and needs its base archive",
        "decompress-file": "BaseMismatchError: which is not among the archives beside it",
        "decompress-dir": "BaseMismatchError: which is not among the archives beside it",
        "cli-verify": "exit 1: which is not among the archives beside it",
        "cli-decompress": "exit 1: which is not among the archives beside it",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "BaseMismatchError: which is not among the archives beside it",
        "cli-verify-recursive": "FAILED: is missing or changed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: nothing was restored / is missing or changed",
        "cli-compress-keep-rerun": "exit 1: holds both / cannot be checked without its base / which is not among the archives beside it",
        "cli-compress-delta-recursive": "exit 1: stopped there / which is not among the archives beside it",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "BaseMismatchError: which is not among the archives beside it",
        "hf-save": "ok, against t1; kept 1 2 999",
    },
    "chain-renamed": {
        "archive-open": "MissingBaseError: is a delta and needs its base archive",
        "open-bases": "ok",
        "load-state": "MissingBaseError: is a delta and needs its base archive",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c2",
        "cli-verify-recursive": "FAILED: is missing or changed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: nothing was restored / is missing or changed",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c3",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against t1; kept 1 2 999",
    },
    "chain-decoy": {
        "archive-open": "MissingBaseError: is a delta and needs its base archive",
        "open-bases": "ok",
        "load-state": "MissingBaseError: is a delta and needs its base archive",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c2",
        "cli-verify-recursive": "ok; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: stopped there / decode failed",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c3",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against c1; kept 1 2 999",
    },
    "chain-replaced-renamed-copy": {
        "archive-open": "MissingBaseError: is a delta and needs its base archive",
        "open-bases": "ok",
        "load-state": "MissingBaseError: is a delta and needs its base archive",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c2",
        "cli-verify-recursive": "FAILED: is missing or changed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: nothing was restored / is missing or changed",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c3",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against c1; kept 1 2 999",
    },
    "chain-unreadable-neighbour": {
        "archive-open": "MissingBaseError: is a delta and needs its base archive",
        "open-bases": "ok",
        "load-state": "MissingBaseError: is a delta and needs its base archive",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c2",
        "cli-verify-recursive": "ok; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: stopped there / bad end magic; target restored",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c3",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against c1; kept 1 2 999",
    },
    "chain-base-in-parent": {
        "archive-open": "MissingBaseError: is a delta and needs its base archive",
        "open-bases": "ok",
        "load-state": "MissingBaseError: is a delta and needs its base archive",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c2",
        "cli-verify-recursive": "ok; exit 0",
        "cli-decompress-recursive": "ok",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c3",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against t1; kept 1 2 999",
    },
    "chain-hidden": {
        "archive-open": "MissingBaseError: is a delta and needs its base archive",
        "open-bases": "BaseMismatchError: which is not among the archives beside it",
        "load-state": "MissingBaseError: is a delta and needs its base archive",
        "decompress-file": "BaseMismatchError: which is not among the archives beside it",
        "decompress-dir": "BaseMismatchError: which is not among the archives beside it",
        "cli-verify": "exit 1: which is not among the archives beside it",
        "cli-decompress": "exit 1: which is not among the archives beside it",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "BaseMismatchError: which is not among the archives beside it",
        "cli-verify-recursive": "FAILED: is missing or changed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: nothing was restored / is missing or changed",
        "cli-compress-keep-rerun": "exit 1: holds both / cannot be checked without its base / which is not among the archives beside it",
        "cli-compress-delta-recursive": "exit 1: stopped there / which is not among the archives beside it",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "BaseMismatchError: which is not among the archives beside it",
        "hf-save": "ok, against t1; kept 1 2 999",
    },
    "linked-delta-beside-base": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ValueError: written against archives that this would delete",
        "cli-verify": "exit 0",
        "cli-decompress": "exit 1: nothing was restored / written against archives that this would delete",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against base",
        "cli-verify-recursive": "FAILED: is missing or changed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: nothing was restored / written against archives that this would delete",
        "cli-compress-keep-rerun": "exit 1: holds both / the archive is a symbolic link",
        "cli-compress-delta-recursive": "exit 0, against t1",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "BaseMismatchError: is missing or changed",
        "hf-save": "ok, against t1; kept 1 999",
    },
    "symlinked": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c1",
        "cli-verify-recursive": "ok; exit 0",
        "cli-decompress-recursive": "ok",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c1",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "n/a",
        "hf-restore": "ok",
        "hf-save": "ok, against c1; kept 1 999",
    },
    "hardlinked": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c1",
        "cli-verify-recursive": "ok; exit 0",
        "cli-decompress-recursive": "ok",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c1",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against c1; kept 1 999",
    },
    "symlinked-dir": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c1",
        "cli-verify-recursive": "FAILED: is missing or changed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: nothing was restored / is missing or changed",
        "cli-compress-keep-rerun": "exit 1: holds both / cannot be checked without its base / is missing or changed",
        "cli-compress-delta-recursive": "exit 1: is a delta archive; the first checkpoint is the base of the others",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "BaseMismatchError: is missing or changed",
        "hf-save": "ok, against c1; kept 1 999",
    },
    "nested": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against n1",
        "cli-verify-recursive": "not listed; exit 0",
        "cli-decompress-recursive": "exit 0; target not restored",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c1",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against c1; kept 1 999",
    },
    "top-level": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c1",
        "cli-verify-recursive": "ok; exit 0",
        "cli-decompress-recursive": "ok",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c1",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "BaseMismatchError: is missing or changed",
        "hf-save": "ok, against c1; kept 1 999",
    },
    "file-and-archive": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "FileExistsError: already exists",
        "decompress-dir": "FileExistsError: already exists",
        "cli-verify": "exit 0",
        "cli-decompress": "exit 1: holds both / remove one",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c1",
        "cli-verify-recursive": "ok; exit 0",
        "cli-decompress-recursive": "exit 1: holds both / remove one; target restored",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 1: holds both / remove one",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok; the original beside it stays",
        "hf-save": "ok, against c1; kept 1 999",
    },
    "base-file-and-archive": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c1",
        "cli-verify-recursive": "ok; exit 0",
        "cli-decompress-recursive": "exit 1: holds both / remove one",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 1: holds both / remove one",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against c1; kept 1 999",
    },
    "base-decompressed": {
        "archive-open": "BaseMismatchError: written against base",
        "open-bases": "BaseMismatchError: written against base",
        "load-state": "BaseMismatchError: written against base",
        "decompress-file": "BaseMismatchError: written against base",
        "decompress-dir": "BaseMismatchError: written against base",
        "cli-verify": "exit 1: written against base",
        "cli-decompress": "exit 1: written against base",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ValueError: base directory holds model.safetensors without an archive",
        "cli-verify-recursive": "FAILED: is missing or changed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: nothing was restored / is missing or changed",
        "cli-compress-keep-rerun": "exit 1: holds both / cannot be checked without its base / is missing or changed",
        "cli-compress-delta-recursive": "exit 0, against c1",
        "cli-decompress-base": "n/a",
        "compress-over-base": "n/a",
        "hf-restore": "BaseMismatchError: is missing or changed",
        "hf-save": "ok, full; kept 3 999",
    },
    "given-directory": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c1",
        "cli-verify-recursive": "ok; exit 0",
        "cli-decompress-recursive": "ok",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c1",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against c1; kept 1 999",
    },
    "given-wrong": {
        "archive-open": "BaseMismatchError: written against base",
        "open-bases": "BaseMismatchError: written against base",
        "load-state": "BaseMismatchError: written against base",
        "decompress-file": "BaseMismatchError: written against base",
        "decompress-dir": "BaseMismatchError: written against base",
        "cli-verify": "exit 1: written against base",
        "cli-decompress": "exit 1: written against base",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c2",
        "cli-verify-recursive": "ok; exit 0",
        "cli-decompress-recursive": "ok",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c1",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against c1; kept 1 999",
    },
    "given-wrong-directory": {
        "archive-open": "BaseMismatchError: given base archives has that index crc",
        "open-bases": "BaseMismatchError: given base archives has that index crc",
        "load-state": "BaseMismatchError: given base archives has that index crc",
        "decompress-file": "BaseMismatchError: given base archives has that index crc",
        "decompress-dir": "BaseMismatchError: given base archives has that index crc",
        "cli-verify": "exit 1: given base archives has that index crc",
        "cli-decompress": "exit 1: given base archives has that index crc",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against c2",
        "cli-verify-recursive": "ok; exit 0",
        "cli-decompress-recursive": "ok",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c1",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against c1; kept 1 999",
    },
    "given-missing": {
        "archive-open": "FileNotFoundError: No such file or directory",
        "open-bases": "FileNotFoundError: No such file or directory",
        "load-state": "FileNotFoundError: No such file or directory",
        "decompress-file": "FileNotFoundError: No such file or directory",
        "decompress-dir": "FileNotFoundError: No such file or directory",
        "cli-verify": "exit 1: No such file or directory",
        "cli-decompress": "exit 1: No such file or directory",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "FileNotFoundError: No such file or directory",
        "cli-verify-recursive": "ok; exit 0",
        "cli-decompress-recursive": "ok",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against c1",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against c1; kept 1 999",
    },
    "format2": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against base, base2",
        "cli-verify-recursive": "ok; exit 0",
        "cli-decompress-recursive": "ok",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 0, against base, base2",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against base, base2; kept 1 999",
    },
    "format2-one-missing": {
        "archive-open": "BaseMismatchError: written against base",
        "open-bases": "BaseMismatchError: written against base",
        "load-state": "BaseMismatchError: written against base",
        "decompress-file": "BaseMismatchError: written against base",
        "decompress-dir": "BaseMismatchError: written against base",
        "cli-verify": "exit 1: written against base",
        "cli-decompress": "exit 1: written against base",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against base",
        "cli-verify-recursive": "FAILED: is missing or changed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: nothing was restored / is missing or changed",
        "cli-compress-keep-rerun": "exit 1: holds both / cannot be checked without its base / written against base",
        "cli-compress-delta-recursive": "exit 0, against base",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "BaseMismatchError: is missing or changed",
        "hf-save": "ok, against base; kept 1 999",
    },
    "format2-bases-beside": {
        "archive-open": "ok",
        "open-bases": "ok",
        "load-state": "ok",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against base, base2",
        "cli-verify-recursive": "FAILED: is missing or changed; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: nothing was restored / is missing or changed",
        "cli-compress-keep-rerun": "exit 1: holds both / cannot be checked without its base / is missing or changed",
        "cli-compress-delta-recursive": "exit 1: is a delta archive; the first checkpoint is the base of the others",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "BaseMismatchError: is missing or changed",
        "hf-save": "ok, full; kept 2 999",
    },
    "chain-at-limit": {
        "archive-open": "MissingBaseError: is a delta and needs its base archive",
        "open-bases": "ok",
        "load-state": "n/a",
        "decompress-file": "ok",
        "decompress-dir": "ok",
        "cli-verify": "exit 0",
        "cli-decompress": "ok",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "ok, against base",
        "cli-verify-recursive": "ok; exit 0",
        "cli-decompress-recursive": "ok",
        "cli-compress-keep-rerun": "exit 0; skipped",
        "cli-compress-delta-recursive": "exit 1: stopped there / is more than 100 archives down a chain of bases",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "ok",
        "hf-save": "ok, against c0; kept all 101",
    },
    "chain-beyond-limit": {
        "archive-open": "MissingBaseError: is a delta and needs its base archive",
        "open-bases": "BaseMismatchError: is more than 100 archives down a chain of bases",
        "load-state": "n/a",
        "decompress-file": "BaseMismatchError: is more than 100 archives down a chain of bases",
        "decompress-dir": "BaseMismatchError: is more than 100 archives down a chain of bases",
        "cli-verify": "exit 1: is more than 100 archives down a chain of bases",
        "cli-decompress": "exit 1: is more than 100 archives down a chain of bases",
        "export-weights": "MissingBaseError: is a delta and needs its base archive",
        "compress-against": "BaseMismatchError: is more than 100 archives down a chain of bases",
        "cli-verify-recursive": "FAILED: is more than 100 archives down a chain of bases; exit 1: archives failed",
        "cli-decompress-recursive": "exit 1: stopped there / is more than 100 archives down a chain of bases",
        "cli-compress-keep-rerun": "exit 1: holds both / cannot be checked without its base / is more than 100 archives down a chain of bases",
        "cli-compress-delta-recursive": "exit 1: stopped there / is more than 100 archives down a chain of bases",
        "cli-decompress-base": "exit 1: written against archives that this would delete",
        "compress-over-base": "ValueError: is the base of",
        "hf-restore": "BaseMismatchError: is more than 100 archives down a chain of bases",
        "hf-save": "ok, against c0; kept all 102",
    },
}

#: Pairs of entry points that answer the same layout differently, one reading it and the other refusing, for no
#: reason their purposes give: (layout, entry, entry) -> what a user sees.
KNOWN_DIVERGENCES: dict[tuple[str, str, str], str] = {
    ("renamed", "cli-decompress-base", "cli-decompress-recursive"): (
        "decompress of the renamed base refuses because deltas need it (index CRC-32 alone); decompress --recursive "
        "calls the same base missing (name and index CRC-32)"
    ),
    ("hidden", "cli-decompress-base", "cli-verify-recursive"): (
        "a base in a hidden directory of the parent: decompress of it refuses because deltas need it; verify "
        "--recursive calls it missing"
    ),
    ("beside-target", "cli-decompress", "cli-verify-recursive"): (
        "a base in the delta's own directory under another name: decompress of that directory refuses to delete it; "
        "verify --recursive calls it missing (it looks only in the other directories)"
    ),
    ("format2-bases-beside", "cli-decompress-base", "cli-verify-recursive"): (
        "both bases of a format 2 archive in its own directory, under their own names: decompress of one refuses "
        "because the delta needs it; verify --recursive calls them missing"
    ),
    ("linked-delta-beside-base", "decompress-dir", "cli-verify-recursive"): (
        "the same, through decompress_dir's refusal for a linked delta archive left alone"
    ),
    ("damaged-index", "cli-compress-keep-rerun", "cli-verify-recursive"): (
        "a base whose index does not open: the --keep rerun calls it damaged (by the CRC-32 its trailer records); "
        "verify --recursive, decompress --recursive and jabara.hf call it missing or changed"
    ),
    ("split-part-missing", "cli-compress-keep-rerun", "cli-verify-recursive"): (
        "a split base missing a part: damaged to the --keep rerun, missing or changed to verify --recursive"
    ),
    ("chain-renamed", "cli-compress-keep-rerun", "cli-verify-recursive"): (
        "--delta previous with the base of the base renamed: the --keep rerun reads it (found by index CRC-32 beside "
        "the base); verify --recursive and decompress --recursive call it missing (name and index CRC-32)"
    ),
    ("chain-replaced-renamed-copy", "cli-compress-keep-rerun", "cli-verify-recursive"): (
        "--delta previous with the base of the base replaced under its name and kept under another: the same split"
    ),
    ("symlinked-dir", "hf-save", "hf-restore"): (
        "a base checkpoint that is a symbolic link to a directory: jabara.hf saves new checkpoints against it, and "
        "its resume cannot find it"
    ),
}


CASES = [(layout, entry) for layout, row in EXPECTED.items() for entry in row]


# decompress_dir warns for the linked archive it leaves alone; what it then does is the outcome.
@pytest.mark.filterwarnings("ignore::jabara.errors.LinkLeftAloneWarning")
@pytest.mark.parametrize(("layout", "entry"), CASES, ids=[f"{layout}:{entry}" for layout, entry in CASES])
def test_outcome(templates: Templates, layout: str, entry: str, tmp_path: Path) -> None:
    assert outcome(templates, layout, entry, tmp_path) == EXPECTED[layout][entry]


VERDICTS = {
    "missing": (
        "is missing or changed",
        "not among the archives beside it",
        "has that index crc",
        "written against base",
    ),
    "needed": ("written against archives that this would delete", "are linked delta archives", "is the base of"),
    "damaged": (
        "its base is damaged",
        "decode failed",
        "checksum mismatch",
        "bad end magic",
        "part 2 of 3 is missing",
    ),
}


def verdict(result: str) -> str:
    """What an outcome says about the base: `reads` (found and read), `missing`, `needed` (a deletion refused
    because a delta needs it), `damaged`, or `other`."""
    if result == "ok" or result.startswith(("ok,", "ok;", "exit 0")):
        return "reads"
    return next((v for v, phrases in VERDICTS.items() if any(p in result for p in phrases)), "other")


@pytest.mark.parametrize(("layout", "a", "b"), list(KNOWN_DIVERGENCES), ids=[":".join(k) for k in KNOWN_DIVERGENCES])
def test_each_known_divergence_still_differs(layout: str, a: str, b: str) -> None:
    assert verdict(EXPECTED[layout][a]) != verdict(EXPECTED[layout][b]), KNOWN_DIVERGENCES[layout, a, b]


def test_every_layout_and_entry_point_is_in_the_table() -> None:
    assert sorted(EXPECTED) == sorted(LAYOUTS)
    assert all(sorted(row) == sorted(ENTRIES) for row in EXPECTED.values())
