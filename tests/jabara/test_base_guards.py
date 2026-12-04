"""What protects a base archive and what a missing or damaged one is called, beyond the layouts of
`test_base_discovery_layouts`: a delta that finds its base from a directory the layouts do not use (below the base's
directory, in a hidden one, through a linked one), a copy that does not serve, the messages, and `jabara.hf` beside a
linked checkpoint directory. The layouts are built with that module's helpers."""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import os
import re
import shutil
import warnings
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pytest

from jabara._bases import Chain, Indexed, Scan
from jabara.container import Archive
from jabara.errors import ChecksumError, DamagedBaseWarning, JabaraError
from jabara.files import SUFFIX, compress_dir, compress_file, decompress_dir, decompress_file
from tests.jabara import test_base_discovery_layouts as layouts
from tests.jabara.test_base_discovery_layouts import NAME, Layout, Templates, command, first, move, symlink


@pytest.fixture(scope="module")
def templates(tmp_path_factory: pytest.TempPathFactory) -> Templates:
    return Templates(tmp_path_factory.mktemp("templates"))


def only_c3_needs_the_base(templates: Templates, root: Path) -> Layout:
    """`--delta first` with the second and third checkpoints gone but the third's model archive, which the caller
    moves: then that archive is the only one written against the base's model archive."""
    lay = first(templates, root)
    kept = move(lay.roles["c3"], root / "kept" / lay.roles["c3"].name)
    for d in ("checkpoint-2", "checkpoint-3"):
        shutil.rmtree(lay.parent / d)
    lay.roles["c3"] = lay.target = kept
    return lay


def base(lay: Layout) -> Path:
    assert lay.base is not None
    return lay.base


def given(lay: Layout) -> Path:
    assert lay.given is not None
    return lay.given


def refused_and_kept(lay: Layout) -> None:
    before = base(lay).read_bytes()
    c = command("decompress", base(lay))
    assert c.status == 1
    assert "written against archives that this would delete" in c.err
    assert base(lay).read_bytes() == before
    assert not base(lay).with_suffix("").exists()


def test_a_delta_below_the_base_keeps_it(templates: Templates, tmp_path: Path) -> None:
    lay = only_c3_needs_the_base(templates, tmp_path / "tree")
    move(
        lay.target, base(lay).parent / "sub" / lay.target.name
    )  # it finds its base in its parent, the base's directory
    refused_and_kept(lay)


def test_a_delta_in_a_hidden_directory_keeps_its_base(templates: Templates, tmp_path: Path) -> None:
    lay = only_c3_needs_the_base(templates, tmp_path / "tree")
    move(lay.target, lay.parent / ".kept" / lay.target.name)  # guards may protect more than readers find
    refused_and_kept(lay)


def test_a_delta_through_a_linked_directory_keeps_its_base(templates: Templates, tmp_path: Path) -> None:
    lay = only_c3_needs_the_base(templates, tmp_path / "tree")
    symlink(lay.parent / "linked", lay.target.parent)
    refused_and_kept(lay)


def test_a_copy_in_a_hidden_directory_does_not_lift_the_protection(templates: Templates, tmp_path: Path) -> None:
    """The deltas would not find it there, so the base it copies stays protected."""
    lay = first(templates, tmp_path / "tree")
    copy = lay.parent / ".backup" / base(lay).name
    copy.parent.mkdir()
    shutil.copyfile(base(lay), copy)
    refused_and_kept(lay)


def copy_does_not_restore(message: str, copy: Path) -> None:
    """The refusal names the copy that was tried and why it does not count: it fails its check."""
    want = rf"; the copy {re.escape(os.fspath(copy))} does not count, since it does not restore: .*decode failed.*"
    assert re.search(want, message), message


def test_a_copy_that_does_not_restore_is_named_in_the_refusal(templates: Templates, tmp_path: Path) -> None:
    from jabara.files import compress_file

    lay = layouts.two_copies_copy_damaged(templates, tmp_path / "tree")
    copy = lay.roles["copy"]
    c = command("decompress", base(lay))
    assert c.status == 1
    copy_does_not_restore(c.err, copy)
    layouts.write_source(base(lay).with_suffix(""), 7)
    with pytest.raises(ValueError, match="is the base of") as e:
        compress_file(base(lay).with_suffix(""), keep=True)
    copy_does_not_restore(str(e.value), copy)


def test_the_error_of_a_damaged_nearer_copy_names_that_copy(templates: Templates, tmp_path: Path) -> None:
    """Of two candidates with the CRC, the nearer is read without probing its chunks; the error says which file it
    was, so the user can move it away."""
    lay = layouts.nearer_copy_damaged(templates, tmp_path / "tree")
    c = command("verify", lay.parent, "--recursive")
    line = next(ln for ln in c.out if ln.startswith(f"FAILED {lay.target}: "))
    assert line.startswith(f"FAILED {lay.target}: {lay.roles['copy']}: "), line
    assert "decode failed" in line, line


def test_a_base_whose_index_does_not_open_is_called_damaged(templates: Templates, tmp_path: Path) -> None:
    lay = layouts.damaged_index(templates, tmp_path / "tree")
    c = command("verify", lay.parent, "--recursive")
    line = next(ln for ln in c.out if ln.startswith(f"FAILED {lay.target}: "))
    want = rf"base {re.escape(NAME + SUFFIX)} \(index crc \d+\) is damaged: .*index checksum mismatch"
    assert re.fullmatch(want, line.removeprefix(f"FAILED {lay.target}: ")), line


def test_a_missing_link_of_a_chain_is_called_missing(templates: Templates, tmp_path: Path) -> None:
    lay = layouts.chain_base_missing(templates, tmp_path / "tree")
    c = command("verify", lay.target, "--base", given(lay))
    want = rf"jabara: {re.escape(os.fspath(given(lay)))}: base {re.escape(NAME + SUFFIX)} \(index crc \d+\) is missing or changed"
    assert c.status == 1
    assert re.fullmatch(want, c.err.strip()), c.err


def test_beside_a_linked_checkpoint_directory_the_adapter_saves_in_full_and_resumes(
    templates: Templates, tmp_path: Path
) -> None:
    from jabara.hf import attach

    lay = layouts.symlinked_dir(templates, tmp_path / "tree")
    layouts.saved_in_step_order(lay.parent)
    new = lay.parent / f"checkpoint-{layouts.NEW}" / NAME
    trainer = layouts.hf_trainer(lay.parent, save_total_limit=2)
    trainer.__dict__["_save_checkpoint"] = lambda model, trial: layouts.write_source(new, 8)
    attach(trainer, delta="first")
    trainer.state.global_step = layouts.NEW
    trainer._save_checkpoint(trainer.model, None)
    assert layouts.bases_of(lay, new.with_name(NAME + SUFFIX)) == "full"
    assert (lay.parent / "checkpoint-1").is_symlink(), "rotation leaves a linked checkpoint directory alone"

    written = lay.root / "written" / NAME
    layouts.write_source(written, 8)
    seen: list[bytes] = []
    resume = layouts.hf_trainer(tmp_path / "resume")
    resume.__dict__["_load_from_checkpoint"] = lambda path, model=None: seen.append((Path(path) / NAME).read_bytes())
    attach(resume, delta="first")
    resume._load_from_checkpoint(os.fspath(new.parent))
    assert seen == [written.read_bytes()]


@pytest.mark.parametrize("where", ["linked checkpoint", "hidden directory", "run directory"])
def test_rotation_keeps_a_base_that_a_delta_outside_the_rotated_checkpoints_needs(
    templates: Templates, tmp_path: Path, where: str
) -> None:
    """The adapter's rotation counts and deletes only the `checkpoint-<n>` directories that are no links, but a delta
    archive elsewhere that finds its base among them keeps that checkpoint, as `decompress` would."""
    from jabara.hf import attach

    lay = first(templates, tmp_path / "tree")
    run, c3 = lay.parent, lay.roles["c3"]
    shutil.rmtree(run / "checkpoint-2")
    if where == "linked checkpoint":
        stored = move(c3.parent, lay.root / "store" / "checkpoint-3")
        symlink(c3.parent, stored)
    else:
        move(c3, (run / ".kept" if where == "hidden directory" else run) / c3.name)
        shutil.rmtree(run / "checkpoint-3")
    layouts.write_checkpoint(run / "checkpoint-4", 4)
    compress_dir(run / "checkpoint-4")
    layouts.write_source(run / "checkpoint-1" / "extra.safetensors", 5)  # not fully compressed: not the next base
    layouts.saved_in_step_order(run)
    new = run / f"checkpoint-{layouts.NEW}" / NAME
    trainer = layouts.hf_trainer(run, save_total_limit=2)
    trainer.__dict__["_save_checkpoint"] = lambda model, trial: layouts.write_source(new, 8)
    attach(trainer, delta="first")
    trainer.state.global_step = layouts.NEW
    trainer._save_checkpoint(trainer.model, None)
    assert base(lay).exists(), "checkpoint-1 holds the base of a delta archive that stays"
    assert command("verify", run, "--recursive").status == 0


def test_the_bases_of_a_base_are_found_beside_it_in_a_hidden_directory(templates: Templates, tmp_path: Path) -> None:
    """An archive's own directory is searched first, hidden or not: only other hidden directories are left out."""
    lay = layouts.previous(templates, tmp_path / "tree")
    store = lay.parent / ".store"
    move(lay.roles["c1"], store / lay.roles["c1"].name)
    c2 = move(lay.roles["c2"], store / f"step2.safetensors{SUFFIX}")
    c = command("verify", lay.target, "--base", c2)
    assert c.status == 0, c.err


def test_a_relative_parent_names_the_bases_relative(
    templates: Templates, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lay = layouts.damaged_data(templates, tmp_path / "tree")
    monkeypatch.chdir(lay.root)
    c = command("verify", "run", "--recursive")
    delta, damaged = (str(Path("run") / f"checkpoint-{n}" / (NAME + SUFFIX)) for n in (2, 1))
    assert any(ln.startswith(f"FAILED {delta}: {damaged}: ") for ln in c.out), c.out


def test_a_refusal_names_only_a_copy_of_a_base_it_is_about(templates: Templates, tmp_path: Path) -> None:
    """`decompress run/checkpoint-1` is refused for `other.safetensors.jbr`, the base of a delta in checkpoint-5,
    which has no copy. The model's archive has an intact copy under its own name, which its deltas would read, and a
    damaged one under another name, which none would read: that copy is no part of the refusal."""
    from jabara.files import compress_file

    lay = first(templates, tmp_path / "tree")
    for where, name in (("copy-a", "backup.safetensors" + SUFFIX), ("copy-b", base(lay).name)):
        (lay.parent / where).mkdir()
        shutil.copyfile(base(lay), lay.parent / where / name)
    layouts.damage_data(lay.parent / "copy-a" / ("backup.safetensors" + SUFFIX))
    other = base(lay).parent / "other.safetensors"
    layouts.write_source(other, 7, names=("x",))
    compress_file(other)
    later = lay.parent / "checkpoint-5" / other.name
    layouts.write_source(later, 8, names=("x",))
    compress_file(later, base=other.with_name(other.name + SUFFIX))
    c = command("decompress", base(lay).parent)
    assert c.status == 1
    assert later.name + SUFFIX in c.err, c.err
    assert "does not count" not in c.err, c.err


def decoy_below(lay: Layout, step: int, links: int) -> None:
    """Copies of the archive before `checkpoint-<step>` and of the `links - 1` before it, below that checkpoint
    (`layouts.copies_down`): a nearer candidate for its base whose chain breaks `links` links down."""
    layouts.copies_down(dataclasses.replace(lay, target=lay.roles[f"c{step}"], roles=dict(lay.roles)), links)


def test_a_lookup_cut_off_deep_in_a_chain_is_not_kept_for_a_shallow_one(
    templates: Templates, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asked from the top of a chain longer than the limit, the candidates for checkpoint-4's base are looked at
    near the limit, where the decoy's chain is cut off before it breaks. Asked from checkpoint-4 itself, in the same
    scan, the decoy's chain breaks within the limit: checkpoint-3's archive is the base, as a fresh scan finds."""
    lay = layouts.copy_run(templates, tmp_path / "tree", "previous", (1, 2, 3, 4, 5, 6))
    decoy_below(lay, 4, 2)
    monkeypatch.setattr("jabara.container.MAX_CHAIN", 2)
    c4 = lay.roles["c4"]
    ref = Scan().read(c4)
    assert isinstance(ref, Indexed)
    assert Scan().find(c4, ref.refs[0]) == lay.roles["c3"]
    scan = Scan()
    scan.chain(lay.roles["c6"])
    assert scan.find(c4, ref.refs[0]) == lay.roles["c3"]


def test_a_chain_longer_than_the_limit_is_refused_for_its_length_beside_a_decoy(
    templates: Templates, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A nearer candidate for checkpoint-4's base whose own base is out of reach, and the base where it was written,
    whose chain goes past the limit: the readers take the base and refuse the chain for its length, not the decoy as
    missing."""
    lay = layouts.copy_run(templates, tmp_path / "tree", "previous", (1, 2, 3, 4, 5, 6))
    decoy_below(lay, 5, 1)
    monkeypatch.setattr("jabara.container.MAX_CHAIN", 2)
    c = command("verify", lay.roles["c6"], "--base", lay.roles["c5"])
    assert c.status == 1
    assert "is more than 2 archives down a chain of bases" in c.err, c.err


def reads(scan: Scan, delta: Path, archive: Path) -> bool:
    try:
        return os.path.abspath(archive) in {os.path.abspath(b) for b in scan.chain(delta)}
    except JabaraError:
        return False


def verifies(delta: Path) -> bool:
    """Whether `delta` restores with the bases readers find for it (`--recursive` opens each archive so)."""
    try:
        with ExitStack() as stack:
            Chain(stack, Scan()).open(delta).verify()
    except JabaraError:
        return False
    return True


#: Layouts whose base `decompress` deletes today although a delta that read it then fails: known defects.
LETS_GO_TOO_EARLY = {layout for layout, entry in layouts.KNOWN_DEFECTS if entry == "cli-decompress-base"}


@pytest.mark.parametrize(
    "layout",
    [
        pytest.param(name, marks=[pytest.mark.xfail(strict=True)] if name in LETS_GO_TOO_EARLY else [])
        for name in layouts.LAYOUTS
    ],
)
def test_a_base_that_decompress_deletes_leaves_every_delta_that_read_it_readable(
    templates: Templates, tmp_path: Path, layout: str
) -> None:
    """`decompress <base>` without --keep deletes the base only when every delta that verified with it still
    verifies afterwards, with the copy it then finds."""
    lay = layouts.LAYOUTS[layout](templates, tmp_path / "tree")
    layouts.saved_in_step_order(lay.parent)
    b = lay.base
    if b is None or not b.is_file() or b.is_symlink():
        pytest.skip("no base archive to decompress")
    scan = Scan()
    deltas = [y for y in sorted(tmp_path.rglob(f"*{SUFFIX}")) if y != b and reads(scan, y, b)]
    readers = [y for y in deltas if verifies(y)]
    if command("decompress", b).status:
        return
    assert not b.exists()
    assert [y for y in readers if not verifies(y)] == []


def test_a_refusal_for_a_linked_delta_names_no_copy_that_another_delta_would_read(
    templates: Templates, tmp_path: Path
) -> None:
    """`decompress run/checkpoint-1` is refused for a linked delta archive there, which decompress leaves alone and
    which has no copy of its base within reach; the copy with damaged data in `run/checkpoint-2/sub`, which only the
    deltas of checkpoint-2 would read, is no part of that refusal."""
    lay = first(templates, tmp_path / "tree")
    stored = lay.root / "store" / ("later.safetensors" + SUFFIX)
    stored.parent.mkdir()
    shutil.copyfile(lay.roles["c2"], stored)
    symlink(base(lay).parent / stored.name, stored)
    copy = lay.parent / "checkpoint-2" / "sub" / base(lay).name
    copy.parent.mkdir()
    shutil.copyfile(base(lay), copy)
    layouts.damage_data(copy)
    c = command("decompress", base(lay).parent)
    assert c.status == 1
    assert "are linked delta archives" in c.err, c.err
    assert "does not count" not in c.err, c.err


def backup_twin(templates: Templates, root: Path, *, damaged: bool) -> Layout:
    return (layouts.backup_copy_damaged if damaged else layouts.backup_copy_intact)(templates, root)


def delete_base(lay: Layout) -> str:
    c = command("decompress", base(lay))
    return c.err if c.status else ""


def delete_directory(lay: Layout) -> str:
    c = command("decompress", base(lay).parent)
    return c.err if c.status else ""


def replace_base(lay: Layout) -> str:
    from jabara.files import compress_file

    layouts.write_source(base(lay).with_suffix(""), 7)
    try:
        compress_file(base(lay).with_suffix(""), keep=True)
    except ValueError as e:
        return str(e)
    return ""


def decompress_file_base(lay: Layout) -> str:
    try:
        decompress_file(base(lay))
    except ValueError as e:
        return str(e)
    return ""


def decompress_dir_base(lay: Layout) -> str:
    try:
        decompress_dir(base(lay).parent)
    except ValueError as e:
        return str(e)
    return ""


ACTS = [delete_base, delete_directory, replace_base, decompress_file_base, decompress_dir_base]


@pytest.mark.parametrize("act", ACTS, ids=lambda f: f.__name__)
def test_a_damaged_copy_that_the_deltas_read_first_keeps_the_base(
    templates: Templates, tmp_path: Path, act: Callable[[Layout], str]
) -> None:
    """The deltas read the copy in `run/backup` before the base, and its data is damaged: moving it away is their
    repair, so the base is kept, every archive unchanged, and the refusal names the copy and why it does not count."""
    lay = backup_twin(templates, tmp_path / "tree", damaged=True)
    before = tree(lay.root)
    message = act(lay)
    assert message, "refused"
    copy_does_not_restore(message, lay.roles["copy"])
    after = tree(lay.root)
    if act is replace_base:  # it writes the source whose archive would replace the base
        after.pop(os.path.relpath(base(lay).with_suffix(""), lay.root))
    assert after == before


@pytest.mark.parametrize("act", ACTS, ids=lambda f: f.__name__)
def test_an_intact_copy_that_the_deltas_read_first_releases_the_base_once_decoded(
    templates: Templates, tmp_path: Path, act: Callable[[Layout], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from jabara.container import Archive

    lay = backup_twin(templates, tmp_path / "tree", damaged=False)
    verified: list[str] = []
    real = Archive.verify

    def counted(self: Archive, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - Archive.verify, passed through
        verified.append(os.fspath(self.path))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Archive, "verify", counted)
    assert act(lay) == ""
    assert verified.count(os.fspath(lay.roles["copy"])) == 1, verified
    assert command("verify", lay.parent, "--recursive").status == 0


@pytest.mark.parametrize("act", [delete_directory, decompress_dir_base], ids=lambda f: f.__name__)
def test_a_copy_that_restores_only_through_an_archive_deleted_with_the_base_keeps_it(
    templates: Templates, tmp_path: Path, act: Callable[[Layout], str]
) -> None:
    """`decompress run/checkpoint-2`, or `decompress_dir` of it, deletes the base and the base of the base beside it.
    The delta would then read the copy in `run/copy`, itself a delta that stays and restores only through that base of
    the base: its chain is opened as readers would find it afterwards, so the refusal names the copy and why it does
    not restore, and every file stays as it was."""
    lay = layouts.chain_copy_root_beside_base(templates, tmp_path / "tree")
    before = tree(lay.root)
    message = act(lay)
    assert "written against archives that this would delete" in message, message
    assert ("pass keep=True" in message) is (act is decompress_dir_base), message
    copy = re.escape(os.fspath(lay.roles["copy"]))
    assert re.search(
        rf"; the copy {copy} does not count, since it does not restore: .*is missing or changed", message
    ), message
    assert tree(lay.root) == before


@pytest.mark.parametrize("damaged", [True, False], ids=["damaged copy", "intact copy"])
def test_the_adapter_rotation_keeps_the_base_unless_the_copy_read_in_its_place_restores(
    templates: Templates, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damaged: bool
) -> None:
    """`jabara.hf` with `save_total_limit=2` rotates by the guard of `decompress`: the deltas of the kept checkpoints
    read the copy in `run/backup` first, so `checkpoint-1` goes only once that copy is decoded and restores. The new
    checkpoint then verifies, at once with an intact copy, and once the damaged copy is moved away otherwise."""
    from jabara.container import Archive
    from jabara.hf import attach

    lay = backup_twin(templates, tmp_path / "tree", damaged=damaged)
    layouts.saved_in_step_order(lay.parent)
    verified: list[str] = []
    real = Archive.verify

    def counted(self: Archive, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - Archive.verify, passed through
        verified.append(os.path.abspath(self.path))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Archive, "verify", counted)
    new = lay.parent / f"checkpoint-{layouts.NEW}" / NAME
    trainer = layouts.hf_trainer(lay.parent, save_total_limit=2)
    trainer.__dict__["_save_checkpoint"] = lambda model, trial: layouts.write_source(new, 8)
    attach(trainer, delta="first")
    trainer.state.global_step = layouts.NEW
    trainer._save_checkpoint(trainer.model, None)
    assert base(lay).exists() is damaged
    assert verified.count(os.path.abspath(lay.roles["copy"])) == 1, verified
    if damaged:
        move(lay.roles["copy"], lay.root / "moved-away" / lay.roles["copy"].name)
    assert command("verify", lay.parent, "--recursive").status == 0


@pytest.mark.parametrize(
    "layout", ["damaged-data", "split-part-damaged", "two-copies-original-damaged", "renamed-copy-original-damaged"]
)
def test_a_base_with_damaged_chunks_does_not_stop_training(templates: Templates, tmp_path: Path, layout: str) -> None:
    """The save writes that checkpoint in full and names the damaged base once; the next one is a delta again."""
    from jabara.errors import DamagedBaseWarning
    from jabara.hf import attach

    lay = layouts.LAYOUTS[layout](templates, tmp_path / "tree")
    layouts.saved_in_step_order(lay.parent)
    trainer = layouts.hf_trainer(lay.parent, save_total_limit=3)
    step = {"n": layouts.NEW}
    written = {s: lay.root / "written" / str(s) / NAME for s in (layouts.NEW, layouts.NEW + 1)}
    for s, path in written.items():
        layouts.write_source(path, s % 97)

    def saved() -> Path:
        return lay.parent / f"checkpoint-{step['n']}"

    trainer.__dict__["_save_checkpoint"] = lambda model, trial: shutil.copytree(written[step["n"]].parent, saved())
    attach(trainer, delta="first")

    trainer.state.global_step = step["n"]
    with pytest.warns(DamagedBaseWarning) as caught:
        trainer._save_checkpoint(trainer.model, None)
    assert len(caught) == 1
    message = str(caught[0].message)
    assert message.startswith(
        f"{saved()}: written in full, not as a delta, because its base {base(lay).parent} is damaged: "
    )
    assert message.endswith(
        f". {base(lay).parent} and the checkpoints written as deltas against it cannot be restored from their "
        "archives; the later checkpoints do not depend on it"
    )
    first_save = saved()
    assert sorted(p.name for p in first_save.iterdir()) == [NAME + SUFFIX]  # nothing partial, original deleted
    assert layouts.bases_of(lay, first_save / (NAME + SUFFIX)) == "full"

    step["n"] += 1
    trainer.state.global_step = step["n"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", DamagedBaseWarning)
        trainer._save_checkpoint(trainer.model, None)
    with Archive.open(saved() / (NAME + SUFFIX)) as second, Archive.open(first_save / (NAME + SUFFIX)) as full:
        assert [r.index_crc for r in second.index.base_refs()] == [full.index_crc]

    seen: list[bytes] = []
    resume = layouts.hf_trainer(tmp_path / "resume")
    resume.__dict__["_load_from_checkpoint"] = lambda path, model=None: seen.append((Path(path) / NAME).read_bytes())
    attach(resume, delta="first")
    resume._load_from_checkpoint(os.fspath(first_save))
    resume._load_from_checkpoint(os.fspath(saved()))
    assert seen == [written[layouts.NEW].read_bytes(), written[layouts.NEW + 1].read_bytes()]


def failing(monkeypatch: pytest.MonkeyPatch, call: int, failure: BaseException) -> None:
    """Make the `call`-th `write_archive` raise `failure` and let every other one run. A checkpoint of one file takes
    one call per attempt: the first against the base, the second the full rewrite."""
    from jabara.container import write_archive as real

    calls = [0]

    def write_archive(*args: Any, **kwargs: Any) -> object:  # noqa: ANN401 - write_archive's own arguments
        calls[0] += 1
        if calls[0] == call:
            raise failure
        return real(*args, **kwargs)

    monkeypatch.setattr("jabara.files.write_archive", write_archive)


def saving(lay: Layout) -> Any:  # noqa: ANN401 - a transformers Trainer, imported lazily
    """A trainer of the layout's run, attached with `delta="first"` as a new training process attaches it, whose save
    writes `model.safetensors` into `checkpoint-<global_step>` as the Trainer would (`written`)."""
    from jabara.hf import attach

    layouts.saved_in_step_order(lay.parent)
    trainer = layouts.hf_trainer(lay.parent, save_total_limit=3)
    trainer.__dict__["_save_checkpoint"] = lambda model, trial: layouts.write_source(
        lay.parent / f"checkpoint-{trainer.state.global_step}" / NAME, trainer.state.global_step % 97
    )
    attach(trainer, delta="first")
    return trainer


def written(lay: Layout, step: int) -> bytes:
    """The bytes the save of `saving` writes at `step`."""
    path = lay.root / "written" / str(step) / NAME
    layouts.write_source(path, step % 97)
    return path.read_bytes()


def damaged_base_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    from jabara.errors import DamagedBaseWarning

    return [str(w.message) for w in caught if issubclass(w.category, DamagedBaseWarning)]


def files_in(directory: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir())}


@pytest.mark.parametrize(
    ("layout", "failure"),
    [
        pytest.param("damaged-data", lambda: OSError(errno.ENOSPC, "No space left on device"), id="damaged-disk-full"),
        pytest.param("damaged-data", KeyboardInterrupt, id="damaged-interrupt"),
        pytest.param("damaged-data", MemoryError, id="damaged-out-of-memory"),
        pytest.param("first", lambda: ChecksumError("a new chunk does not decode"), id="intact-checksum"),
    ],
)
def test_only_a_checksum_error_of_a_damaged_base_writes_the_checkpoint_in_full(
    templates: Templates,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
    failure: Callable[[], BaseException],
) -> None:
    """Any other failure of the attempt against the base propagates, with no warning and every original as the
    Trainer wrote it: a full disk, an interrupt, or running out of memory with a damaged base, and a checksum error
    with an intact one. Only that attempt fails, so a full rewrite after it would succeed and hide the failure."""
    lay = layouts.LAYOUTS[layout](templates, tmp_path / "tree")
    trainer = saving(lay)
    trainer.state.global_step = layouts.NEW
    error = failure()
    failing(monkeypatch, 1, error)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(type(error)) as raised:
            trainer._save_checkpoint(trainer.model, None)
    assert raised.value is error
    assert damaged_base_warnings(caught) == []
    assert files_in(lay.parent / f"checkpoint-{layouts.NEW}") == {NAME: written(lay, layouts.NEW)}


def test_a_full_rewrite_that_fails_warns_nothing_and_the_next_save_tries_again(
    templates: Templates, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The warning follows the full write: when that write fails, its error propagates, every original stays, nothing
    is said and nothing is recorded, so the next save tries the base again, writes in full, and warns then."""
    lay = layouts.damaged_data(templates, tmp_path / "tree")
    trainer = saving(lay)
    trainer.state.global_step = layouts.NEW
    error = OSError(errno.ENOSPC, "No space left on device")
    failing(monkeypatch, 2, error)  # the first attempt fails on the damaged base, the rewrite on the disk
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(OSError, match="No space left on device") as raised:
            trainer._save_checkpoint(trainer.model, None)
    assert raised.value is error
    assert damaged_base_warnings(caught) == []
    assert files_in(lay.parent / f"checkpoint-{layouts.NEW}") == {NAME: written(lay, layouts.NEW)}

    trainer.state.global_step = layouts.NEW + 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer._save_checkpoint(trainer.model, None)
    assert len(damaged_base_warnings(caught)) == 1
    full = lay.parent / f"checkpoint-{layouts.NEW + 1}" / (NAME + SUFFIX)
    assert sorted(p.name for p in full.parent.iterdir()) == [full.name]
    assert layouts.bases_of(lay, full) == "full"


def test_a_resumed_run_tries_a_damaged_base_once_more(templates: Templates, tmp_path: Path) -> None:
    """The bases found damaged are remembered by the attachment, so once per training process: a resumed run attaches
    again, tries the damaged base at its first save, writes that checkpoint in full and warns once more, and then
    writes against a full checkpoint."""
    lay = layouts.damaged_data(templates, tmp_path / "tree")
    first_run = saving(lay)
    first_run.state.global_step = layouts.NEW
    with pytest.warns(DamagedBaseWarning):
        first_run._save_checkpoint(first_run.model, None)

    resumed = saving(lay)
    saved: dict[int, tuple[Path, list[str]]] = {}
    for step in (layouts.NEW + 1, layouts.NEW + 2):
        resumed.state.global_step = step
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            resumed._save_checkpoint(resumed.model, None)
        saved[step] = (lay.parent / f"checkpoint-{step}" / (NAME + SUFFIX), damaged_base_warnings(caught))
    assert [len(said) for _, said in saved.values()] == [1, 0]
    assert layouts.bases_of(lay, saved[layouts.NEW + 1][0]) == "full"
    with (
        Archive.open(saved[layouts.NEW + 2][0]) as later,
        Archive.open(lay.parent / f"checkpoint-{layouts.NEW}" / (NAME + SUFFIX)) as full,
    ):
        assert [r.index_crc for r in later.index.base_refs()] == [full.index_crc]


def test_the_full_save_starts_after_the_failed_one_let_go_of_every_file(
    templates: Templates, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows refuses to delete or replace a file that is still open or mapped, so the full save after a damaged
    base must start with nothing of the failed attempt open: no temporary file left, no handle or map of any file of
    the run (a traceback kept alive would hold the failed attempt's frames, and with them its map of the original)."""
    psutil = pytest.importorskip("psutil")
    from jabara import hf
    from jabara.errors import DamagedBaseWarning

    lay = layouts.damaged_data(templates, tmp_path / "tree")
    layouts.saved_in_step_order(lay.parent)
    run = os.path.realpath(lay.parent)
    held: list[list[str]] = []
    real = compress_dir

    def recording(directory: str, **kwargs: Any) -> object:  # noqa: ANN401 - compress_dir's own keywords
        if kwargs.get("base") is None:  # the full save
            process = psutil.Process()
            paths = [f.path for f in process.open_files()]
            with contextlib.suppress(AttributeError, psutil.AccessDenied):  # memory maps: Linux and Windows
                paths += [m.path for m in process.memory_maps()]
            held.append([p for p in paths if os.path.realpath(p).startswith(run)])
            held.append([str(p) for p in Path(directory).glob("*.tmp")])
        return real(directory, **kwargs)

    monkeypatch.setattr(hf, "compress_dir", recording)
    new = lay.parent / f"checkpoint-{layouts.NEW}" / NAME
    trainer = layouts.hf_trainer(lay.parent, save_total_limit=3)
    trainer.__dict__["_save_checkpoint"] = lambda model, trial: layouts.write_source(new, 8)
    hf.attach(trainer, delta="first")
    trainer.state.global_step = layouts.NEW
    with pytest.warns(DamagedBaseWarning):
        trainer._save_checkpoint(trainer.model, None)
    assert held == [[], []]


# --- the library functions guard as the command does ----------------------------------------------------------------


def tree(root: Path) -> dict[str, bytes]:
    return {os.path.relpath(p, root): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


DELETES: dict[str, Callable[[Layout], object]] = {
    "decompress_file": lambda lay: decompress_file(base(lay)),
    "decompress_dir": lambda lay: decompress_dir(base(lay).parent, base=base(lay).parent),
    "decompress_dir jobs=2": lambda lay: decompress_dir(base(lay).parent, base=base(lay).parent, jobs=2),
}
COMMANDS: dict[str, Callable[[Layout], layouts.Command]] = {
    "decompress_file": lambda lay: command("decompress", base(lay)),
    "decompress_dir": lambda lay: command("decompress", base(lay).parent, "--base", base(lay).parent),
    "decompress_dir jobs=2": lambda lay: command(
        "decompress", base(lay).parent, "--base", base(lay).parent, "--jobs", "2"
    ),
}


@pytest.mark.parametrize("call", DELETES)
@pytest.mark.parametrize("where", ["beside-target", "first", "base-in-parent"], ids=["beside", "sibling", "parent"])
def test_the_library_refuses_to_delete_a_base_as_the_command_does(
    templates: Templates, tmp_path: Path, where: str, call: str
) -> None:
    """A delta archive beside the base, in a sibling checkpoint, or below the parent that holds the base keeps it:
    with the command's exception and message, the way out spelled for Python, and every file as it was."""
    lay = layouts.LAYOUTS[where](templates, tmp_path / "lib")
    before = tree(lay.root)
    with pytest.raises(ValueError, match="written against archives that this would delete") as e:
        DELETES[call](lay)
    assert tree(lay.root) == before
    c = COMMANDS[call](layouts.LAYOUTS[where](templates, tmp_path / "cli"))
    assert c.status == 1
    want = c.err.strip().removeprefix("jabara: ").replace(os.fspath(tmp_path / "cli"), os.fspath(tmp_path / "lib"))
    assert want.endswith("decompress those first, or pass --keep")
    assert str(e.value) == want.removesuffix("--keep") + "keep=True"


def test_the_library_spells_the_way_out_for_a_linked_delta_it_leaves_alone(
    templates: Templates, tmp_path: Path
) -> None:
    """The base moved beside a delta that is a link: `decompress_dir` of that directory leaves the link alone, so it
    keeps the base whatever the order, with the command's message and `keep=True` as the way out."""
    lay = layouts.LAYOUTS["linked-delta-beside-base"](templates, tmp_path / "lib")
    before = tree(lay.root)
    with pytest.raises(ValueError, match="nothing was restored") as e:
        decompress_dir(lay.target.parent, base=lay.given)
    assert str(e.value).endswith("nothing was restored; pass keep=True")
    assert tree(lay.root) == before
    cli = layouts.LAYOUTS["linked-delta-beside-base"](templates, tmp_path / "cli")
    c = command("decompress", cli.target.parent, *layouts.with_base(cli))
    assert c.status == 1
    want = c.err.strip().removeprefix("jabara: ").replace(os.fspath(tmp_path / "cli"), os.fspath(tmp_path / "lib"))
    assert want.endswith("nothing was restored; pass --keep")
    assert str(e.value) == want.removesuffix("--keep") + "keep=True"


@pytest.mark.parametrize("call", ["decompress_file", "decompress_dir"])
def test_the_library_deletes_nothing_with_keep_so_it_does_not_refuse(
    templates: Templates, tmp_path: Path, call: str
) -> None:
    lay = first(templates, tmp_path / "tree")
    if call == "decompress_file":
        decompress_file(base(lay), keep=True)
    else:
        decompress_dir(base(lay).parent, keep=True)
    assert base(lay).with_suffix("").exists()
    assert command("verify", lay.parent, "--recursive").status == 0


def test_decompress_dir_restores_a_base_with_the_deltas_beside_it_in_one_call(tmp_path: Path) -> None:
    (d := tmp_path / "ckpt").mkdir()
    layouts.write_source(d / "a.safetensors", 1)
    layouts.write_source(d / "b.safetensors", 2)
    want = tree(d)
    compress_file(d / "a.safetensors")
    compress_file(d / "b.safetensors", base=d / f"a.safetensors{SUFFIX}")
    assert decompress_dir(d, base=d) == [d / "a.safetensors", d / "b.safetensors"]
    assert tree(d) == want


@pytest.mark.parametrize("copy", ["intact", "damaged"])
def test_a_copy_that_restores_lifts_the_library_refusal_and_a_damaged_one_does_not(
    templates: Templates, tmp_path: Path, copy: str
) -> None:
    lay = (layouts.two_copies if copy == "intact" else layouts.two_copies_copy_damaged)(templates, tmp_path / "tree")
    if copy == "intact":
        decompress_file(base(lay))
        assert not base(lay).exists()
        assert command("verify", lay.parent, "--recursive").status == 0
        return
    before = tree(lay.root)
    with pytest.raises(ValueError, match="written against archives that this would delete") as e:
        decompress_file(base(lay))
    copy_does_not_restore(str(e.value), lay.roles["copy"])
    assert tree(lay.root) == before


@pytest.mark.parametrize("stop", [1, 2])
def test_an_interrupted_decompress_dir_leaves_no_delta_without_its_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: int
) -> None:
    """The archives are deleted once every file is restored, a delta archive before its base: a stop between two
    deletes leaves a base whose delta is gone, never a delta whose base is gone."""
    from jabara import parts

    (d := tmp_path / "ckpt").mkdir()
    for name, step in (("a", 1), ("b", 2), ("c", 3)):
        layouts.write_source(d / f"{name}.safetensors", step)
    compress_file(d / "a.safetensors")  # a chain in one directory: c against b, b against a
    compress_file(d / "b.safetensors", base=d / f"a.safetensors{SUFFIX}")
    compress_file(d / "c.safetensors", base=d / f"b.safetensors{SUFFIX}")
    removed: list[str] = []
    remove = parts.remove

    def stop_after(path: Path) -> None:
        remove(path)
        removed.append(path.name)
        if len(removed) == stop:
            raise KeyboardInterrupt

    monkeypatch.setattr(parts, "remove", stop_after)
    with pytest.raises(KeyboardInterrupt):
        decompress_dir(d, base=d)
    assert removed == [f"c.safetensors{SUFFIX}", f"b.safetensors{SUFFIX}"][:stop]
    left = sorted(p.name for p in d.glob(f"*{SUFFIX}"))
    assert left == [f"a.safetensors{SUFFIX}", f"b.safetensors{SUFFIX}"][: 3 - stop]
    assert command("verify", d, "--base", d).status == 0


@pytest.mark.parametrize("stop", [1, 2])
def test_an_interrupted_decompress_dir_of_a_base_read_through_a_copy_leaves_every_delta_readable(
    templates: Templates, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: int
) -> None:
    """The deltas of the run read the intact copy in `run/backup`, so `decompress_dir` of `checkpoint-1`, whose two
    archives are full, may delete the base: a stop after either delete leaves every delta readable."""
    from jabara import parts

    lay = backup_twin(templates, tmp_path / "tree", damaged=False)
    removed: list[str] = []
    remove = parts.remove

    def stop_after(path: Path) -> None:
        remove(path)
        removed.append(path.name)
        if len(removed) == stop:
            raise KeyboardInterrupt

    monkeypatch.setattr(parts, "remove", stop_after)
    with pytest.raises(KeyboardInterrupt):
        decompress_dir(base(lay).parent)
    assert removed == [base(lay).name, f"pytorch_model.bin{SUFFIX}"][:stop]
    deltas = [y for y in lay.root.rglob(f"*{SUFFIX}") if isinstance(i := Scan().read(y), Indexed) and i.refs]
    assert len(deltas) == 4
    assert all(verifies(y) for y in deltas)
