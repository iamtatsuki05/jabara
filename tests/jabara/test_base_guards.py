"""What protects a base archive and what a missing or damaged one is called, beyond the layouts of
`test_base_discovery_layouts`: a delta that finds its base from a directory the layouts do not use (below the base's
directory, in a hidden one, through a linked one), a copy that does not serve, the messages, and `jabara.hf` beside a
linked checkpoint directory. The layouts are built with that module's helpers."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import pytest

from jabara.files import SUFFIX, compress_dir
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


@pytest.mark.xfail(strict=True, reason="a refusal does not yet name a copy that fails its check")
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
