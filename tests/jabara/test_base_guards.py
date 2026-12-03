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

from jabara.files import SUFFIX
from tests.jabara import test_base_discovery_layouts as layouts
from tests.jabara.test_base_discovery_layouts import NAME, Layout, Templates, command, first, move, symlink

ONE_RULE = pytest.mark.xfail(strict=True, reason="the one base rule is the next commit")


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


def refused_and_kept(lay: Layout) -> None:
    before = lay.base.read_bytes()
    c = command("decompress", lay.base)
    assert c.status == 1
    assert "written against archives that this would delete" in c.err
    assert lay.base.read_bytes() == before
    assert not lay.base.with_suffix("").exists()


@ONE_RULE
def test_a_delta_below_the_base_keeps_it(templates: Templates, tmp_path: Path) -> None:
    lay = only_c3_needs_the_base(templates, tmp_path / "tree")
    move(lay.target, lay.base.parent / "sub" / NAME)  # it finds its base in its parent, the base's directory
    refused_and_kept(lay)


@ONE_RULE
def test_a_delta_in_a_hidden_directory_keeps_its_base(templates: Templates, tmp_path: Path) -> None:
    lay = only_c3_needs_the_base(templates, tmp_path / "tree")
    move(lay.target, lay.parent / ".kept" / NAME)  # guards may protect more than readers find
    refused_and_kept(lay)


@ONE_RULE
def test_a_delta_through_a_linked_directory_keeps_its_base(templates: Templates, tmp_path: Path) -> None:
    lay = only_c3_needs_the_base(templates, tmp_path / "tree")
    symlink(lay.parent / "linked", lay.target.parent)
    refused_and_kept(lay)


def test_a_copy_in_a_hidden_directory_does_not_lift_the_protection(templates: Templates, tmp_path: Path) -> None:
    """The deltas would not find it there, so the base it copies stays protected."""
    lay = first(templates, tmp_path / "tree")
    copy = lay.parent / ".backup" / lay.base.name
    copy.parent.mkdir()
    shutil.copyfile(lay.base, copy)
    refused_and_kept(lay)


@ONE_RULE
def test_a_base_whose_index_does_not_open_is_called_damaged(templates: Templates, tmp_path: Path) -> None:
    lay = layouts.damaged_index(templates, tmp_path / "tree")
    c = command("verify", lay.parent, "--recursive")
    line = next(ln for ln in c.out if ln.startswith(f"FAILED {lay.target}: "))
    want = rf"base {re.escape(NAME + SUFFIX)} \(index crc \d+\) is damaged: .*index checksum mismatch"
    assert re.fullmatch(want, line.removeprefix(f"FAILED {lay.target}: ")), line


@ONE_RULE
def test_a_missing_link_of_a_chain_is_called_missing(templates: Templates, tmp_path: Path) -> None:
    lay = layouts.chain_base_missing(templates, tmp_path / "tree")
    c = command("verify", lay.target, "--base", lay.given)
    want = rf"jabara: {re.escape(os.fspath(lay.given))}: base {re.escape(NAME + SUFFIX)} \(index crc \d+\) is missing or changed"
    assert c.status == 1
    assert re.fullmatch(want, c.err.strip()), c.err


@ONE_RULE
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
