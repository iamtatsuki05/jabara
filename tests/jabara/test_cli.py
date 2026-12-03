from __future__ import annotations

import argparse
import hashlib
import inspect
import os
import re
import shutil
import subprocess
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from pydantic import TypeAdapter
from safetensors.torch import load_file, save_file

from jabara import cli
from jabara.assign import Assigner
from jabara.bench import BenchReport, BenchRow, candidates_for
from jabara.cli import Listing, _row_line, main
from jabara.container import Archive
from jabara.errors import LinkLeftAloneWarning
from jabara.files import compress_dir, compress_file, decompress_dir, decompress_file
from jabara.parts import continuation_paths, part_path
from jabara.schemas import WeightsSchema
from jabara.torch import save_state
from tests.jabara.statecmp import assert_same_state
from tests.jabara.test_files import (
    link,
    linked_checkpoint,
    on_disk,
    write_metadata_named_data_offsets,
    write_safetensors_file,
)
from tests.jabara.test_torch import stepped

Capture = pytest.CaptureFixture[str]
LISTINGS = TypeAdapter(list[Listing])


def run(*argv: str) -> None:
    main(list(argv))


def fails(capsys: Capture, *argv: str, code: int = 1) -> str:
    """Run a command that must exit with `code`, and return its standard error."""
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        run(*argv)
    captured = capsys.readouterr()
    assert exc.value.code == code
    assert captured.out == ""
    return captured.err


def fails_in_one_line(capsys: Capture, *argv: str) -> str:
    err = fails(capsys, *argv)
    assert err.startswith("jabara: ")
    assert len(err.splitlines()) == 1
    return err


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def model(tmp_path: Path) -> Path:
    p = tmp_path / "model.safetensors"
    write_safetensors_file(p)
    return p


def changed_copy(src: Path, dst: Path) -> None:
    tensors = load_file(str(src))
    tensors["w"][0] += 1.0
    tensors["x"] = torch.ones(3)
    save_file(tensors, str(dst), metadata={"format": "pt"})


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    """An old and a new checkpoint, the old one compressed: (new safetensors file, old archive)."""
    old, new = tmp_path / "old" / "model.safetensors", tmp_path / "new" / "model.safetensors"
    old.parent.mkdir()
    new.parent.mkdir()
    write_safetensors_file(old)
    changed_copy(old, new)
    run("compress", str(old))
    return new, Path(str(old) + ".jbr")


# --- round trips ---


def test_safetensors_round_trip_is_byte_identical(model: Path, capsys: Capture) -> None:
    digest = sha(model)
    run("compress", str(model))
    assert capsys.readouterr().out.startswith(f"{model}.jbr: ")
    assert not model.exists()
    run("decompress", f"{model}.jbr")
    assert capsys.readouterr().out.strip() == str(model)
    assert sha(model) == digest
    assert not Path(f"{model}.jbr").exists()


def test_keep_leaves_the_input(model: Path) -> None:
    run("compress", str(model), "--keep", "--threads", "2")
    assert model.exists()
    assert Path(f"{model}.jbr").exists()
    model.unlink()
    run("decompress", f"{model}.jbr", "--keep", "--threads", "2")
    assert model.exists()
    assert Path(f"{model}.jbr").exists()


def test_optimizer_round_trip_restores_an_equal_state(tmp_path: Path) -> None:
    path = tmp_path / "optimizer.pt"
    state = stepped("adamw").state_dict()
    torch.save(state, path)
    run("compress", str(path))
    assert not path.exists()
    run("decompress", f"{path}.jbr")
    assert_same_state(torch.load(path, weights_only=True), state)


def test_directory_round_trip(tmp_path: Path, model: Path) -> None:
    torch.save(stepped("adamw").state_dict(), tmp_path / "optimizer.pt")
    (tmp_path / "config.json").write_text("{}")
    digest = sha(model)
    run("compress", str(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json", "model.safetensors.jbr", "optimizer.pt.jbr"]
    run("decompress", str(tmp_path))
    assert sha(model) == digest
    assert (tmp_path / "optimizer.pt").exists()


def test_compress_directory_keep(model: Path) -> None:
    run("compress", str(model.parent), "--keep")
    assert model.exists()
    assert Path(f"{model}.jbr").exists()


def test_sizes_are_reported_as_stored_over_raw(model: Path, capsys: Capture) -> None:
    run("compress", str(model), "--keep")
    with Archive.open(f"{model}.jbr") as archive:
        raw = sum(t.raw_bytes for t in archive.stats())
        stored = sum(t.stored_bytes for t in archive.stats())
    share = f"({100 * stored / raw:.1f}% of original)"
    assert f"{raw} -> {stored} bytes {share}" in capsys.readouterr().out
    run("ls", f"{model}.jbr")
    assert share in capsys.readouterr().out.splitlines()[0]


# --- base ---


def test_base_round_trip(pair: tuple[Path, Path], capsys: Capture) -> None:
    new, base = pair
    digest = sha(new)
    run("compress", str(new), "--base", str(base))
    run("decompress", f"{new}.jbr", "--base", str(base))
    assert sha(new) == digest


def test_base_codecs_are_chosen_per_tensor(pair: tuple[Path, Path], capsys: Capture) -> None:
    new, base = pair
    run("compress", str(new), "--base", str(base))
    capsys.readouterr()
    run("ls", f"{new}.jbr", "--json")
    (listing,) = LISTINGS.validate_json(capsys.readouterr().out)
    codecs = {t.meta.name: t.codec for t in listing.tensors}
    assert codecs["w"] == "xor-delta/1"
    assert codecs["x"] == "bytegroup-zstd/1"


def test_optimizer_round_trip_with_base(tmp_path: Path) -> None:
    old, new = tmp_path / "old" / "optimizer.pt", tmp_path / "new" / "optimizer.pt"
    old.parent.mkdir()
    new.parent.mkdir()
    state = stepped("adamw").state_dict()
    torch.save(state, old)
    state["state"][0]["exp_avg"] = state["state"][0]["exp_avg"] + 1
    torch.save(state, new)
    run("compress", str(old))
    run("compress", str(new), "--base", f"{old}.jbr")
    run("decompress", f"{new}.jbr", "--base", f"{old}.jbr")
    assert_same_state(torch.load(new, weights_only=True), state)


def test_decompress_without_base_names_the_problem(pair: tuple[Path, Path], capsys: Capture) -> None:
    new, base = pair
    run("compress", str(new), "--base", str(base))
    err = fails_in_one_line(capsys, "decompress", f"{new}.jbr")
    assert "base" in err
    assert not new.exists()
    assert Path(f"{new}.jbr").exists()


def test_decompress_with_the_wrong_base(pair: tuple[Path, Path], tmp_path: Path, capsys: Capture) -> None:
    new, base = pair
    run("compress", str(new), "--base", str(base))
    other = tmp_path / "other.safetensors"
    save_file({"w": torch.ones(64, 32)}, str(other))
    run("compress", str(other))
    err = fails_in_one_line(capsys, "decompress", f"{new}.jbr", "--base", f"{other}.jbr")
    assert "base" in err
    assert not new.exists()


def test_compress_with_a_missing_base(model: Path, tmp_path: Path, capsys: Capture) -> None:
    fails_in_one_line(capsys, "compress", str(model), "--base", str(tmp_path / "nope.jbr"))
    assert model.exists()


def test_compress_with_the_archive_itself_as_base(model: Path, capsys: Capture) -> None:
    run("compress", str(model), "--keep")
    fails_in_one_line(capsys, "compress", str(model), "--base", f"{model}.jbr")
    assert model.exists()


def test_verify_with_base(pair: tuple[Path, Path], capsys: Capture) -> None:
    new, base = pair
    run("compress", str(new), "--base", str(base))
    capsys.readouterr()
    assert "base" in fails_in_one_line(capsys, "verify", f"{new}.jbr")
    run("verify", f"{new}.jbr", "--base", str(base))
    assert capsys.readouterr().out == f"ok {new}.jbr\n"


def test_verify_takes_the_base_as_an_archive_or_its_directory(pair: tuple[Path, Path], capsys: Capture) -> None:
    new, base = pair
    run("compress", str(new.parent), "--base", str(base))
    capsys.readouterr()
    for given in (base, base.parent):
        run("verify", str(new.parent), "--base", str(given))
        assert capsys.readouterr().out == f"ok {new}.jbr\n"


# --- ls, verify, export-weights, codecs ---


def test_ls_text(model: Path, capsys: Capture) -> None:
    run("compress", str(model))
    capsys.readouterr()
    run("ls", f"{model}.jbr")
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(f"{model}.jbr: 4 tensors, ")
    assert "% of original)" in lines[0]
    assert len(lines) == 5
    assert any(ln.startswith("  w float32 [64, 32] weight ") for ln in lines[1:])


def test_ls_json_is_only_the_models(model: Path, capsys: Capture) -> None:
    run("compress", str(model))
    capsys.readouterr()
    run("ls", f"{model}.jbr", "--json")
    listings = LISTINGS.validate_json(capsys.readouterr().out)
    assert [x.path for x in listings] == [f"{model}.jbr"]
    assert {t.meta.name for t in listings[0].tensors} == {"w", "b", "e", "s"}


def test_ls_and_verify_on_a_directory(tmp_path: Path, model: Path, capsys: Capture) -> None:
    other = tmp_path / "other.safetensors"
    save_file({"a": torch.ones(4)}, str(other))
    run("compress", str(tmp_path))
    capsys.readouterr()
    run("ls", str(tmp_path))
    assert len([ln for ln in capsys.readouterr().out.splitlines() if not ln.startswith("  ")]) == 2
    run("verify", str(tmp_path))
    assert capsys.readouterr().out.splitlines() == [
        f"ok {tmp_path / 'model.safetensors.jbr'}",
        f"ok {tmp_path / 'other.safetensors.jbr'}",
    ]


def test_verify_catches_a_corrupted_archive(model: Path, capsys: Capture) -> None:
    run("compress", str(model))
    archive = Path(f"{model}.jbr")
    blob = bytearray(archive.read_bytes())
    blob[20] ^= 0xFF
    archive.write_bytes(blob)
    fails_in_one_line(capsys, "verify", str(archive))


def test_export_weights_of_a_safetensors_archive_is_the_original(model: Path, tmp_path: Path) -> None:
    digest = sha(model)
    run("compress", str(model))
    out = tmp_path / "exported.safetensors"
    run("export-weights", f"{model}.jbr", str(out))
    assert sha(out) == digest


def test_safetensors_with_data_offsets_in_its_metadata_comes_back_from_each_command(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    src = checkpoint / "model.safetensors"
    write_metadata_named_data_offsets(src)
    digest = sha(src)
    run("compress", str(checkpoint))
    run("verify", str(checkpoint))
    run("export-weights", f"{src}.jbr", str(tmp_path / "exported.safetensors"))
    assert sha(tmp_path / "exported.safetensors") == digest
    run("decompress", str(checkpoint))
    assert sha(src) == digest


def test_export_weights_of_a_state_archive(tmp_path: Path) -> None:
    w = torch.randn(2, 3)
    save_state({"w": w}, tmp_path / "w.jbr", schema=WeightsSchema())
    run("export-weights", str(tmp_path / "w.jbr"), str(tmp_path / "w.safetensors"))
    assert torch.equal(load_file(str(tmp_path / "w.safetensors"))["w"], w)


def test_export_weights_refuses_to_overwrite_the_archive(model: Path, capsys: Capture) -> None:
    run("compress", str(model))
    archive = Path(f"{model}.jbr")
    digest = sha(archive)
    assert "archive itself" in fails_in_one_line(capsys, "export-weights", str(archive), str(archive))
    assert sha(archive) == digest


def test_export_weights_refuses_to_overwrite_an_existing_file(model: Path, tmp_path: Path, capsys: Capture) -> None:
    run("compress", str(model), "--keep")
    out = tmp_path / "other.safetensors"
    save_file({"a": torch.ones(4)}, str(out))
    digest = sha(out)
    assert "already exists" in fails_in_one_line(capsys, "export-weights", f"{model}.jbr", str(out))
    assert sha(out) == digest


def test_export_weights_of_a_file_that_is_not_an_archive(model: Path, tmp_path: Path, capsys: Capture) -> None:
    fails_in_one_line(capsys, "export-weights", str(model), str(tmp_path / "out.safetensors"))
    assert not (tmp_path / "out.safetensors").exists()


def test_codecs_lists_one_id_per_line(capsys: Capture) -> None:
    run("codecs")
    ids = capsys.readouterr().out.splitlines()
    assert {"raw/1", "zstd/1", "xor-delta/1"} <= set(ids)


# --- hostile and malformed input ---


@pytest.mark.parametrize(
    ("command", "name"),
    [
        ("compress", "missing.safetensors"),
        ("decompress", "missing.safetensors.jbr"),
        ("ls", "missing.jbr"),
        ("verify", "missing.jbr"),
        ("export-weights", "missing.jbr"),
        ("bench", "missing.safetensors"),
    ],
)
def test_a_path_that_does_not_exist(tmp_path: Path, capsys: Capture, command: str, name: str) -> None:
    extra = [str(tmp_path / "out.safetensors")] if command == "export-weights" else []
    fails_in_one_line(capsys, command, str(tmp_path / name), *extra)


def test_compress_refuses_an_archive(model: Path, capsys: Capture) -> None:
    run("compress", str(model), "--keep")
    archive = Path(f"{model}.jbr")
    digest = sha(archive)
    fails_in_one_line(capsys, "compress", str(archive))
    assert sha(archive) == digest
    assert not Path(f"{archive}.jbr").exists()


def test_compress_refuses_an_unknown_file_type(tmp_path: Path, capsys: Capture) -> None:
    p = tmp_path / "notes.txt"
    p.write_text("x")
    fails_in_one_line(capsys, "compress", str(p))
    assert p.read_text() == "x"


@pytest.mark.parametrize("command", ["ls", "verify", "decompress", "bench"])
def test_commands_refuse_a_non_archive(model: Path, tmp_path: Path, capsys: Capture, command: str) -> None:
    fake = tmp_path / "fake.safetensors.jbr"
    fake.write_bytes(b"not an archive" * 10)
    fails_in_one_line(capsys, command, str(fake))
    assert fake.exists()
    assert not (tmp_path / "fake.safetensors").exists()


def test_decompress_refuses_a_file_that_is_not_an_archive_name(model: Path, capsys: Capture) -> None:
    fails_in_one_line(capsys, "decompress", str(model))
    assert model.exists()


def test_decompress_refuses_to_overwrite(model: Path, capsys: Capture) -> None:
    run("compress", str(model), "--keep")
    digest = sha(model)
    fails_in_one_line(capsys, "decompress", f"{model}.jbr")
    assert sha(model) == digest


def pair_advice(file: Path, base: Path | None = None) -> str:
    check = f"--base {base} {file}" if base else f"{file}, with --base for a delta archive"
    return (
        f"jabara: {file.parent}: holds both {file.name} and {file.name}.jbr, which may differ; nothing was changed; to "
        f"see which to keep, run jabara compress --dry-run --keep {check}\n"
    )


@pytest.mark.parametrize(
    "argv",
    [["compress"], ["compress", "--dry-run"], ["compress", "FILE"], ["decompress"], ["bench"]],
    ids=" ".join,
)
def test_a_file_beside_its_archive_is_refused_with_the_command_that_tells_which_to_keep(
    tmp_path: Path, capsys: Capture, argv: list[str]
) -> None:
    # Either may be the good copy (the file a later save, the archive damaged), so the refusal names neither to remove.
    for name in ("a", "b"):
        write_safetensors_file(tmp_path / f"{name}.safetensors")
    pair = tmp_path / "a.safetensors"
    run("compress", str(pair), "--keep")
    before = {p.name: sha(p) for p in tmp_path.iterdir()}
    command, *flags = argv
    target = str(pair) if flags == ["FILE"] else str(tmp_path)
    assert fails(capsys, command, target, *[f for f in flags if f != "FILE"]) == pair_advice(pair)
    capsys.readouterr()
    run("compress", "--dry-run", "--keep", str(pair))
    assert capsys.readouterr().out == f"{pair}: skipped, already compressed\n"
    assert {p.name: sha(p) for p in tmp_path.iterdir()} == before


def test_the_advice_for_a_delta_archive_beside_its_file_needs_its_base(tmp_path: Path, capsys: Capture) -> None:
    base, d = tmp_path / "base", tmp_path / "ckpt"
    for directory in (base, d):
        directory.mkdir()
        write_safetensors_file(directory / "model.safetensors")
    run("compress", str(base))
    pair = d / "model.safetensors"
    run("compress", str(pair), "--keep", "--base", str(base))
    assert fails(capsys, "decompress", str(d)) == pair_advice(pair)
    assert "pass --base with the archives it was written against" in fails(
        capsys, "compress", "--dry-run", "--keep", str(pair)
    )
    # Given --base, the advice carries it, so that the check it names can open the archive.
    for target in (d, Path(f"{pair}.jbr")):
        assert fails(capsys, "decompress", str(target), "--base", str(base)) == pair_advice(pair, base)
    capsys.readouterr()
    run("compress", "--dry-run", "--keep", "--base", str(base), str(pair))
    assert capsys.readouterr().out == f"{pair}: skipped, already compressed\n"


@pytest.mark.parametrize("keep", [[], ["--keep"]], ids=["", "--keep"])
@pytest.mark.parametrize("damaged", [False, True], ids=["intact", "damaged"])
def test_decompress_of_an_archive_beside_its_file_gives_the_advice_of_a_directory(
    tmp_path: Path, capsys: Capture, keep: list[str], damaged: bool
) -> None:
    # "already exists" led users to remove the file, the only good copy when the archive is damaged.
    pair = tmp_path / "a.safetensors"
    write_safetensors_file(pair)
    run("compress", str(pair), "--keep")
    archive = Path(f"{pair}.jbr")
    if damaged:
        raw = bytearray(archive.read_bytes())
        raw[len(raw) // 3] ^= 0x01
        archive.write_bytes(raw)
    before = {p.name: sha(p) for p in tmp_path.iterdir()}
    assert fails(capsys, "decompress", str(archive), *keep) == pair_advice(pair)
    assert {p.name: sha(p) for p in tmp_path.iterdir()} == before


def test_the_library_refuses_a_file_beside_its_archive_naming_the_check(tmp_path: Path) -> None:
    pair = tmp_path / "a.safetensors"
    write_safetensors_file(pair)
    run("compress", str(pair), "--keep")
    message = (
        f"{pair}: already exists beside its archive, which may differ; nothing was changed; "
        "archive_differs tells which to keep"
    )
    for call in (lambda: decompress_file(f"{pair}.jbr"), lambda: decompress_dir(tmp_path)):
        with pytest.raises(FileExistsError) as e:
            call()
        assert str(e.value) == message


@pytest.mark.parametrize("name", ["my ckpt", "it's", "-dash"])
def test_the_advised_command_runs_as_printed_through_a_shell(
    tmp_path: Path, capsys: Capture, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    # Relative, as typed: `./-dash` prints as `-dash/...`, which a command would read as an option.
    monkeypatch.chdir(tmp_path)
    pair = Path(name) / "model.safetensors"
    pair.parent.mkdir()
    write_safetensors_file(pair)
    run("compress", f"./{pair}", "--keep")
    command = fails(capsys, "decompress", f"./{pair.parent}").split("; to see which to keep, run ", 1)[1]
    command = command.removesuffix(", with --base for a delta archive\n")
    path = os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")])
    done = subprocess.run(
        command, shell=True, env={**os.environ, "PATH": path}, capture_output=True, text=True, timeout=120, check=False
    )
    assert (done.returncode, done.stderr) == (0, "")
    assert done.stdout.endswith(f"{pair}: skipped, already compressed\n")


def test_decompress_of_a_directory_with_a_delta_archive_changes_nothing(
    pair: tuple[Path, Path], capsys: Capture
) -> None:
    new, base = pair
    write_safetensors_file(new.parent / "a.safetensors")
    run("compress", str(new.parent / "a.safetensors"))
    run("compress", str(new), "--base", str(base))
    before = tree(new.parent)
    err = fails_in_one_line(capsys, "decompress", str(new.parent))
    assert tree(new.parent) == before
    assert "needs its base archive" in err


@pytest.mark.parametrize("bad", ["a", "b"])
def test_a_failing_directory_decompress_leaves_every_file(tmp_path: Path, capsys: Capture, bad: str) -> None:
    for name in ("a", "b"):
        write_safetensors_file(tmp_path / f"{name}.safetensors")
    run("compress", str(tmp_path))
    archive = tmp_path / f"{bad}.safetensors.jbr"
    blob = bytearray(archive.read_bytes())
    blob[200] ^= 0xFF
    archive.write_bytes(blob)
    before = tree(tmp_path)
    assert "checksum" in fails_in_one_line(capsys, "decompress", str(tmp_path))
    assert tree(tmp_path) == before


@pytest.mark.parametrize("command", ["compress", "decompress"])
def test_a_directory_with_nothing_to_do_is_an_error(tmp_path: Path, capsys: Capture, command: str) -> None:
    (tmp_path / "config.json").write_text("{}")
    fails_in_one_line(capsys, command, str(tmp_path))


@pytest.mark.parametrize("command", ["ls", "verify"])
def test_directory_without_archives_is_an_error(model: Path, capsys: Capture, command: str) -> None:
    err = fails_in_one_line(capsys, command, str(model.parent))
    assert str(model.parent) in err
    assert ".jbr" in err


def test_a_failing_directory_compress_leaves_every_file(tmp_path: Path, model: Path, capsys: Capture) -> None:
    (tmp_path / "zz.safetensors").write_bytes(b"broken")
    before = {p.name: sha(p) for p in tmp_path.iterdir()}
    fails_in_one_line(capsys, "compress", str(tmp_path))
    assert {p.name: sha(p) for p in tmp_path.iterdir()} == before


def test_a_torch_file_that_needs_pickle_is_compressed_with_one_line_on_stderr(tmp_path: Path, capsys: Capture) -> None:
    p = tmp_path / "optimizer.pt"
    torch.save({"x": object(), "w": torch.ones(4)}, p)
    before = p.read_bytes()
    capsys.readouterr()
    run("compress", str(p))
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 1
    assert err[0].startswith(f"jabara: {p}: torch.load(weights_only=True) does not read it")
    assert err[0].endswith("its tensors are stored with the role 'other'")
    run("decompress", str(p) + ".jbr")
    assert p.read_bytes() == before


# --- usage errors ---


def test_unknown_command_is_a_usage_error(capsys: Capture) -> None:
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        run("frobnicate")
    assert exc.value.code == 2


def test_a_usage_error_runs_nothing(model: Path) -> None:
    digest = sha(model)
    bad = (
        ["compress", str(model), "--kepe"],
        ["compress", str(model), "--keep", "--nope=1"],
        ["compress", str(model), "extra"],
        ["compress", str(model), "--threads", "2", "extra"],
        ["compress"],
        ["export-weights", "a.jbr"],
    )
    for argv in bad:
        with pytest.raises(SystemExit) as exc:
            run(*argv)
        assert exc.value.code == 2
    assert sha(model) == digest
    assert not Path(f"{model}.jbr").exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["compress", "x", "--threads", "many"],
        ["decompress", "x.jbr", "--threads", "0"],
        ["verify", "x.jbr", "--threads", "-1"],
        ["bench", "x", "--repeats", "0"],
        ["bench", "x", "--threads", "1.5"],
        ["compress", "x", "--threads=\u0662"],
        ["compress", "x", "--threads=1_0"],
    ],
)
def test_a_count_flag_must_be_a_positive_integer(capsys: Capture, argv: list[str]) -> None:
    assert "must be a positive integer" in fails(capsys, *argv, code=2)


# --- command-line parsing: an argument list the command refuses changes nothing ---


def tree(root: Path) -> dict[str, str]:
    """Every path under `root`, mapped to the SHA-256 of its bytes, or to "dir"."""
    return {p.relative_to(root).as_posix(): "dir" if p.is_dir() else sha(p) for p in sorted(root.rglob("*"))}


@pytest.fixture
def ckpt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkpoint directory `ckpt` with `model.safetensors`; the working directory is its parent."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ckpt").mkdir()
    write_safetensors_file(tmp_path / "ckpt" / "model.safetensors")
    return tmp_path / "ckpt"


def refused(capsys: Capture, root: Path, *argv: str) -> str:
    """Run an argument list that must be a usage error (exit 2) leaving `root` unchanged; return standard error."""
    before = tree(root)
    err = fails(capsys, *argv, code=2)
    assert tree(root) == before
    return err


@pytest.mark.parametrize(
    "argv",
    [
        ["compress", "ckpt", "--", "--keep"],
        ["compress", "ckpt", "--kepp", "--"],
        ["compress", "ckpt", "--"],
        ["compress", "--", "ckpt"],
        ["--", "compress", "ckpt"],
        ["export-weights", "a", "--", "--"],
        ["codecs", "--"],
    ],
)
def test_double_dash_is_a_usage_error_anywhere(ckpt: Path, capsys: Capture, argv: list[str]) -> None:
    assert "'--' is not accepted" in refused(capsys, ckpt.parent, *argv)


@pytest.mark.parametrize("name", ["-ckpt", "-1", "-1e3", "-1k", "-"])
def test_a_path_that_starts_with_a_dash_is_written_with_a_directory(ckpt: Path, capsys: Capture, name: str) -> None:
    ckpt.rename(ckpt.parent / name)
    refused(capsys, ckpt.parent, "compress", name, "--keep")
    run("compress", f"./{name}", "--keep")
    assert sorted(p.name for p in (ckpt.parent / name).iterdir()) == ["model.safetensors", "model.safetensors.jbr"]


@pytest.mark.parametrize(
    "argv",
    [
        ["compress", "ckpt/model.safetensors", "--base", "-1"],
        ["compress", "ckpt/model.safetensors", "--base=-x"],
        ["bench", "ckpt", "--candidates", "-1"],
    ],
)
def test_a_value_that_starts_with_a_dash_is_a_usage_error(ckpt: Path, capsys: Capture, argv: list[str]) -> None:
    refused(capsys, ckpt.parent, *argv)


@pytest.mark.parametrize(
    "argv",
    [
        ["compress", ""],
        ["decompress", ""],
        ["ls", ""],
        ["verify", ""],
        ["bench", ""],
        ["export-weights", "", "out.safetensors"],
        ["export-weights", "ckpt/model.safetensors.jbr", ""],
        ["compress", "ckpt/model.safetensors", "--base", ""],
        ["compress", "ckpt/model.safetensors", "--base="],
    ],
)
def test_an_empty_path_is_a_usage_error(ckpt: Path, capsys: Capture, argv: list[str]) -> None:
    """An unset shell variable ("$CKPT") gives an empty argument; read as a path it would name the working
    directory, which here holds a checkpoint."""
    write_safetensors_file(ckpt.parent / "model.safetensors")
    run("compress", "ckpt", "--keep")
    assert "empty path" in refused(capsys, ckpt.parent, *argv)


@pytest.mark.parametrize(
    ("argv", "target"),
    [
        (["compress", "ckpt"], "_compress_dir"),  # compress_dir, with the files a --keep rerun leaves alone
        (["compress", "ckpt/model.safetensors"], "compress_file"),
        (["decompress", "arch"], "_decompress_dir"),  # decompress_dir, with the command's spelling of --keep
        (["decompress", "arch/model.safetensors.jbr"], "_decompress_file"),
    ],
)
def test_threads_reaches_the_library(
    ckpt: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str], target: str
) -> None:
    (ckpt.parent / "arch").mkdir()
    write_safetensors_file(ckpt.parent / "arch" / "model.safetensors")
    run("compress", "arch")
    real = getattr(cli, target)
    seen: list[object] = []

    def spy(*args: object, **kwargs: object) -> object:
        seen.append(kwargs.get("threads"))
        return real(*args, **kwargs)

    monkeypatch.setattr(cli, target, spy)
    run(*argv, "--threads", "3")
    assert seen == [3]


@pytest.mark.parametrize(
    "argv",
    [
        ["compress", "ckpt", "--kepp"],
        ["compress", "--kepp", "ckpt"],
        ["compress", "ckpt", "--kee"],
        ["compress", "ckpt", "--thr", "2"],
        ["compress", "ckpt/model.safetensors", "--bas", "x.jbr"],
        ["bench", "ckpt", "--rep", "1"],
        ["bench", "ckpt", "--cand", "raw/1"],
        ["compress", "ckpt", "--kepp now"],
        ["compress", "--kepp now"],
        ["compress", "ckpt", "-hx"],
        ["compress", "ckpt", "-hh"],
        ["compress", "ckpt", "--help=x"],
        ["compress", "ckpt", "-h=1"],
        ["compress", "ckpt", "-Hx"],
        ["compress", "ckpt", "-hH"],
        ["compress", "ckpt", "--HELP"],
        ["compress", "ckpt", "--Keep"],
        ["compress", "ckpt", "--keep", "--threads", "2", "--nope=1"],
        ["compress", "ckpt", "--nokeep"],
        ["compress", "ckpt", "--json"],
        ["compress", "--path", "ckpt"],
        ["decompress", "ckpt", "--repeats", "2"],
        ["compress", "ckpt", "-k"],
        ["compress", "ckpt", "-t", "2"],
        ["compress", "ckpt", "-b", "x.jbr"],
        ["compress", "ckpt", "-kt2"],
    ],
)
def test_an_unknown_flag_anywhere_runs_nothing(ckpt: Path, capsys: Capture, argv: list[str]) -> None:
    refused(capsys, ckpt.parent, *argv)


@pytest.mark.parametrize(
    "tail",
    [
        ["-h"],
        ["-H"],
        ["--help"],
        ["ckpt", "-h"],
        ["ckpt", "-H"],
        ["-h", "ckpt"],
        ["ckpt", "--keep", "--help"],
        ["ckpt", "--kepp", "--help"],
        ["ckpt", "extra", "-h"],
        ["--threads", "--help", "ckpt"],
        ["ckpt", "--threads=x", "-h"],
        ["ckpt", "--", "--help"],
    ],
)
@pytest.mark.parametrize(
    "command", ["compress", "decompress", "ls", "verify", "export-weights", "bench", "codecs", "help", "man"]
)
def test_help_anywhere_prints_the_command_help_and_runs_nothing(
    ckpt: Path, capsys: Capture, command: str, tail: list[str]
) -> None:
    before = tree(ckpt.parent)
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        run(command, *tail)
    assert exc.value.code == 0
    assert capsys.readouterr().out.startswith(f"usage: jabara {command}")
    assert tree(ckpt.parent) == before


@pytest.mark.parametrize("argv", [["-h"], ["-H"], ["--help"], ["--help", "compress"]])
def test_top_level_help(capsys: Capture, argv: list[str]) -> None:
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        run(*argv)
    out = capsys.readouterr().out
    assert exc.value.code == 0
    assert out.startswith("usage: jabara ")
    assert all(c in out for c in ("compress", "decompress", "ls", "verify", "export-weights", "bench", "codecs"))


@pytest.mark.parametrize("command", ["compress", "decompress", "ls", "verify", "export-weights", "bench"])
def test_help_lists_no_short_flag_but_h_and_capital_h(capsys: Capture, command: str) -> None:
    with pytest.raises(SystemExit):
        run(command, "--help")
    out = capsys.readouterr().out
    assert "-h, -H, --help" in out
    assert [
        w for w in out.split() if len(w) >= 2 and w[0] == "-" and w[1].isalpha() and w[:2] not in ("-h", "-H")
    ] == []


@pytest.mark.parametrize("name", ["run#2", "123", "a,b", "True", "1e3", "1_0", "x=y", "None", "[1]"])
def test_a_path_is_never_read_as_a_python_literal(ckpt: Path, name: str) -> None:
    """Each name is a directory beside `run`, `10`, and `ckpt`; only the named one may change."""
    root = ckpt.parent
    for other in ("run", "10"):
        (root / other).mkdir()
        write_safetensors_file(root / other / "model.safetensors")
    target = root / name
    target.mkdir()
    write_safetensors_file(target / "model.safetensors")
    before = tree(root)
    run("compress", name, "--keep")
    after = tree(root)
    assert set(after) - set(before) == {f"{name}/model.safetensors.jbr"}
    assert {k: v for k, v in after.items() if k in before} == before


def test_a_number_as_base_is_a_path(ckpt: Path) -> None:
    root = ckpt.parent
    new = root / "new.safetensors"
    changed_copy(ckpt / "model.safetensors", new)
    run("compress", str(ckpt / "model.safetensors"))
    (ckpt / "model.safetensors.jbr").rename(root / "123")
    run("compress", "new.safetensors", "--base", "123")
    with Archive.open("new.safetensors.jbr") as archive:
        assert archive.index.base is not None


@pytest.mark.parametrize(("value", "names"), [("zstd/1", {"zstd/1"}), ("raw/1,zstd/1", {"raw/1", "zstd/1"})])
def test_candidates_takes_one_or_several_ids(ckpt: Path, capsys: Capture, value: str, names: set[str]) -> None:
    run("bench", "ckpt", "--json", "--repeats", "1", "--candidates", value)
    assert {r.candidate for r in BenchReport.model_validate_json(capsys.readouterr().out).rows} == names


@pytest.mark.parametrize(("value", "first"), [("1", "1"), ("True", "True"), ("(1,2)", "(1")])
def test_candidates_that_are_not_codec_ids_are_one_error_line(
    ckpt: Path, capsys: Capture, value: str, first: str
) -> None:
    assert f"unknown codec {first!r}" in fails_in_one_line(capsys, "bench", "ckpt", f"--candidates={value}")


def test_a_number_that_names_nothing_is_one_error_line(ckpt: Path, capsys: Capture) -> None:
    assert fails_in_one_line(capsys, "ls", "123") == "jabara: 123: no such file or directory\n"


@pytest.mark.parametrize(("flag", "kept"), [("--keep", True), ("--keep=true", True), ("--keep=false", False)])
def test_keep_accepts_true_and_false(ckpt: Path, flag: str, kept: bool) -> None:
    run("compress", "ckpt", flag)
    assert (ckpt / "model.safetensors").exists() == kept
    assert (ckpt / "model.safetensors.jbr").exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["compress", "ckpt", "--keep=0"],
        ["compress", "ckpt", "--keep=FALSE"],
        ["compress", "ckpt", "--keep=no"],
        ["compress", "ckpt", "--keep="],
        ["compress", "ckpt", "--keep", "false"],
        ["compress", "ckpt", "0"],
        ["compress", "ckpt", "false"],
        ["compress", "ckpt", "--threads", "2", "extra"],
        ["ls", "ckpt", "--json=1"],
    ],
)
def test_any_other_boolean_value_or_a_stray_argument_runs_nothing(
    ckpt: Path, capsys: Capture, argv: list[str]
) -> None:
    refused(capsys, ckpt.parent, *argv)


def test_json_accepts_true_and_false(ckpt: Path, capsys: Capture) -> None:
    run("compress", "ckpt", "--keep")
    capsys.readouterr()
    run("ls", "ckpt", "--json=true")
    assert LISTINGS.validate_json(capsys.readouterr().out)
    run("ls", "ckpt", "--json=false")
    assert capsys.readouterr().out.startswith(f"{Path('ckpt', 'model.safetensors.jbr')}: 4 tensors, ")


# --- bench ---


def test_bench_json_is_only_the_report(model: Path, capsys: Capture) -> None:
    run("bench", str(model), "--json", "--repeats", "2", "--threads", "2", "--candidates", "raw/1,zstd/1")
    out = capsys.readouterr().out
    report = BenchReport.model_validate_json(out)
    assert out == report.model_dump_json() + "\n"
    assert report.environment.repeats == 2
    assert report.environment.threads == 2
    assert {r.candidate for r in report.rows} == {"raw/1", "zstd/1"}
    assert all(r.bit_exact for r in report.rows)


def test_bench_default_candidates(model: Path, capsys: Capture) -> None:
    run("bench", str(model), "--json", "--repeats", "1")
    rows = BenchReport.model_validate_json(capsys.readouterr().out).rows
    names = {r.candidate for r in rows}
    assert names == set(candidates_for())
    assert not names & {"xor-delta/1", "quant8-linear/1", "quant8-log/1"}


def test_bench_on_each_input_kind(tmp_path: Path, model: Path, capsys: Capture) -> None:
    opt = tmp_path / "opt" / "optimizer.pt"
    opt.parent.mkdir()
    torch.save(stepped("adamw").state_dict(), opt)
    run("compress", str(model), "--keep")
    capsys.readouterr()
    inputs = [model, Path(f"{model}.jbr"), opt, tmp_path / "opt"]
    for path in inputs:
        run("bench", str(path), "--json", "--repeats", "1", "--candidates", "zstd/1")
        report = BenchReport.model_validate_json(capsys.readouterr().out)
        assert [r.candidate for r in report.rows] == ["zstd/1"] * len(report.rows)
        assert report.rows
        assert all(r.bit_exact for r in report.rows), path
    run("bench", str(opt), "--json", "--repeats", "1", "--candidates", "zstd/1")
    assert {r.role for r in BenchReport.model_validate_json(capsys.readouterr().out).rows} >= {"adam_m", "adam_v"}


def test_bench_on_a_directory_with_a_compressed_checkpoint(model: Path, capsys: Capture) -> None:
    run("compress", str(model))
    capsys.readouterr()
    run("bench", str(model.parent), "--json", "--repeats", "1", "--candidates", "raw/1")
    assert BenchReport.model_validate_json(capsys.readouterr().out).rows[0].raw_bytes > 0


def test_bench_with_base(pair: tuple[Path, Path], capsys: Capture) -> None:
    new, base = pair
    run("bench", str(new), "--json", "--repeats", "1", "--base", str(base))
    rows = {r.candidate: r for r in BenchReport.model_validate_json(capsys.readouterr().out).rows}
    assert {"xor-delta/1", "sub-delta/1"} <= set(rows)
    assert rows["xor-delta/1"].needs_base
    assert rows["xor-delta/1"].bit_exact
    assert rows["xor-delta/1"].fallback_tensors == 1  # "x" has no reference in the base


def test_bench_base_can_be_a_safetensors_file(tmp_path: Path, capsys: Capture) -> None:
    old, new = tmp_path / "old.safetensors", tmp_path / "new.safetensors"
    write_safetensors_file(old)
    changed_copy(old, new)
    run("bench", str(new), "--base", str(old), "--candidates", "xor-delta/1", "--repeats", "1")
    assert "1 tensor used the fallback" in capsys.readouterr().out


def test_bench_with_a_named_lossy_codec(model: Path, capsys: Capture) -> None:
    run("bench", str(model), "--repeats", "1", "--candidates", "quant8-linear/1")
    out = capsys.readouterr().out
    assert "quant8-linear/1 weight:" in out
    assert "max_abs_err=" in out
    assert "NOT EXACT" in out


def test_bench_lossy_codecs_run_only_when_named(model: Path, capsys: Capture) -> None:
    run("bench", str(model), "--repeats", "1")
    assert "quant8" not in capsys.readouterr().out


@pytest.mark.usefixtures("no_zipnn")
def test_bench_skips_a_candidate_whose_package_is_missing(model: Path, capsys: Capture) -> None:
    run("bench", str(model), "--json", "--repeats", "1")
    captured = capsys.readouterr()
    assert captured.err.startswith("jabara: skipped zipnn/1: ")
    names = {r.candidate for r in BenchReport.model_validate_json(captured.out).rows}
    assert "zipnn/1" not in names
    assert {"raw/1", "zstd/1"} <= names


def test_bench_passes_on_a_warning_other_than_the_skip_notice(
    model: Path, capsys: Capture, monkeypatch: pytest.MonkeyPatch
) -> None:
    real: Callable[..., dict[str, Assigner]] = candidates_for

    def noisy(*args: object, **kwargs: object) -> dict[str, Assigner]:
        warnings.warn("something else", DeprecationWarning, stacklevel=2)
        return real(*args, **kwargs)

    monkeypatch.setattr(cli, "candidates_for", noisy)
    with pytest.warns(DeprecationWarning, match="something else") as seen:
        run("bench", str(model), "--json", "--repeats", "1", "--candidates", "raw/1")
    assert [str(w.message) for w in seen] == ["something else"]
    assert capsys.readouterr().err == ""


@pytest.mark.usefixtures("no_zipnn")
def test_bench_names_a_missing_package_when_the_codec_is_requested(model: Path, capsys: Capture) -> None:
    assert "zipnn" in fails_in_one_line(capsys, "bench", str(model), "--candidates", "zipnn/1", "--repeats", "1")


def test_bench_text_is_faithful_to_the_report(model: Path, capsys: Capture) -> None:
    run("bench", str(model), "--candidates", "raw/1", "--repeats", "1")
    lines = capsys.readouterr().out.splitlines()
    assert " threads, best of 1, 1 warm-up, chunk " in lines[0]
    assert "(100.0% of original)" in lines[1]
    assert "MB/s" in lines[1]
    assert "peak" not in lines[1]


def row(**overrides: object) -> BenchRow:
    fields: dict[str, object] = dict(  # noqa: C408 - keyword arguments, laid out like the model's fields
        candidate="c/1", role="weight", codecs=[], raw_bytes=100, stored_bytes=50, encode_seconds=0.001,
        encode_seconds_all=[0.001], decode_seconds=0.002, decode_seconds_all=[0.002], decode_error=None,
        lossless=True, needs_base=False, check_decode=False, bit_exact=True, max_abs_err=None, fallback_tensors=0,
    )  # fmt: skip
    return BenchRow.model_validate({**fields, **overrides})


def test_a_failed_decode_shows_the_failure_not_a_time() -> None:
    failed = row(
        decode_seconds=None,
        decode_seconds_all=None,
        decode_error="chunk 0 of 'w':\nchecksum mismatch",
        bit_exact=False,
    )
    line = _row_line(failed)
    assert "decode failed (chunk 0 of 'w': checksum mismatch)" in line
    assert "NOT EXACT" in line
    assert "decode 0" not in line
    assert "\n" not in line
    assert "(50.0% of original)" in line
    assert "used the fallback" not in line
    assert "2 tensors used the fallback" in _row_line(row(fallback_tensors=2))


def test_a_small_row_shows_its_rate_not_zero() -> None:
    times = {
        "encode_seconds": 1e-4,
        "encode_seconds_all": [1e-4],
        "decode_seconds": 2e-4,
        "decode_seconds_all": [2e-4],
    }
    line = _row_line(row(raw_bytes=16, stored_bytes=16, **times))
    assert "encode 0.16 MB/s" in line
    assert "decode 0.08 MB/s" in line
    assert "encode 20 MB/s" in _row_line(row(raw_bytes=2000, **times))


# --- entry point ---


def test_console_script_runs_in_a_subprocess(model: Path) -> None:
    script = shutil.which("jabara", path=str(Path(sys.executable).parent))
    assert script is not None, "the `jabara` console script is not installed in this environment"
    digest = sha(model)
    done = subprocess.run([script, "compress", str(model)], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert f"{model}.jbr: " in done.stdout, done.stderr
    done = subprocess.run([script, "decompress", f"{model}.jbr"], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert sha(model) == digest, done.stderr
    done = subprocess.run([script, "ls", str(model)], capture_output=True, text=True, check=False)
    assert done.returncode == 1
    assert done.stderr.startswith("jabara: ")
    assert done.stdout == ""
    done = subprocess.run([script, "nope"], capture_output=True, text=True, check=False)
    assert done.returncode == 2


def _bench_subprocess(model: Path, *, zipnn_importable: bool) -> subprocess.CompletedProcess[str]:
    # A fresh interpreter, so `zipnn` has not been imported and Python's own warning display is in play.
    block = "" if zipnn_importable else "sys.modules['zipnn'] = None; "
    code = (
        f"import sys; {block}from jabara.cli import main; main(['bench', {str(model)!r}, '--json', '--repeats', '1'])"
    )
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)


def test_bench_without_zipnn_prints_one_notice_on_stderr(model: Path) -> None:
    done = _bench_subprocess(model, zipnn_importable=False)
    assert done.returncode == 0
    assert done.stderr == (
        "jabara: skipped zipnn/1: codec zipnn/1 needs the zipnn package; "
        'install the zipnn extra: pip install "jabara[zipnn]"\n'
    )
    assert len(done.stdout.splitlines()) == 1
    names = {r.candidate for r in BenchReport.model_validate_json(done.stdout).rows}
    assert "zipnn/1" not in names
    assert {"raw/1", "zstd/1"} <= names


def test_bench_with_zipnn_prints_nothing_on_stderr(model: Path) -> None:
    pytest.importorskip("zipnn")
    done = _bench_subprocess(model, zipnn_importable=True)
    assert done.returncode == 0
    assert done.stderr == ""
    assert len(done.stdout.splitlines()) == 1
    assert "zipnn/1" in {r.candidate for r in BenchReport.model_validate_json(done.stdout).rows}


@pytest.fixture
def zipnn_archive(tmp_path: Path) -> Path:
    # Committed, so that what a user without zipnn sees is tested where zipnn does not install (Windows).
    path = tmp_path / "z.pt.jbr"
    shutil.copyfile(Path(__file__).parent / "data" / "zipnn.pt.jbr", path)
    return path


ZIPNN_ARCHIVE_COMMANDS = [
    ["ls", "{a}"],
    ["verify", "{a}"],
    ["decompress", "--keep", "{a}"],
    ["export-weights", "{a}", "{a}.safetensors"],
    ["bench", "{a}", "--repeats", "1"],
    ["bench", "{a}", "--repeats", "1", "--candidates", "zipnn/1"],
]


@pytest.mark.parametrize("argv", ZIPNN_ARCHIVE_COMMANDS, ids=lambda argv: " ".join(argv[:1] + argv[2:3]))
@pytest.mark.parametrize("zipnn_importable", [True, False], ids=["zipnn", "no-zipnn"])
def test_commands_on_a_zipnn_archive_print_nothing_raw(
    zipnn_archive: Path, argv: list[str], zipnn_importable: bool
) -> None:
    if zipnn_importable:
        pytest.importorskip("zipnn")
    block = "" if zipnn_importable else "sys.modules['zipnn'] = None; "
    args = [part.format(a=zipnn_archive) for part in argv]
    code = f"import sys; {block}from jabara.cli import main; main({args!r})"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    if zipnn_importable or argv[0] == "ls":  # `ls` reads the index only and decodes nothing
        assert done.returncode == 0, done.stderr
        assert done.stderr == "", done.stderr
    else:
        # One `jabara:` line from the library's error, which names the extra; no traceback, no Python warning.
        assert done.returncode == 1
        assert done.stdout == ""
        assert done.stderr.startswith("jabara: ")
        assert len(done.stderr.splitlines()) == 1
        assert "install the zipnn extra" in done.stderr


# --- the typed-argument-parser layer: nothing it can read on its own is reachable ---


def test_an_argument_starting_with_at_is_a_path_not_an_argument_file(ckpt: Path, capsys: Capture) -> None:
    """argparse would expand `@file` into the arguments written in it if `fromfile_prefix_chars` were set."""
    (ckpt.parent / "@flags").write_text("--bogus\n")
    err = fails_in_one_line(capsys, "compress", "@flags")
    assert "--bogus" not in err
    ckpt.rename(ckpt.parent / "@ckpt")
    run("compress", "@ckpt", "--keep")
    assert (ckpt.parent / "@ckpt" / "model.safetensors.jbr").is_file()


def test_the_arguments_come_from_the_list_not_from_sys_argv(capsys: Capture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["jabara", "compress", "--bogus"])
    run("codecs")
    assert "raw/1" in capsys.readouterr().out.split()
    assert fails(capsys, code=2).startswith("usage: jabara ")


@pytest.mark.parametrize("name", [*cli.COMMANDS, None])
def test_help_keeps_its_text_when_the_source_is_unavailable(name: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tap reads help comments with inspect.getsource and, when that fails, drops them without a word."""

    def parser() -> cli._Parser:
        return cli.Overview(prog="jabara") if name is None else cli.COMMANDS[name](prog=f"jabara {name}")

    with_source = parser().format_help()

    def no_source(_: object) -> str:
        raise OSError("source code not available")

    monkeypatch.setattr(inspect, "getsource", no_source)
    assert parser().format_help() == with_source
    assert "jabara" in with_source
    assert len(with_source.splitlines()) > 3


def test_every_argument_of_every_command_has_help_text_or_is_hidden() -> None:
    for name, command in cli.COMMANDS.items():
        for action in command(prog=f"jabara {name}")._actions:
            assert action.help is not None, (name, action.dest)
            assert action.help == argparse.SUPPRESS or not action.help.startswith("("), (name, action.dest)


def test_the_library_imports_neither_the_command_line_nor_tap() -> None:
    code = (
        "import sys, jabara, jabara.assign, jabara.bench, jabara.codecs, jabara.container, jabara.files; "
        "assert 'jabara.cli' not in sys.modules and 'tap' not in sys.modules, sorted(m for m in sys.modules if 'tap' in m)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


# --- linked files ---


@pytest.mark.parametrize("recursive", [False, True], ids=["directory", "--recursive"])
@pytest.mark.parametrize("dry_run", [False, True], ids=["compress", "--dry-run"])
def test_compress_leaves_a_linked_checkpoint_file_alone_in_one_line(
    tmp_path: Path, capsys: Capture, recursive: bool, dry_run: bool
) -> None:
    snapshot, link, blob = linked_checkpoint(tmp_path)
    digest = sha(blob)
    argv = ["compress", str(tmp_path), "--recursive"] if recursive else ["compress", str(snapshot)]
    run(*argv, *(["--dry-run"] if dry_run else []))
    out, err = capsys.readouterr()
    assert err == f"jabara: {link}: is a symbolic link; left alone\n"
    assert str(link) not in out
    assert (f"{snapshot / 'optimizer.pt'}: would compress" if dry_run else f"{snapshot / 'optimizer.pt.jbr'}: ") in out
    expected = ["model.safetensors", "optimizer.pt"] if dry_run else ["model.safetensors", "optimizer.pt.jbr"]
    assert sorted(p.name for p in snapshot.iterdir()) == expected
    assert link.is_symlink()
    assert sha(blob) == digest


@pytest.mark.parametrize("recursive", [False, True], ids=["directory", "--recursive"])
@pytest.mark.parametrize("dry_run", [False, True], ids=["compress", "--dry-run"])
def test_a_directory_of_links_only_says_that_links_are_why_nothing_is_compressed(
    tmp_path: Path, capsys: Capture, recursive: bool, dry_run: bool
) -> None:
    snapshot, link, _ = linked_checkpoint(tmp_path)
    (snapshot / "optimizer.pt").unlink()
    argv = ["compress", str(tmp_path), "--recursive"] if recursive else ["compress", str(snapshot)]
    err = fails(capsys, *argv, *(["--dry-run"] if dry_run else [])).splitlines()
    assert err[0] == f"jabara: {link}: is a symbolic link; left alone"
    assert err[1:] == [
        f"jabara: {tmp_path}: no checkpoint directories to compress, only directories of links to checkpoint "
        "files, which compress leaves alone"
        if recursive
        else f"jabara: {snapshot}: no checkpoint files to compress, only links to them, which compress leaves alone"
    ]
    assert sorted(p.name for p in snapshot.iterdir()) == ["model.safetensors"]


def test_decompress_of_a_directory_of_linked_archives_says_so(tmp_path: Path, capsys: Capture) -> None:
    (blobs := tmp_path / "blobs").mkdir()
    write_safetensors_file(blobs / "model.safetensors")
    run("compress", str(blobs / "model.safetensors"))
    archive = blobs / "model.safetensors.jbr"
    (snapshot := tmp_path / "snapshot").mkdir()
    (linked := snapshot / archive.name).symlink_to(archive)
    err = fails(capsys, "decompress", str(snapshot)).splitlines()
    assert err == [
        f"jabara: {linked}: is a symbolic link; left alone",
        f"jabara: {snapshot}: no archives to restore, only links to them, which decompress leaves alone",
    ]
    assert linked.is_symlink()
    assert archive.exists()


@pytest.mark.parametrize("recursive", [False, True], ids=["directory", "--recursive"])
def test_decompress_keeps_the_base_of_a_linked_delta_archive_it_leaves_alone(
    tmp_path: Path, capsys: Capture, recursive: bool
) -> None:
    parent = tmp_path / "run"
    first, later = parent / "ckpt-2", parent / ("ckpt-4" if recursive else "ckpt-2")
    for d in (first, later):
        d.mkdir(parents=True, exist_ok=True)
    for name in ("a", "b", "c"):
        write_safetensors_file((first if name == "a" else later) / f"{name}.safetensors")
    run("compress", str(first / "a.safetensors"))
    run("compress", str(later / "b.safetensors"), "--base", str(first / "a.safetensors.jbr"))
    run("compress", str(later / "c.safetensors"))
    (tmp_path / "elsewhere").mkdir()
    link(later / "b.safetensors.jbr", tmp_path / "elsewhere" / "b.safetensors.jbr", "hard")
    before = {p: sha(p) for p in parent.rglob("*") if p.is_file()}
    err = fails(capsys, "decompress", *([str(parent), "--recursive"] if recursive else [str(first)])).splitlines()
    # Refused before any directory changes, in one line.
    assert len(err) == 1
    # Named once, by the path given, before any checkpoint is restored, with the option that would restore it.
    assert err[0] == (
        f"jabara: {parent if recursive else first}: {later / 'b.safetensors.jbr'} are linked delta archives, which "
        "decompress leaves alone, written against archives that this would delete; nothing was restored; pass --keep"
    )
    assert {p: sha(p) for p in parent.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("alias", ["link", "link to a link", "link to a copy elsewhere"])
def test_decompress_recursive_keeps_a_base_whose_other_name_is_a_link_to_it(
    tmp_path: Path, capsys: Capture, alias: str
) -> None:
    # checkpoint-3 holds only a link. A link to checkpoint-1's archive, directly or through another link, is no copy
    # of it: deleting that archive would leave the linked delta archive of checkpoint-2 without its base. A link to a
    # copy outside the parent is one, so checkpoint-1 may go.
    parent = tmp_path / "run"
    first, delta_dir, alias_dir = (parent / f"checkpoint-{n}" for n in (1, 2, 3))
    for d in (first, delta_dir, alias_dir):
        d.mkdir(parents=True)
    (store := tmp_path / "store").mkdir()
    write_safetensors_file(first / "model.safetensors")
    write_safetensors_file(store / "model.safetensors")
    run("compress", str(first / "model.safetensors"))
    base = first / "model.safetensors.jbr"
    run("compress", str(store / "model.safetensors"), "--base", str(base))
    delta = link(store / "model.safetensors.jbr", delta_dir / "model.safetensors.jbr", "symbolic")
    if alias == "link":
        link(base, alias_dir / "model.safetensors.jbr", "symbolic")
    elif alias == "link to a link":
        link(base, alias_dir / "alias.safetensors.jbr", "symbolic")
        link(alias_dir / "alias.safetensors.jbr", alias_dir / "model.safetensors.jbr", "symbolic")
    else:
        shutil.copyfile(base, copy := tmp_path / "copy.safetensors.jbr")
        link(copy, alias_dir / "model.safetensors.jbr", "symbolic")
    before = on_disk(tmp_path)
    if alias == "link to a copy elsewhere":
        run("decompress", str(parent), "--recursive")
        assert not base.exists()
        assert (first / "model.safetensors").exists()
        # The delta archive, left alone, still restores against the copy.
        run("decompress", str(store / "model.safetensors.jbr"), "--keep", "--base", str(copy))
        return
    err = fails(capsys, "decompress", str(parent), "--recursive").splitlines()
    assert len(err) == 1
    assert err[0].startswith(f"jabara: {parent}: {delta} are linked delta archives")
    assert on_disk(tmp_path) == before
    # Every archive left behind still restores.
    run("decompress", str(store / "model.safetensors.jbr"), "--keep", "--base", str(base))
    run("decompress", str(base), "--keep")


def test_decompress_recursive_leaves_out_a_checkpoint_of_links_only_as_compress_does(
    tmp_path: Path, capsys: Capture
) -> None:
    parent = tmp_path / "run"
    (first := parent / "checkpoint-2").mkdir(parents=True)
    (later := parent / "checkpoint-4").mkdir()
    (blobs := tmp_path / "blobs").mkdir()
    write_safetensors_file(first / "model.safetensors")
    write_safetensors_file(blobs / "model.safetensors")
    run("compress", str(first / "model.safetensors"))
    run("compress", str(blobs / "model.safetensors"))
    linked = link(blobs / "model.safetensors.jbr", later / "model.safetensors.jbr", "symbolic")
    capsys.readouterr()
    run("decompress", str(parent), "--recursive")
    out, err = capsys.readouterr()
    assert err == f"jabara: {linked}: is a symbolic link; left alone\n"
    assert str(later) not in out
    assert out.splitlines()[-1].startswith("total: 1 checkpoint, 0 skipped, ")
    (first / "model.safetensors").unlink()  # restored above; now only the directory of links is left
    assert fails(capsys, "decompress", str(parent), "--recursive").splitlines() == [
        f"jabara: {linked}: is a symbolic link; left alone",
        (
            f"jabara: {parent}: no checkpoint directories to restore, only directories of linked archives, which "
            "decompress leaves alone"
        ),
    ]


@pytest.mark.parametrize("kind", ["symbolic", "hard"])
@pytest.mark.parametrize("target", ["file", "directory"])
def test_decompress_keep_restores_through_a_linked_archive(
    tmp_path: Path, capsys: Capture, kind: str, target: str
) -> None:
    (blobs := tmp_path / "blobs").mkdir()
    write_safetensors_file(blobs / "model.safetensors")
    digest = sha(blobs / "model.safetensors")
    run("compress", str(blobs / "model.safetensors"))
    (snapshot := tmp_path / "snapshot").mkdir()
    linked = link(blobs / "model.safetensors.jbr", snapshot / "model.safetensors.jbr", kind)
    capsys.readouterr()
    run("decompress", "--keep", str(linked if target == "file" else snapshot))
    out, err = capsys.readouterr()
    assert (out, err) == (f"{snapshot / 'model.safetensors'}\n", "")
    assert sha(snapshot / "model.safetensors") == digest
    assert linked.exists()


@pytest.mark.parametrize("dry_run", [False, True], ids=["compress", "--dry-run"])
def test_compress_refuses_a_linked_file_named_on_its_own(tmp_path: Path, capsys: Capture, dry_run: bool) -> None:
    _, link, blob = linked_checkpoint(tmp_path)
    digest = sha(blob)
    err = fails_in_one_line(capsys, "compress", str(link), *(["--dry-run"] if dry_run else []))
    assert f"{link}: is a symbolic link" in err
    assert link.is_symlink()
    assert sha(blob) == digest


def split_with_linked_parts(tmp_path: Path, kind: str, numbers: tuple[int, ...]) -> Path:
    """`run/ckpt/model.safetensors.jbr` in three parts, the parts `numbers` of which are links to (symbolic) or second
    names of (hard) files in `blobs/`, beside a plain archive `other.safetensors.jbr`. Returns the first part."""
    (d := tmp_path / "run" / "ckpt").mkdir(parents=True)
    (blobs := tmp_path / "blobs").mkdir()
    for name in ("model", "other"):
        write_safetensors_file(d / f"{name}.safetensors")
    run("compress", str(d / "model.safetensors"), "--parts", "3")
    run("compress", str(d / "other.safetensors"))
    first = d / "model.safetensors.jbr"
    for n in numbers:
        part = part_path(first, n)
        link(part.replace(blobs / part.name), part, kind)
    return first


def linked_state(tmp_path: Path) -> dict[str, tuple[bool, int, str]]:
    """Every name of the split archive and of `blobs/`: whether it is a symbolic link, its inode, and its data."""
    names = [
        *sorted((tmp_path / "run" / "ckpt").glob("model.safetensors.jbr*")),
        *sorted((tmp_path / "blobs").iterdir()),
    ]
    return {str(p.relative_to(tmp_path)): (p.is_symlink(), p.stat().st_ino, sha(p)) for p in names}


@pytest.mark.parametrize("numbers", [(2,), (3,)], ids=["part 2", "part 3"])
@pytest.mark.parametrize("kind", ["symbolic", "hard"])
def test_decompress_leaves_a_split_archive_with_a_linked_later_part_alone(
    tmp_path: Path, capsys: Capture, kind: str, numbers: tuple[int, ...]
) -> None:
    # Deleting a linked part would leave its target behind, or keep its data under the other name.
    first = split_with_linked_parts(tmp_path, kind, numbers)
    linked = part_path(first, numbers[0])
    reason = "a symbolic link" if kind == "symbolic" else "one of 2 hard links to its data"
    d = first.parent
    before = linked_state(tmp_path)
    assert fails(capsys, "decompress", str(first)) == (
        f"jabara: {linked}: is {reason}; compress and decompress leave such a file alone\n"
    )
    assert linked_state(tmp_path) == before
    for target in ([str(d)], [str(d.parent), "--recursive"]):
        capsys.readouterr()
        run("decompress", *target)
        out, err = capsys.readouterr()
        assert f"{d / 'other.safetensors'}\n" in out
        assert err == f"jabara: {linked}: is {reason}; left alone\n"
        assert linked_state(tmp_path) == before
        assert not (d / "model.safetensors").exists()
        run("compress", str(d / "other.safetensors"))
    # Reading follows links: verify and a restore that keeps the archive work as for any archive.
    for argv in (["verify", str(first)], ["decompress", "--keep", str(first)]):
        run(*argv)
    write_safetensors_file(expected := tmp_path / "expected.safetensors")
    assert sha(d / "model.safetensors") == sha(expected)
    assert linked_state(tmp_path) == before


@pytest.mark.parametrize("kind", ["symbolic", "hard"])
def test_compress_does_not_replace_a_split_archive_with_a_linked_later_part(tmp_path: Path, kind: str) -> None:
    first = split_with_linked_parts(tmp_path, kind, (2,))
    linked = part_path(first, 2)
    source = first.with_suffix("")
    run("decompress", "--keep", str(first))
    before = linked_state(tmp_path)
    for call in (
        lambda: compress_file(source, keep=True, parts=3),
        lambda: compress_dir(first.parent, keep=True, parts=3),
    ):
        with pytest.raises(ValueError, match=f"^{re.escape(f'{linked}: is ')}.*; compress and decompress leave such"):
            call()
        assert linked_state(tmp_path) == before


def two_split_archives(d: Path, blobs: Path, kind: str) -> tuple[Path, Path]:
    """`a.safetensors.jbr` and `b.safetensors.jbr` in `d`, each in two parts, with part 2 of `b` a link into `blobs`:
    the linked archive comes second in name order. Returns their first parts."""
    d.mkdir(parents=True)
    blobs.mkdir(exist_ok=True)
    for name in ("a", "b"):
        write_safetensors_file(d / f"{name}.safetensors")
        run("compress", str(d / f"{name}.safetensors"), "--keep", "--parts", "2")
    a, b = d / "a.safetensors.jbr", d / "b.safetensors.jbr"
    part = part_path(b, 2)
    link(part.replace(blobs / f"{d.name}-{part.name}"), part, kind)
    return a, b


def parts_on_disk(*archives: Path) -> dict[str, tuple[bool, int, str]]:
    return {str(p): (p.is_symlink(), p.stat().st_ino, sha(p)) for a in archives for p in (a, *continuation_paths(a))}


@pytest.mark.parametrize("kind", ["symbolic", "hard"])
def test_compress_dir_refuses_a_linked_archive_before_it_replaces_any_other(tmp_path: Path, kind: str) -> None:
    # Checked after `a` was written, the refusal at `b` would roll back `a`'s new archive and leave `a` without one.
    a, b = two_split_archives(tmp_path / "ckpt", tmp_path / "blobs", kind)
    before = parts_on_disk(a, b)
    with pytest.raises(ValueError, match=f"^{re.escape(f'{part_path(b, 2)}: is ')}"):
        compress_dir(a.parent, keep=True, parts=2)
    assert parts_on_disk(a, b) == before


@pytest.mark.parametrize("form", ["decompress_dir", "directory", "--recursive"])
@pytest.mark.parametrize("kind", ["symbolic", "hard"])
def test_decompress_restores_the_others_when_the_linked_archive_is_not_first(
    tmp_path: Path, capsys: Capture, kind: str, form: str
) -> None:
    first = tmp_path / "run" / "ckpt-1"
    first.mkdir(parents=True)
    write_safetensors_file(first / "a.safetensors")
    run("compress", str(first / "a.safetensors"))
    a, b = two_split_archives(tmp_path / "run" / "ckpt-2", tmp_path / "blobs", kind)
    for f in (a, b):
        f.with_suffix("").unlink()
    before = parts_on_disk(b)
    capsys.readouterr()
    if form == "decompress_dir":
        with pytest.warns(LinkLeftAloneWarning, match=re.escape(f"{part_path(b, 2)}: is ")):
            assert decompress_dir(a.parent) == [a.with_suffix("")]
    else:
        run("decompress", *([str(a.parent)] if form == "directory" else [str(a.parent.parent), "--recursive"]))
        assert re.fullmatch(
            re.escape(f"jabara: {part_path(b, 2)}: is ") + r".*; left alone\n", capsys.readouterr().err
        )
    assert a.with_suffix("").exists()
    assert not a.exists()
    assert not b.with_suffix("").exists()
    assert parts_on_disk(b) == before
    assert (first / "a.safetensors").exists() == (form == "--recursive")


def test_dry_run_checks_names_not_contents(tmp_path: Path, capsys: Capture) -> None:
    # docs/reference/cli.md: a file that the real run cannot take apart is listed, then fails the whole checkpoint.
    (d := tmp_path / "ckpt").mkdir()
    write_safetensors_file(d / "model.safetensors")
    torch.save({"step": torch.ones(2)}, d / "optimizer.pt", _use_new_zipfile_serialization=False)
    before = on_disk(tmp_path)
    capsys.readouterr()
    run("compress", str(d), "--dry-run")
    lines = capsys.readouterr().out.splitlines()
    assert [ln.split(": ")[0] for ln in lines[:-1]] == [str(d / "model.safetensors"), str(d / "optimizer.pt")]
    assert all(": would compress, " in ln for ln in lines[:-1])
    err = fails_in_one_line(capsys, "compress", str(d))
    assert f"{d / 'optimizer.pt'}: a torch.save file in the legacy format" in err
    assert on_disk(tmp_path) == before
