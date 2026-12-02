"""Mutated command lines: each one either does what its documented reading says or changes nothing.

Valid command lines are mutated (tokens inserted, dropped, duplicated, swapped, misspelled; `--`, numbers, and
flags of other commands added). `reading` models the numbered parsing rules in DESIGN.md, "CLI", in their order,
without argparse. For each mutated line it says help, usage error, or the canonical command line it means. The
mutated line runs on one copy of a checkpoint tree and, when valid, the canonical line on another; exit code, output,
and the resulting tree must match. Any line that does not exit 0, or prints help, must leave its tree byte-identical.

The canonical line goes through the same parser and command as the mutated one, so a fault both spellings share (a
flag dropped on every spelling, say) passes here; the tests in test_cli.py pin each documented effect directly.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import io
import random
import shutil
from pathlib import Path

import pytest

from jabara.cli import main
from tests.jabara.test_cli import changed_copy, sha, tree
from tests.jabara.test_files import write_safetensors_file

SWITCH, COUNT, PATH, VALUE = "switch", "count", "path", "value"
# Each command: the fewest and the most positional arguments it takes, and its flags.
SPEC: dict[str, tuple[tuple[int, int], dict[str, str]]] = {
    "compress": ((1, 1), {"keep": SWITCH, "threads": COUNT, "base": PATH}),
    "decompress": ((1, 1), {"keep": SWITCH, "threads": COUNT, "base": PATH}),
    "ls": ((1, 1), {"json": SWITCH}),
    "verify": ((1, 1), {"threads": COUNT, "base": PATH}),
    "export-weights": ((2, 2), {}),
    "bench": ((1, 1), {"json": SWITCH, "base": PATH, "repeats": COUNT, "threads": COUNT, "candidates": VALUE}),
    "codecs": ((0, 1), {"long": SWITCH, "json": SWITCH}),
}
HELP, USAGE = "help", "usage"

BASE = "arch/model.safetensors.jbr"
SEEDS = [
    ["compress", "ckpt"],
    ["compress", "ckpt", "--keep"],
    ["compress", "--keep=false", "run#2"],
    ["compress", "123", "--keep=true", "--threads", "2"],
    ["compress", "@run", "--keep"],
    ["ls", "arch", "--json=true"],
    ["compress", "./-1", "--keep"],
    ["compress", "ckpt/model.safetensors", "--base", BASE, "--keep"],
    ["decompress", "arch"],
    ["decompress", BASE, "--keep", "--threads=1"],
    ["decompress", "delta/model.safetensors.jbr", "--base", BASE],
    ["ls", "arch", "--json"],
    ["verify", "delta/model.safetensors.jbr", "--base", BASE, "--threads", "2"],
    ["export-weights", BASE, "new.safetensors"],
    ["export-weights", BASE, "out.safetensors"],
    ["bench", "ckpt", "--repeats", "1", "--candidates", "raw/1,zstd/1", "--json"],
    ["codecs"],
    ["codecs", "--long"],
    ["codecs", "raw/1", "--json"],
]
POOL = [
    *SPEC,
    *(f"--{flag}" for _, flags in SPEC.values() for flag in flags),
    "--keep=true", "--keep=false", "--keep=0", "--keep=FALSE", "--json=false", "--json=1",
    "--threads=0", "--threads=2", "--repeats=1", "--candidates=raw/1", f"--base={BASE}",
    "-h", "-H", "--help", "-hx", "-hh", "-Hx", "--help=x", "-k", "-t", "-b", "--kepp", "--nokeep", "--kepp now", "--thr", "--bas",
    "@run", "@args", "@", "--keep=True", "--json=TRUE", "--repeats=", "--threads=+1", "--threads= 1", "--no-keep",
    "--keep_", "--", "-", "-1", "-1e3", "-1k", "./-1", "", "0", "1", "2", "123", "1e3", "1_0", "\u0662", "--threads=\u0662",
    "True", "None", "a,b", "x=y", "run#2", "ckpt", "arch", BASE, "out.safetensors", "raw/1",
]  # fmt: skip


def reading(argv: list[str]) -> str | list[str]:
    """HELP, USAGE, or the canonical command line that `argv` means under the documented rules (numbered as in
    DESIGN.md)."""
    if "-h" in argv or "-H" in argv or "--help" in argv:  # 1
        return HELP
    if "--" in argv:  # 2
        return USAGE
    if not argv or argv[0] not in SPEC:
        return USAGE
    (fewest, most), flags = SPEC[argv[0]]
    positionals: list[str] = []
    values: dict[str, str | bool] = {}
    rest = iter(argv[1:])
    for token in rest:
        if not token.startswith("-"):  # 4: a path, never empty
            if not token:
                return USAGE
            positionals.append(token)
            continue
        name, eq, value = token[2:].partition("=")  # 3: a flag of this command, or an error
        if not token.startswith("--") or name not in flags:
            return USAGE
        if flags[name] == SWITCH:  # 5
            if eq and value not in ("true", "false"):
                return USAGE
            values[name] = not eq or value == "true"
            continue
        if not eq:
            value = next(rest, "-")  # a missing value is an error, as one that starts with "-" is
        if value.startswith("-"):  # 3: never a value
            return USAGE
        if flags[name] == COUNT and not (value.isascii() and value.isdigit() and int(value) >= 1):  # 6
            return USAGE
        if flags[name] == PATH and not value:  # 4
            return USAGE
        values[name] = value
    if not fewest <= len(positionals) <= most:  # 4
        return USAGE
    canonical = [argv[0], *positionals]
    for name, given in values.items():
        if given is True:
            canonical.append(f"--{name}")
        elif given is not False:
            canonical.append(f"--{name}={given}")
    return canonical


def misspell(rng: random.Random, token: str) -> str:
    if not token:
        return rng.choice("-ka")
    i = rng.randrange(len(token))
    return rng.choice(
        [
            token[:i] + token[i + 1 :],
            token[:i] + token[i] + token[i:],
            token[:i] + rng.choice("-=_ke1") + token[i:],
            token[:i] + token[i:].swapcase(),
            token[:i] + token[i + 1 : i + 2] + token[i : i + 1] + token[i + 2 :],
        ]
    )


def mutate(rng: random.Random, argv: list[str]) -> list[str]:
    argv = list(argv)
    for _ in range(rng.randint(1, 3)):
        op = rng.choice(["insert", "insert", "drop", "duplicate", "misspell", "swap", "dash"])
        i = rng.randrange(len(argv)) if argv else 0
        if op == "insert" or not argv:
            argv.insert(rng.randint(0, len(argv)), rng.choice(POOL))
        elif op == "drop":
            del argv[i]
        elif op == "duplicate":
            argv.insert(rng.randint(0, len(argv)), argv[i])
        elif op == "misspell":
            argv[i] = misspell(rng, argv[i])
        elif op == "swap" and i + 1 < len(argv):
            argv[i], argv[i + 1] = argv[i + 1], argv[i]
        elif op == "dash":
            argv.insert(rng.randint(0, len(argv)), "--")
    return argv


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("template")
    for d in ("ckpt", "arch", "delta", "run#2", "123", "-1", "@run"):
        (root / d).mkdir()
    for d in ("ckpt", "run#2", "123", "-1", "@run"):
        write_safetensors_file(root / d / "model.safetensors")
    (root / "ckpt" / "config.json").write_text("{}")
    write_safetensors_file(root / "arch" / "model.safetensors")
    changed_copy(root / "arch" / "model.safetensors", root / "delta" / "model.safetensors")
    write_safetensors_file(root / "out.safetensors")
    # Would be read as arguments if the parser expanded `@file`; as a path it is refused or compresses nothing.
    (root / "@args").write_text("--keep\n--bogus\n")
    main(["compress", str(root / "arch")])
    main(["compress", str(root / "delta" / "model.safetensors"), "--base", str(root / BASE)])
    return root


@pytest.fixture
def cached_class_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each `main` call builds its parsers, and Tap reads the source of every parser class with `inspect.getsource`.
    Before Python 3.13 that parses the whole module for each class, which made a case ten times slower on 3.10 than on
    3.13. The source does not change during a case, so the parsers built are the same."""
    getsource = inspect.getsource
    cached = functools.cache(getsource)
    monkeypatch.setattr(inspect, "getsource", lambda obj: cached(obj) if isinstance(obj, type) else getsource(obj))


def invoke(root: Path, argv: list[str], monkeypatch: pytest.MonkeyPatch) -> tuple[int, str]:
    """Run `argv` in `root`; return the exit code and standard output. The working directory is restored after the
    call, because Windows cannot delete the directory a process works in."""
    out = io.StringIO()
    code = 0
    with monkeypatch.context() as m, contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        m.chdir(root)
        try:
            main(argv)
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
    return code, out.getvalue()


def test_reading_matches_the_documented_examples() -> None:
    assert reading(["compress", "run#2", "--keep=false"]) == ["compress", "run#2"]
    assert reading(["compress", "--base", "123", "x"]) == ["compress", "x", "--base=123"]
    assert reading(["compress", "x", "--keep", "--keep=false"]) == ["compress", "x"]
    assert reading(["compress", "./-1"]) == ["compress", "./-1"]
    for argv in (
        ["compress", "-1"],
        ["compress", "-1e3"],
        ["compress", "x", "--base", "-1"],
        ["compress", ""],
        ["compress", "x", "--base="],
        ["bench", "x", "--threads", "-1"],
        ["compress", "x", "--threads=\u0662"],
        ["compress", "x", "--keep", "false"],
        ["compress", "x", "--"],
        ["compress", "x", "-k"],
        ["compress", "x", "--keep_"],
        ["compress", "x", "--no-keep"],
        ["compress", "x", "--keep=True"],
        ["compress", "x", "-hx"],
        ["compress", "--kepp now"],
        [],
    ):
        assert reading(argv) == USAGE, argv
    assert reading(["frobnicate", "-h"]) == HELP
    assert reading(["compress", "x", "-H"]) == HELP
    assert reading(["compress", "--", "--kepp", "-h"]) == HELP


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.usefixtures("cached_class_source")
def test_a_mutated_command_line_does_what_it_reads_as_or_nothing(
    template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    rng = random.Random(seed)
    original = tree(template)
    for case in range(75):
        argv = mutate(rng, rng.choice(SEEDS))
        expected = reading(argv)
        got_root, want_root = tmp_path / f"{case}-got", tmp_path / f"{case}-want"
        shutil.copytree(template, got_root)
        code, out = invoke(got_root, argv, monkeypatch)
        got = tree(got_root)
        where = f"seed {seed} case {case}: {argv} reads as {expected}"
        if code != 0 or expected == HELP:
            assert got == original, where
        if expected == HELP:
            assert (code, out[:13]) == (0, "usage: jabara"), where
        elif expected == USAGE:
            assert (code, out) == (2, ""), where
        else:
            assert isinstance(expected, list)
            shutil.copytree(template, want_root)
            want_code, want_out = invoke(want_root, expected, monkeypatch)
            assert (code, got) == (want_code, tree(want_root)), where
            if argv[0] != "bench":
                assert out == want_out, where
            shutil.rmtree(want_root)
        shutil.rmtree(got_root)
    assert sha(template / BASE)
    assert tree(template) == original
