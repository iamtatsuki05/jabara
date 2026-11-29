"""Compare the smoke-chain results of two commits: what a refactoring of `src/jabara_experiments` must not change.

`_build_smoke` of `test_report.py` writes the results of every stage and the report under `<basetemp>/report-smoke/`
when pytest-xdist is off. Build that tree twice at the base commit and once at the head, each in its own directory:

    uv run pytest tests/jabara_experiments/test_report.py -k recomputation -p no:xdist --basetemp=<directory>

then compare the three:

    uv run python -m tests.jabara_experiments.smoke_diff <base 1> <base 2> <head>

It reads every `*.json` under `report-smoke/` and every file under `report-smoke/out/generated/`. A value that
differs between the two base trees is noise (a timing, or the SHA-256 of a file that holds one) and is left out, at
every index of the lists it is in: the clock is coarse enough that one of a thousand short timings comes out equal
twice.
Every other value that differs between the first base tree and the head is printed, and so is a file that only one
of them has; the exit status is then 1. Each field left out as noise is printed as a `noise:` line, so a reader sees
whether a value they care about was compared.

Two base trees do not show that a value is noise when it is coarse enough to come out equal twice. Three kinds of
value are therefore left out for what they are: the fields `IGNORED`; the files `RUN_FILES` and what a result records
of them; and what the report marks as measured on a machine (`machine` of a key or of a table cell), in numbers.json
(`MEASURED`) and on the line of a generated file that prints it.

The directory of a tree and the commit it was built at are replaced by `<root>` and `<commit>` wherever they occur.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from jabara_experiments.common.environment import VOLATILE

# `run_key` and `code_sha256` change with every edit under src/ (`RunEnvironment.identity()` holds `code_sha256`).
IGNORED = frozenset({"run_key", "code_sha256", *VOLATILE})
# Files of a `Trainer` checkpoint that hold its own timing metrics and its output directory.
RUN_FILES = frozenset({"trainer_state.json", "training_args.bin"})
MEASURED = frozenset({"value", "value_ja", "number", "two_significant_digits"})
MISSING = "<missing>"

Tree = dict[str, dict[str, object]]  # file -> place in the file -> value


def _flatten(node: object, place: str, out: dict[str, object]) -> None:
    if isinstance(node, dict):
        if node.get("name") in RUN_FILES:
            return
        skipped = IGNORED | RUN_FILES | (MEASURED if node.get("machine") and "number" in node else frozenset())
        for key, value in node.items():
            if key not in skipped:
                _flatten(value, f"{place}.{key}", out)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            _flatten(value, f"{place}[{i}]", out)
    else:
        out[place] = node


def load(tree: Path) -> Tree:
    """The values of the smoke tree under `tree`: a JSON file by the path to each scalar, any other file by line.
    Numbers stay as the text the file holds, so `1` and `1.0` differ and `NaN` equals `NaN`."""
    root = tree.resolve() / "report-smoke"
    if not (root / "report.json").is_file():  # written last by `_build_smoke`
        raise SystemExit(f"{tree}: no report-smoke/report.json; build the tree as the module docstring says")
    numbers = json.loads((root / "out" / "numbers.json").read_bytes())
    commit = numbers["sources"][0]["git_commit"]
    measured_keys = tuple(f"\\jbrset{{{k['key']}}}" for k in numbers["keys"] if k["machine"])
    measured_rows = {
        (table["file"], i)
        for table in numbers["tables"]
        for i, row in enumerate(table["rows"], 1)
        if any(cell["machine"] for cell in row)
    }
    out: Tree = {}
    for path in sorted([*root.rglob("*.json"), *(root / "out" / "generated").iterdir()]):
        if path.name in RUN_FILES:
            continue
        text = path.read_text(encoding="utf-8").replace(str(root.parent), "<root>").replace(commit, "<commit>")
        values: dict[str, object] = {}
        if path.suffix == ".json":
            _flatten(json.loads(text, parse_float=str, parse_constant=str), "", values)
        else:
            values = {
                f" line {i}": line
                for i, line in enumerate(text.splitlines(), 1)
                if not line.startswith(measured_keys) and (path.name, i) not in measured_rows
            }
        out[path.relative_to(root).as_posix()] = values
    return out


def _field(place: str) -> str:
    """`place` without its list indices."""
    return re.sub(r"\[\d+\]", "[]", place)


def noise(base_a: Tree, base_b: Tree) -> set[tuple[str, str]]:
    """The (file, field) pairs with a value that differs between two trees of one commit."""
    return {
        (name, _field(place))
        for name in base_a.keys() | base_b.keys()
        for place in base_a.get(name, {}).keys() | base_b.get(name, {}).keys()
        if base_a.get(name, {}).get(place, MISSING) != base_b.get(name, {}).get(place, MISSING)
    }


def diff(base_a: Tree, base_b: Tree, head: Tree) -> list[str]:
    """One line per file that only `base_a` or only `head` has, per value that differs between them, and per file
    whose shared fields are in another order, leaving out what `noise(base_a, base_b)` names and the files that
    only one of the base trees has."""
    left_out = noise(base_a, base_b)
    out = [
        f"{name}: only at the {'base' if name in base_a else 'head'}"
        for name in sorted(base_a.keys() ^ head.keys())
        if (name in base_a) == (name in base_b)
    ]
    for name in sorted(base_a.keys() & head.keys()):
        a, h = base_a[name], head[name]
        out += [
            f"{name}:{place}: {a.get(place, MISSING)!r} at the base, {h.get(place, MISSING)!r} at the head"
            for place in dict.fromkeys([*a, *h])
            if (name, _field(place)) not in left_out and a.get(place, MISSING) != h.get(place, MISSING)
        ]
        if [p for p in a if p in h] != [p for p in h if p in a]:
            out.append(f"{name}: the fields are in another order")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    base_a, base_b, head = (load(Path(arg)) for arg in sys.argv[1:])
    differences = diff(base_a, base_b, head)
    left_out = noise(base_a, base_b)
    values = [(name, place) for name, places in base_a.items() for place in places]
    print(
        *(f"noise: {name}:{field}" for name, field in sorted(left_out)),
        *differences,
        f"{len(differences)} differences: {len(values)} values in {len(base_a)} files of the base, "
        f"{sum((name, _field(place)) in left_out for name, place in values)} of them left out as noise between the "
        "two base trees",
        sep="\n",
    )
    sys.exit(1 if differences else 0)
