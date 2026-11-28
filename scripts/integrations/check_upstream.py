"""Check that each integration script is its upstream file plus fenced Jabara blocks, and nothing else.

For every script in upstream.json, drop each block from `# >>> jabara: <what it does>` to `# <<< jabara`, except
that a `# upstream: <line>` comment inside a block becomes `<line>` at the comment's indentation again. The result
must have the SHA-256 recorded for the upstream file. `--fetch` also downloads the upstream file at the recorded
commit, checks the recorded tag and hash against it, and names the first line where the restored file differs.

    python scripts/integrations/check_upstream.py [--fetch] [--manifest PATH]

Exit status 0 when every script matches, 1 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tokenize
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

OPEN = "# >>> jabara"
CLOSE = "# <<< jabara"
UPSTREAM = "# upstream: "


class UpstreamFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    script: str = Field(description="Path of the script, relative to the manifest's directory.")
    repository: str = Field(pattern=r"^[\w.-]+/[\w.-]+$", description="GitHub repository, as owner/name.")
    path: str = Field(description="Path of the upstream file in that repository.")
    tag: str | None = Field(
        min_length=1,
        description="Release tag the file was copied from; null, written out, when the repository has no tags.",
    )
    commit: str = Field(pattern=r"^[0-9a-f]{40}$", description="Commit the file was copied from.")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$", description="SHA-256 of the upstream file at that commit.")


class Manifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    scripts: list[UpstreamFile] = Field(min_length=1, description="One entry per integration script.")


class FenceError(ValueError):
    pass


@dataclass(frozen=True)
class Block:
    line: int
    description: str


def string_lines(text: str) -> set[int]:
    """Lines after the first of every multi-line string literal: a fence there would hide upstream lines in a string."""
    lines: set[int] = set()
    # Python 3.12 and later split an f-string into FSTRING_START ... FSTRING_END (nested ones included) where earlier
    # versions give one STRING; getattr keeps this running where those token types do not exist.
    fstring_start, fstring_end = getattr(tokenize, "FSTRING_START", None), getattr(tokenize, "FSTRING_END", None)
    opened: list[int] = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.STRING:
                lines.update(range(token.start[0] + 1, token.end[0] + 1))
            elif token.type == fstring_start:
                opened.append(token.start[0])
            elif token.type == fstring_end:
                lines.update(range(opened.pop() + 1, token.end[0] + 1))
    except (tokenize.TokenError, SyntaxError) as e:
        raise FenceError(f"cannot tokenize the script as Python: {e}") from e
    return lines


def restore(text: str) -> tuple[str, list[Block]]:
    """Return `text` with every Jabara block removed and its `# upstream: ` lines put back, and the blocks found."""
    out: list[str] = []
    blocks: list[Block] = []
    inside = False
    strings = string_lines(text)
    for number, line in enumerate(text.splitlines(keepends=True), start=1):
        body = line.lstrip(" ")
        indent = line[: len(line) - len(body)]
        if number in strings and body.startswith((OPEN, CLOSE)):
            raise FenceError(f"line {number}: a fence line inside a multi-line string literal")
        if body.startswith(OPEN):
            if inside:
                raise FenceError(f"line {number}: block opened inside the block opened at line {blocks[-1].line}")
            description = body[len(OPEN) :].strip()
            if not description.startswith(": ") or not description[2:].strip():
                raise FenceError(f"line {number}: a block opens with '{OPEN}: <what this block does>'")
            description = description[2:].strip()
            blocks.append(Block(number, description))
            inside = True
        elif body.rstrip("\r\n") == CLOSE:
            if not inside:
                raise FenceError(f"line {number}: '{CLOSE}' without an open block")
            inside = False
        elif inside and body.startswith(UPSTREAM):
            out.append(indent + body[len(UPSTREAM) :])
        elif not inside:
            out.append(line)
    if inside:
        raise FenceError(f"line {blocks[-1].line}: block is never closed with '{CLOSE}'")
    return "".join(out), blocks


def first_difference(restored: str, upstream: str) -> str:
    want, got = upstream.splitlines(keepends=True), restored.splitlines(keepends=True)
    for number, (a, b) in enumerate(zip(want, got), start=1):
        if a != b:
            return f"line {number}: upstream {a!r}, restored {b!r}"
    shorter = "restored" if len(got) < len(want) else "upstream"
    return f"line {min(len(want), len(got)) + 1}: {shorter} file ends here"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=30) as response:
        data: bytes = response.read()
    return data


def check(entry: UpstreamFile, root: Path, *, online: bool) -> list[str]:
    """Check one script; return the problems found, empty when it matches."""
    try:
        restored, blocks = restore((root / entry.script).read_bytes().decode("utf-8"))
    except FenceError as e:
        return [str(e)]
    problems: list[str] = []
    upstream: bytes | None = None
    if online:
        upstream = fetch(f"https://raw.githubusercontent.com/{entry.repository}/{entry.commit}/{entry.path}")
        if hashlib.sha256(upstream).hexdigest() != entry.sha256:
            problems.append(f"upstream file at {entry.commit} does not have the recorded sha256")
        if entry.tag is None:
            tags = json.loads(fetch(f"https://api.github.com/repos/{entry.repository}/tags?per_page=1"))
            if tags:
                problems.append(f"the manifest records no tag, but {entry.repository} has tag {tags[0]['name']}")
        else:
            api = json.loads(fetch(f"https://api.github.com/repos/{entry.repository}/commits/{entry.tag}"))
            if api["sha"] != entry.commit:
                problems.append(f"tag {entry.tag} points to {api['sha']}, not the recorded commit {entry.commit}")
    if hashlib.sha256(restored.encode("utf-8")).hexdigest() != entry.sha256:
        if upstream is None:
            problems.append("restored file does not have the recorded sha256 (run with --fetch to see the line)")
        else:
            problems.append(f"restored file differs from upstream: {first_difference(restored, upstream.decode())}")
    if not problems:
        print(
            f"ok {entry.script}: {entry.repository}@{entry.tag or entry.commit[:12]}:{entry.path} plus {len(blocks)} jabara blocks"
        )
        for block in blocks:
            print(f"  line {block.line}: {block.description}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("upstream.json"))
    parser.add_argument("--fetch", action="store_true", help="download each upstream file and verify the manifest")
    args = parser.parse_args(argv)
    manifest = Manifest.model_validate_json(args.manifest.read_text(encoding="utf-8"))
    failed = False
    for entry in manifest.scripts:
        for problem in check(entry, args.manifest.parent, online=args.fetch):
            print(f"FAIL {entry.script}: {problem}", file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
