"""Check that each integration script is its upstream file plus fenced Jabara blocks, and nothing else.

For every script in upstream.json, drop each block from `# >>> jabara: <what it does>` to `# <<< jabara`, except
that a `# upstream: <line>` comment inside a block becomes `<line>` at the comment's indentation again. The result
must have the SHA-256 recorded for the upstream file. `--fetch` also downloads the upstream file at the recorded
commit, checks the recorded tag and hash against it, and names the first line where the restored file differs.

    python scripts/integrations/check_upstream.py [--fetch] [--manifest PATH]

`--fetch` sends the GITHUB_TOKEN environment variable, when set, to api.github.com and raw.githubusercontent.com
only, over HTTPS (and never follows a redirect to another host with it); without it the requests are anonymous.

Exit status:
  0  every script matches its upstream file
  1  a script differs from its upstream file or from the manifest (also an uncaught error, such as an invalid manifest)
  2  bad command line (argparse)
  3  --fetch could not get an answer from the upstream, so the comparison was not made: a rate limit (not retried), a network
     failure, a broken connection or an HTTP 5xx (each tried 3 times), a response that could not be read, a request refused
     with another 4xx status, or a GITHUB_TOKEN that is not a valid header value
  4  the pinned upstream no longer exists at that address (HTTP 404 or 410 for the file, the tag or the repository),
     so the comparison was not made; not transient, so not retried: update upstream.json
When a script already differed, the status stays 1 whatever a later script returns.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import os
import re
import sys
import time
import tokenize
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import IO

from pydantic import BaseModel, ConfigDict, Field

OPEN = "# >>> jabara"
CLOSE = "# <<< jabara"
UPSTREAM = "# upstream: "

EXIT_MISMATCH = 1
EXIT_UNREACHABLE = 3
EXIT_UPSTREAM_GONE = 4
# The only hosts that receive the token. The commit is part of the raw-content URL, and the REST API answers the tag
# questions; a GITHUB_TOKEN in Actions raises the API limit from 60 requests an hour per IP address to 1,000 per repository.
TOKEN_HOSTS = frozenset({"api.github.com", "raw.githubusercontent.com"})
# Printable ASCII without a space, which every GitHub token is. http.client rejects a header value with a line break or
# a null byte in a ValueError that quotes the value, so the token is checked before it is put in a header.
TOKEN_PATTERN = re.compile(r"[\x21-\x7e]+")
ATTEMPTS = 3
RETRY_DELAY_SECONDS = 2.0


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
    for number, (a, b) in enumerate(zip(want, got, strict=False), start=1):
        if a != b:
            return f"line {number}: upstream {a!r}, restored {b!r}"
    shorter = "restored" if len(got) < len(want) else "upstream"
    return f"line {min(len(want), len(got)) + 1}: {shorter} file ends here"


class FetchError(RuntimeError):
    """The upstream could not be fetched, so nothing was compared."""


class UpstreamGone(FetchError):  # noqa: N818 - names what happened; the docs and tests use the name
    """The file, tag or repository the manifest pins does not exist (HTTP 404 or 410): not transient, not a mismatch."""


def sends_token(url: str) -> bool:
    parts = urllib.parse.urlsplit(url)
    return parts.scheme == "https" and parts.hostname in TOKEN_HOSTS


class _KeepTokenOnGitHub(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and not sends_token(newurl):
            new.headers.pop("Authorization", None)
            new.unredirected_hdrs.pop("Authorization", None)
        return new


_OPENER = urllib.request.build_opener(_KeepTokenOnGitHub)


def _open(request: urllib.request.Request) -> bytes:
    with _OPENER.open(request, timeout=30) as response:
        data: bytes = response.read()
    return data


def is_rate_limited(error: urllib.error.HTTPError) -> bool:
    if error.code not in (HTTPStatus.FORBIDDEN, HTTPStatus.TOO_MANY_REQUESTS):
        return False
    return (
        error.headers.get("x-ratelimit-remaining") == "0"
        or error.code == HTTPStatus.TOO_MANY_REQUESTS
        or b"rate limit" in error.read().lower()
    )


def fetch(url: str) -> bytes:
    """GET `url`; a transient failure is tried ATTEMPTS times, and a failure that stays is a FetchError."""
    request = urllib.request.Request(url)
    token = os.environ.get("GITHUB_TOKEN")
    if token and sends_token(url):
        if not TOKEN_PATTERN.fullmatch(token):
            raise FetchError("GITHUB_TOKEN is not a valid HTTP header value (printable ASCII without spaces)")
        request.add_header("Authorization", f"Bearer {token}")
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return _open(request)
        except urllib.error.HTTPError as e:
            if is_rate_limited(e):
                # The limit resets in minutes to an hour, so waiting seconds cannot help.
                raise FetchError(f"rate limit exceeded fetching {url} (HTTP {e.code})") from e
            if e.code in (404, 410):
                raise UpstreamGone(f"HTTP {e.code} fetching {url}") from e
            if e.code < HTTPStatus.INTERNAL_SERVER_ERROR:
                raise FetchError(f"HTTP {e.code} fetching {url}") from e
            reason = f"HTTP {e.code}"
        except http.client.InvalidURL as e:
            # The URL is built from the manifest, so asking again cannot help.
            raise FetchError(f"invalid URL {url}") from e
        except http.client.HTTPException as e:
            # The response broke off or was not HTTP (IncompleteRead, BadStatusLine, LineTooLong, ...): a read fails
            # this way when the connection does, and urllib does not wrap it in a URLError. The class name is enough.
            reason = f"connection failed mid-response ({type(e).__name__})"
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = str(getattr(e, "reason", e))
        if attempt == ATTEMPTS:
            raise FetchError(f"{reason} fetching {url}, after {ATTEMPTS} attempts")
        time.sleep(RETRY_DELAY_SECONDS * attempt)
    raise AssertionError("unreachable")


def fetch_json(url: str) -> object:
    """GET `url` and parse it; a body that is not JSON is a FetchError, as the answer cannot be compared."""
    try:
        return json.loads(fetch(url))
    except ValueError as e:  # JSONDecodeError and UnicodeDecodeError
        raise FetchError(f"response could not be read: {url} did not return JSON") from e


def fetch_tags(repository: str) -> list[str]:
    """Names of the newest tag (at most one) of `repository`."""
    url = f"https://api.github.com/repos/{repository}/tags?per_page=1"
    tags = fetch_json(url)
    if not isinstance(tags, list) or not all(isinstance(t, dict) and isinstance(t.get("name"), str) for t in tags):
        raise FetchError(f"response could not be read: {url} did not return a list of tags")
    return [t["name"] for t in tags]


def fetch_tag_commit(repository: str, tag: str) -> str:
    url = f"https://api.github.com/repos/{repository}/commits/{tag}"
    commit = fetch_json(url)
    if not isinstance(commit, dict) or not isinstance(commit.get("sha"), str):
        raise FetchError(f"response could not be read: {url} did not return a commit with a sha")
    sha: str = commit["sha"]
    return sha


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
            tags = fetch_tags(entry.repository)
            if tags:
                problems.append(f"the manifest records no tag, but {entry.repository} has tag {tags[0]}")
        else:
            sha = fetch_tag_commit(entry.repository, entry.tag)
            if sha != entry.commit:
                problems.append(f"tag {entry.tag} points to {sha}, not the recorded commit {entry.commit}")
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
    paragraphs = __doc__.split("\n\n")
    parser = argparse.ArgumentParser(
        description=paragraphs[0], epilog=paragraphs[-1], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("upstream.json"))
    parser.add_argument("--fetch", action="store_true", help="download each upstream file and verify the manifest")
    args = parser.parse_args(argv)
    manifest = Manifest.model_validate_json(args.manifest.read_text(encoding="utf-8"))
    failed = False
    for entry in manifest.scripts:
        try:
            problems = check(entry, args.manifest.parent, online=args.fetch)
        except UpstreamGone as e:
            print(
                f"ERROR the pinned upstream for {entry.script} no longer exists at that address: {e}", file=sys.stderr
            )
            print(
                "The comparison with upstream was not made; this is not a transient failure and not a mismatch. "
                "Check the repository, tag and path in the manifest, then update upstream.json.",
                file=sys.stderr,
            )
            return EXIT_MISMATCH if failed else EXIT_UPSTREAM_GONE
        except FetchError as e:
            print(f"ERROR could not fetch the upstream for {entry.script}: {e}", file=sys.stderr)
            print("The comparison with upstream was not made; this is not a mismatch.", file=sys.stderr)
            return EXIT_MISMATCH if failed else EXIT_UNREACHABLE
        for problem in problems:
            print(f"FAIL {entry.script}: {problem}", file=sys.stderr)
            failed = True
    return EXIT_MISMATCH if failed else 0


if __name__ == "__main__":
    sys.exit(main())
