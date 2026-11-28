"""scripts/integrations/check_upstream.py, offline: every script matches its upstream file, and an edit fails."""

from __future__ import annotations

import email.message
import hashlib
import http.client
import io
import json
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import pytest

INTEGRATIONS = Path(__file__).parents[2] / "scripts" / "integrations"
SCRIPTS = [entry["script"] for entry in json.loads((INTEGRATIONS / "upstream.json").read_text())["scripts"]]


def check(manifest: Path) -> subprocess.CompletedProcess[str]:
    checker = INTEGRATIONS / "check_upstream.py"
    return subprocess.run(
        [sys.executable, str(checker), f"--manifest={manifest}"],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_every_script_matches_its_upstream_file() -> None:
    result = check(INTEGRATIONS / "upstream.json")
    assert result.returncode == 0, result.stderr
    assert sorted(
        line.split()[1].rstrip(":") for line in result.stdout.splitlines() if line.startswith("ok ")
    ) == sorted(SCRIPTS)


@pytest.mark.parametrize("script", SCRIPTS)
def test_an_edit_outside_a_jabara_block_fails(tmp_path: Path, script: str) -> None:
    manifest = json.loads((INTEGRATIONS / "upstream.json").read_text())
    manifest["scripts"] = [entry for entry in manifest["scripts"] if entry["script"] == script]
    (tmp_path / "upstream.json").write_text(json.dumps(manifest))
    copy = tmp_path / script
    copy.parent.mkdir(parents=True)
    lines = (INTEGRATIONS / script).read_text().splitlines(keepends=True)
    inside, outside = False, []
    for i, line in enumerate(lines):
        if line.lstrip().startswith(("# >>> jabara", "# <<< jabara")):
            inside = line.lstrip().startswith("# >>>")
        elif not inside and line.strip():
            outside.append(i)
    edited = outside[len(outside) // 2]
    lines[edited] = lines[edited].rstrip("\n") + "  # edited\n"
    copy.write_text("".join(lines))

    result = check(tmp_path / "upstream.json")
    assert result.returncode == 1
    assert f"FAIL {script}: restored file does not have the recorded sha256" in result.stderr


def check_one(tmp_path: Path, script: bytes, upstream: bytes) -> subprocess.CompletedProcess[str]:
    """Check `script` against a manifest that records the hash of `upstream`."""
    entry = {"script": "s.py", "repository": "o/r", "path": "s.py", "tag": "v1", "commit": "0" * 40}
    entry["sha256"] = hashlib.sha256(upstream).hexdigest()
    (tmp_path / "upstream.json").write_text(json.dumps({"scripts": [entry]}))
    (tmp_path / "s.py").write_bytes(script)
    return check(tmp_path / "upstream.json")


@pytest.mark.parametrize(
    ("script", "problem"),
    [
        (
            b"a\n# >>> jabara: x\n# >>> jabara: y\n# <<< jabara\n",
            "line 3: block opened inside the block opened at line 2",
        ),
        (b"a\n# >>> jabara: x\nb\n", "line 2: block is never closed"),
        (b"a\n# <<< jabara\n", "line 2: '# <<< jabara' without an open block"),
        (b"a\n# >>> jabara\n# <<< jabara\n", "line 2: a block opens with '# >>> jabara: <what this block does>'"),
    ],
)
def test_a_malformed_block_fails(tmp_path: Path, script: bytes, problem: str) -> None:
    result = check_one(tmp_path, script, b"a\n")
    assert result.returncode == 1
    assert f"FAIL s.py: {problem}" in result.stderr


def test_a_changed_line_ending_fails(tmp_path: Path) -> None:
    assert check_one(tmp_path, b"a\n# >>> jabara: x\n# <<< jabara\nb\n", b"a\nb\n").returncode == 0
    result = check_one(tmp_path, b"a\r\n# >>> jabara: x\n# <<< jabara\nb\n", b"a\nb\n")
    assert result.returncode == 1
    assert "FAIL s.py: restored file does not have the recorded sha256" in result.stderr


def entry_json(tmp_path: Path, **fields: object) -> subprocess.CompletedProcess[str]:
    entry = {"script": "s.py", "repository": "o/r", "path": "s.py", "commit": "0" * 40, **fields}
    entry["sha256"] = hashlib.sha256(b"a\n").hexdigest()
    (tmp_path / "upstream.json").write_text(json.dumps({"scripts": [entry]}))
    (tmp_path / "s.py").write_bytes(b"a\n# >>> jabara: x\n# <<< jabara\n")
    return check(tmp_path / "upstream.json")


def test_an_entry_whose_repository_has_no_tags_says_so_with_a_null_tag(tmp_path: Path) -> None:
    result = entry_json(tmp_path, tag=None)
    assert result.returncode == 0, result.stderr
    assert f"ok s.py: o/r@{'0' * 12}:s.py plus 1 jabara blocks" in result.stdout


@pytest.mark.parametrize("fields", [{}, {"tag": ""}])
def test_an_entry_that_omits_its_tag_or_leaves_it_empty_is_rejected(tmp_path: Path, fields: dict[str, str]) -> None:
    result = entry_json(tmp_path, **fields)
    assert result.returncode != 0
    assert "tag" in result.stderr


def test_a_string_literal_that_spans_two_blocks_fails(tmp_path: Path) -> None:
    # Each block is fenced on its own lines, yet the string turns the upstream line between them into text.
    script = b'a\n# >>> jabara: x\ns = """\n# <<< jabara\nupstream()\n# >>> jabara: y\n"""\n# <<< jabara\nb\n'
    result = check_one(tmp_path, script, b"a\nupstream()\nb\n")
    assert result.returncode == 1
    assert "FAIL s.py: line 4: a fence line inside a multi-line string literal" in result.stderr


def test_an_f_string_that_spans_two_blocks_fails(tmp_path: Path) -> None:
    # Python 3.12 and later tokenize an f-string as FSTRING_START, FSTRING_MIDDLE, and FSTRING_END, not as one STRING.
    script = b'a\n# >>> jabara: x\ns = f"""\n# <<< jabara\nupstream()\n# >>> jabara: y\n"""\n# <<< jabara\nb\n'
    result = check_one(tmp_path, script, b"a\nupstream()\nb\n")
    assert result.returncode == 1
    assert "FAIL s.py: line 4: a fence line inside a multi-line string literal" in result.stderr


def test_a_fence_inside_a_nested_f_string_fails(tmp_path: Path) -> None:
    script = b"a\n# >>> jabara: x\ns = f\"\"\"{f'''\n# <<< jabara\nupstream()\n# >>> jabara: y\n'''}\"\"\"\n# <<< jabara\nb\n"
    result = check_one(tmp_path, script, b"a\nupstream()\nb\n")
    assert result.returncode == 1
    assert "FAIL s.py: line 4: a fence line inside a multi-line string literal" in result.stderr


# The fetch layer, with the HTTP layer replaced: no network.
sys.path.insert(0, str(INTEGRATIONS))
import check_upstream as cu


def http_error(code: int, headers: dict[str, str] | None = None, body: bytes = b"") -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://api.github.com/x", code, "x", Message_from(headers or {}), io.BytesIO(body))


def Message_from(headers: dict[str, str]) -> email.message.Message:
    message = email.message.Message()
    for key, value in headers.items():
        message[key] = value
    return message


@pytest.mark.parametrize(
    ("url", "token", "sent"),
    [
        ("https://api.github.com/repos/o/r/tags", "t0k", True),
        ("https://raw.githubusercontent.com/o/r/abc/f.py", "t0k", True),
        ("https://example.com/f.py", "t0k", False),
        ("http://api.github.com/repos/o/r/tags", "t0k", False),
        ("https://api.github.com.evil.example/x", "t0k", False),
        ("https://api.github.com/repos/o/r/tags", None, False),
    ],
)
def test_the_token_goes_only_to_github_hosts_over_https(
    monkeypatch: pytest.MonkeyPatch, url: str, token: str | None, sent: bool
) -> None:
    seen: list[urllib.request.Request] = []

    def record(request: urllib.request.Request) -> bytes:
        seen.append(request)
        return b""

    monkeypatch.setattr(cu, "_open", record)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    if token:
        monkeypatch.setenv("GITHUB_TOKEN", token)
    cu.fetch(url)
    assert seen[0].get_header("Authorization") == ("Bearer t0k" if sent else None)


def test_a_redirect_to_another_host_drops_the_token() -> None:
    handler = cu._KeepTokenOnGitHub()
    request = urllib.request.Request("https://api.github.com/x", headers={"Authorization": "Bearer t0k"})
    for target, kept in [("https://raw.githubusercontent.com/y", True), ("https://objects.example.com/y", False)]:
        new = handler.redirect_request(request, io.BytesIO(), 302, "Found", Message_from({}), target)
        assert new is not None
        assert (new.get_header("Authorization") == "Bearer t0k") is kept


class Run(NamedTuple):
    code: int
    out: str
    err: str


Effect = Exception | bytes | Callable[[urllib.request.Request], bytes]


def run_main_full(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, effect: Effect, *, tag: str | None = None, api: bytes = b"[]"
) -> Run:
    """Run `main --fetch` on one entry; `effect` answers the raw-file request and `api` answers the API requests."""
    entry = {"script": "s.py", "repository": "o/r", "path": "s.py", "tag": tag, "commit": "0" * 40}
    entry["sha256"] = hashlib.sha256(b"a\n").hexdigest()
    (tmp_path / "upstream.json").write_text(json.dumps({"scripts": [entry]}))
    (tmp_path / "s.py").write_bytes(b"a\n# >>> jabara: x\n# <<< jabara\n")

    def fake(request: urllib.request.Request) -> bytes:
        if callable(effect):
            return effect(request)
        if isinstance(effect, Exception):
            raise effect
        return effect if "raw." in request.full_url else api

    monkeypatch.setattr(cu, "_open", fake)
    monkeypatch.setattr(cu.time, "sleep", lambda _: None)
    out, err = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    code = cu.main(["--fetch", f"--manifest={tmp_path / 'upstream.json'}"])
    return Run(code, out.getvalue(), err.getvalue())


def run_main(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, effect: Exception | bytes) -> tuple[int, str]:
    result = run_main_full(monkeypatch, tmp_path, effect)
    return result.code, result.err


@pytest.mark.parametrize(
    "error",
    [
        http_error(403, {"x-ratelimit-remaining": "0"}, b"{}"),
        http_error(403, body=b'{"message": "API rate limit exceeded for 1.2.3.4"}'),
        http_error(429),
    ],
)
def test_a_rate_limit_is_reported_as_not_fetched_not_as_a_mismatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: Exception
) -> None:
    code, err = run_main(monkeypatch, tmp_path, error)
    assert code == cu.EXIT_UNREACHABLE == 3
    assert "could not fetch the upstream" in err
    assert "rate limit exceeded" in err
    assert "comparison with upstream was not made" in err
    assert "FAIL" not in err


def test_a_network_error_is_retried_a_bounded_number_of_times_then_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cu, "ATTEMPTS", 3)
    entry_effect = urllib.error.URLError("connection reset")
    code, err = run_main(monkeypatch, tmp_path, entry_effect)
    assert code == 3
    assert "connection reset" in err
    assert "after 3 attempts" in err
    assert "comparison with upstream was not made" in err


def test_a_client_error_that_is_not_a_rate_limit_is_reported_without_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    code, err = run_main(monkeypatch, tmp_path, http_error(404))
    assert code == 3
    assert "HTTP 404" in err


def test_a_real_mismatch_still_exits_with_the_mismatch_code(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    code, err = run_main(monkeypatch, tmp_path, b"changed upstream\n")
    assert code == cu.EXIT_MISMATCH == 1
    assert "does not have the recorded sha256" in err
    assert "could not fetch" not in err


def concrete_http_exceptions() -> list[type[Exception]]:
    found: list[type[Exception]] = []
    pending: list[type[Exception]] = [http.client.HTTPException]
    while pending:
        cls = pending.pop()
        if cls.__module__ == "http.client":  # libraries imported by other tests add subclasses of their own
            found.append(cls)
        pending.extend(cls.__subclasses__())
    return found


# What http.client raises while it reads a response (see its HTTPResponse.begin/read and _read_status): a connection
# that fails mid-response. Every HTTPException subclass is listed, so a class a future Python adds fails the test below.
MID_RESPONSE = [
    http.client.IncompleteRead(b"ab", 3),
    http.client.BadStatusLine("garbage"),
    http.client.RemoteDisconnected("Remote end closed connection without response"),
    http.client.LineTooLong("header line"),
    http.client.UnknownProtocol("HTTP/9"),
    http.client.UnknownTransferEncoding(),
    http.client.HTTPException("got more than 100 headers"),
    http.client.NotConnected(),
    http.client.CannotSendRequest(),
    http.client.CannotSendHeader(),
    http.client.ResponseNotReady(),
    http.client.UnimplementedFileMode(),
]


def test_every_http_client_exception_is_either_handled_here_or_deliberately_not() -> None:
    covered = {type(error) for error in MID_RESPONSE} | {http.client.InvalidURL, http.client.ImproperConnectionState}
    assert set(concrete_http_exceptions()) == covered


@pytest.mark.parametrize("error", MID_RESPONSE, ids=lambda e: type(e).__name__)
def test_a_connection_that_fails_mid_response_is_retried_then_reported_as_not_fetched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: Exception
) -> None:
    calls: list[str] = []

    def fail(request: urllib.request.Request) -> bytes:
        calls.append(request.full_url)
        raise error

    result = run_main_full(monkeypatch, tmp_path, fail)
    assert result.code == cu.EXIT_UNREACHABLE == 3
    assert len(calls) == cu.ATTEMPTS == 3
    assert f"after {cu.ATTEMPTS} attempts" in result.err
    assert type(error).__name__ in result.err
    assert "comparison with upstream was not made" in result.err
    assert "FAIL" not in result.err


def test_a_connection_that_fails_mid_response_once_is_retried_and_then_passes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []

    def flaky(request: urllib.request.Request) -> bytes:
        calls.append(request.full_url)
        if len(calls) == 1:
            raise http.client.IncompleteRead(b"a", 1)
        return b"a\n" if "raw." in request.full_url else b"[]"

    result = run_main_full(monkeypatch, tmp_path, flaky)
    assert result.code == 0, result.err
    assert len(calls) == 3  # the raw file twice, then the tag lookup


def test_a_url_http_client_rejects_is_reported_without_retry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[str] = []

    def reject(request: urllib.request.Request) -> bytes:
        calls.append(request.full_url)
        raise http.client.InvalidURL("URL can't contain control characters.")

    result = run_main_full(monkeypatch, tmp_path, reject)
    assert result.code == 3
    assert len(calls) == 1
    assert "invalid URL" in result.err
    assert "comparison with upstream was not made" in result.err


@pytest.mark.parametrize("tag", [None, "v1"])
@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"not json",
        b"<html>Bad gateway</html>",
        b"\xff\xff\xff\xff",
        b"null",
        b"{}",
        b"[{}]",
        b'[{"name": 5}]',
        b"[1]",
        b'{"sha": 5}',
        b'{"sha": null}',
    ],
)
def test_an_api_response_that_is_not_the_expected_json_is_reported_as_not_fetched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tag: str | None, body: bytes
) -> None:
    # None of these is a valid answer from either endpoint.
    result = run_main_full(monkeypatch, tmp_path, b"a\n", tag=tag, api=body)
    assert result.code == 3
    assert "response could not be read" in result.err
    assert "comparison with upstream was not made" in result.err
    assert "FAIL" not in result.err
    assert "ok s.py" not in result.out
