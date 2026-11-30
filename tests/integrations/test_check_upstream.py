"""scripts/integrations/check_upstream.py, offline: every script matches its upstream file, and an edit fails."""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import subprocess
import sys
import time
import traceback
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
import check_upstream as cu  # noqa: E402 - importable once INTEGRATIONS is on sys.path


def http_error(code: int, headers: dict[str, str] | None = None, body: bytes = b"") -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://api.github.com/x", code, "x", message_from(headers or {}), io.BytesIO(body))


def message_from(headers: dict[str, str]) -> http.client.HTTPMessage:
    message = http.client.HTTPMessage()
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
        new = handler.redirect_request(request, io.BytesIO(), 302, "Found", message_from({}), target)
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
    monkeypatch.setattr(time, "sleep", lambda _: None)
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


@pytest.mark.parametrize("code", [400, 401, 403, 422])
def test_a_client_error_that_is_not_a_rate_limit_or_a_missing_file_is_reported_without_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, code: int
) -> None:
    calls: list[str] = []

    def refuse(request: urllib.request.Request) -> bytes:
        calls.append(request.full_url)
        raise http_error(code, body=b"{}")

    result = run_main_full(monkeypatch, tmp_path, refuse)
    assert result.code == 3
    assert len(calls) == 1
    assert f"HTTP {code}" in result.err
    assert "comparison with upstream was not made" in result.err


@pytest.mark.parametrize("code", [404, 410])
@pytest.mark.parametrize("where", ["file", "tag lookup", "tag list"])
def test_a_missing_upstream_is_neither_transient_nor_a_mismatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, code: int, where: str
) -> None:
    calls: list[str] = []

    def answer(request: urllib.request.Request) -> bytes:
        calls.append(request.full_url)
        if ("raw." in request.full_url) == (where == "file"):
            raise http_error(code)
        return b"a\n" if "raw." in request.full_url else b"[]"

    result = run_main_full(monkeypatch, tmp_path, answer, tag="v1" if where == "tag lookup" else None)
    assert result.code == cu.EXIT_UPSTREAM_GONE == 4
    assert len(calls) == (1 if where == "file" else 2)  # no retry
    assert f"HTTP {code}" in result.err
    assert "no longer exists at that address" in result.err
    assert "update upstream.json" in result.err
    assert "comparison with upstream was not made" in result.err
    for transient in ("could not fetch", "rate limit", "attempts", "FAIL"):
        assert transient not in result.err
    assert "ok s.py" not in result.out


def test_a_missing_upstream_after_a_mismatch_still_exits_with_the_mismatch_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    entries = [
        {"script": f"s{n}.py", "repository": "o/r", "path": f"s{n}.py", "tag": None, "commit": "0" * 40}
        for n in (0, 1)
    ]
    for entry in entries:
        entry["sha256"] = hashlib.sha256(b"a\n").hexdigest()
        (tmp_path / str(entry["script"])).write_bytes(b"a\n# >>> jabara: x\n# <<< jabara\n")
    (tmp_path / "upstream.json").write_text(json.dumps({"scripts": entries}))

    def answer(request: urllib.request.Request) -> bytes:
        if "s1.py" in request.full_url:
            raise http_error(404)
        return b"changed upstream\n" if "raw." in request.full_url else b"[]"

    monkeypatch.setattr(cu, "_open", answer)
    err = io.StringIO()
    monkeypatch.setattr(sys, "stderr", err)
    assert cu.main(["--fetch", f"--manifest={tmp_path / 'upstream.json'}"]) == 1
    assert "FAIL s0.py" in err.getvalue()
    assert "no longer exists at that address" in err.getvalue()


EXIT_STATUS_LINES = {
    0: "every script matches its upstream file",
    1: "a script differs from its upstream file or from the manifest",
    2: "bad command line",
    3: "--fetch could not get an answer from the upstream",
    4: "the pinned upstream no longer exists at that address",
}


def test_the_help_lists_every_exit_code() -> None:
    result = subprocess.run(
        [sys.executable, str(INTEGRATIONS / "check_upstream.py"), "--help"],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0
    text = " ".join(result.stdout.split())
    for code, meaning in EXIT_STATUS_LINES.items():
        assert f"{code} {meaning}" in text
    assert "HTTP 404 or 410" in text
    assert "rate limit" in text


@pytest.mark.parametrize("readme", ["README.md", "README_JA.md"])
def test_both_readmes_document_every_exit_code(readme: str) -> None:
    text = (INTEGRATIONS / readme).read_text(encoding="utf-8")
    start = text.index("| Exit status" if readme == "README.md" else "| 終了ステータス")
    table = text[start : text.index("\n\n", start)]
    assert [row.split("|")[1].strip() for row in table.splitlines()[2:]] == ["0", "1", "2", "3", "4"]
    assert "404" in table
    assert "410" in table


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


# A value no output has a reason to contain; every failure path below runs with it set as GITHUB_TOKEN.
SENTINEL = "ghp_LEAKCHECK_8d41c0aa77e2"


def redirected_to_another_host(request: urllib.request.Request) -> bytes:
    assert request.get_header("Authorization") == f"Bearer {SENTINEL}"  # the redirect starts with the token set
    new = cu._KeepTokenOnGitHub().redirect_request(
        request, io.BytesIO(), 302, "Found", message_from({}), "https://objects.example.com/y"
    )
    assert new is not None
    assert not any(SENTINEL in value for _, value in new.header_items())
    raise http_error(404)


# name -> (effect or API body for run_main_full, tag)
LEAK_SCENARIOS: dict[str, tuple[Effect, str | None]] = {
    "rate limit": (http_error(403, {"x-ratelimit-remaining": "0"}, b"{}"), None),
    "rate limit 429": (http_error(429), None),
    "400": (http_error(400), None),
    "401": (http_error(401), None),
    "403": (http_error(403, body=b"{}"), None),
    "404": (http_error(404), None),
    "500": (http_error(500), None),
    "503": (http_error(503), None),
    "network error": (urllib.error.URLError("connection reset"), None),
    "timeout": (TimeoutError("timed out"), None),
    "incomplete read": (http.client.IncompleteRead(b"a", 1), None),
    "bad status line": (http.client.BadStatusLine("garbage"), None),
    "redirect to another host": (redirected_to_another_host, None),
    "mismatch": (b"changed upstream\n", None),
    "success": (b"a\n", None),
}


def fail_on_api(body: bytes | Exception) -> Callable[[urllib.request.Request], bytes]:
    def effect(request: urllib.request.Request) -> bytes:
        if "raw." in request.full_url:
            return b"a\n"
        if isinstance(body, Exception):
            raise body
        return body

    return effect


LEAK_SCENARIOS["bad JSON"] = (fail_on_api(b"not json"), None)
LEAK_SCENARIOS["unexpected JSON"] = (fail_on_api(b'{"sha": 5}'), "v1")
LEAK_SCENARIOS["rate limit on the tag lookup"] = (fail_on_api(http_error(403, {"x-ratelimit-remaining": "0"})), "v1")
LEAK_SCENARIOS["404 on the tag lookup"] = (fail_on_api(http_error(404)), "v1")


@pytest.mark.parametrize("name", LEAK_SCENARIOS)
def test_the_token_appears_nowhere_in_output_or_exceptions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    effect, tag = LEAK_SCENARIOS[name]
    monkeypatch.setenv("GITHUB_TOKEN", SENTINEL)
    result = run_main_full(monkeypatch, tmp_path, effect, tag=tag)

    # The same fetch again, to see the exception itself: its text, representation, and traceback with its causes.
    entry = cu.Manifest.model_validate_json((tmp_path / "upstream.json").read_text()).scripts[0]
    raised = ""
    try:
        raised = "\n".join(cu.check(entry, tmp_path, online=True))
    except cu.FetchError as e:
        raised = f"{e}\n{e!r}\n{''.join(traceback.format_exception(e))}"

    for surface in (result.out, result.err, raised):
        assert SENTINEL not in surface
        assert "Bearer" not in surface
        assert "authorization" not in surface.lower()
    assert (result.code == 0) == (name == "success")


BAD_TOKENS = ["zq9\nxw7", "zq9\rxw7", "zq9 xw7", "zq9\txw7", "zq9\u00e9xw7", "zq9\x7fxw7"]


@pytest.mark.parametrize("token", BAD_TOKENS)
def test_a_token_that_is_not_a_valid_header_value_is_refused_before_any_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, token: str
) -> None:
    calls: list[str] = []

    def record(request: urllib.request.Request) -> bytes:
        calls.append(request.full_url)
        return b""

    monkeypatch.setattr(cu, "_open", record)
    monkeypatch.setenv("GITHUB_TOKEN", token)
    with pytest.raises(cu.FetchError, match="GITHUB_TOKEN is not a valid HTTP header value") as raised:
        cu.fetch("https://api.github.com/repos/o/r/tags")
    assert not calls
    assert not any(part in "".join(traceback.format_exception(raised.value)) for part in ("zq9", "xw7"))


@pytest.mark.parametrize("token", ["zq9\nxw7", "zq9\rxw7"])
def test_http_client_would_echo_a_token_with_a_line_break_so_it_never_gets_that_far(
    monkeypatch: pytest.MonkeyPatch, token: str
) -> None:
    # http.client puts the header value in its ValueError ("Invalid header value b'Bearer zq9\\nxw7'"), before it connects.
    monkeypatch.setenv("GITHUB_TOKEN", token)
    with pytest.raises(cu.FetchError) as raised:
        cu.fetch("https://api.github.com/repos/o/r/tags")
    assert "zq9" not in "".join(traceback.format_exception(raised.value))


def test_every_entry_is_fetched_and_compared_and_a_match_exits_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commit = "1" * 40
    upstream = {"a.py": b"a = 1\n", "b.py": b"b = 2\n", "c.py": b"c = 3\n"}
    tags = {"a.py": "v1", "b.py": "v2", "c.py": None}  # c.py's repository has no tags
    entries = [
        {
            "script": name,
            "repository": f"o/{name[0]}",
            "path": f"src/{name}",
            "tag": tags[name],
            "commit": commit,
            "sha256": hashlib.sha256(body).hexdigest(),
        }
        for name, body in upstream.items()
    ]
    for name, body in upstream.items():
        (tmp_path / name).write_bytes(b"# >>> jabara: extra\n# <<< jabara\n" + body)
    (tmp_path / "upstream.json").write_text(json.dumps({"scripts": entries}))
    urls: list[str] = []

    def answer(request: urllib.request.Request) -> bytes:
        urls.append(request.full_url)
        if "raw." in request.full_url:
            return upstream[request.full_url.rsplit("/", 1)[1]]
        return b"[]" if "/tags" in request.full_url else json.dumps({"sha": commit}).encode()

    monkeypatch.setattr(cu, "_open", answer)
    out, err = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)

    assert cu.main(["--fetch", f"--manifest={tmp_path / 'upstream.json'}"]) == 0
    assert err.getvalue() == ""
    assert out.getvalue().splitlines() == [
        "ok a.py: o/a@v1:src/a.py plus 1 jabara blocks",
        "  line 1: extra",
        "ok b.py: o/b@v2:src/b.py plus 1 jabara blocks",
        "  line 1: extra",
        f"ok c.py: o/c@{commit[:12]}:src/c.py plus 1 jabara blocks",
        "  line 1: extra",
    ]
    assert urls == [
        f"https://raw.githubusercontent.com/o/a/{commit}/src/a.py",
        "https://api.github.com/repos/o/a/commits/v1",
        f"https://raw.githubusercontent.com/o/b/{commit}/src/b.py",
        "https://api.github.com/repos/o/b/commits/v2",
        f"https://raw.githubusercontent.com/o/c/{commit}/src/c.py",
        "https://api.github.com/repos/o/c/tags?per_page=1",
    ]
