"""The Python half of the live demo, run on the host: loading, roles of a safetensors file, and the report."""

from __future__ import annotations

import json
import struct
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from jabara.codecs import registry
from jabara.errors import ArchiveFormatError
from tests.scripts import load_script

WEB = Path(__file__).resolve().parents[2] / "web"
PRESETS = WEB / "public" / "demo" / "presets"


@pytest.fixture(scope="module")
def demo() -> ModuleType:
    return load_script(WEB / "src" / "demo" / "demo_compare.py")


def write_safetensors(path: Path, tensors: dict[str, np.ndarray[Any, Any]]) -> None:
    header: dict[str, Any] = {}
    offset = 0
    for name, array in tensors.items():
        header[name] = {"dtype": "F32", "shape": list(array.shape), "data_offsets": [offset, offset + array.nbytes]}
        offset += array.nbytes
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(a.tobytes() for a in tensors.values()))


def test_a_preset_round_trips_every_lossless_candidate_bit_exact(demo: ModuleType) -> None:
    records = demo.load_archive(PRESETS / "tiny-gpt-step-100.jbr")
    report = json.loads(demo.run(records, ["raw/1", "zstd/1", "bytegroup-zstd/1"]))
    assert {r["role"] for r in report["rows"]} == {"weight", "adam_m", "adam_v", "step"}
    assert all(r["lossless"] and r["bit_exact"] for r in report["rows"])
    assert report["environment"]["threads"] == 1


def test_the_report_leaves_out_what_the_browser_build_cannot_measure(demo: ModuleType) -> None:
    """Under Pyodide, the load average and the CPU count are constants of Emscripten, not facts about the device."""
    records = demo.load_archive(PRESETS / "tiny-gpt-step-100.jbr")
    environment = json.loads(demo.run(records, ["raw/1"]))["environment"]
    assert (environment["load_average_1m"], environment["cpu_count"], environment["cpu_model"]) == (None, None, None)


def test_the_timer_resolution_is_the_tick_of_the_clock_compare_uses(
    demo: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Firefox and WebKit give pages a clock that ticks once a millisecond; each reading here is 0.1 ms after the last."""
    readings = iter(range(10**6))
    # Emscripten turns the milliseconds into nanoseconds and Python divides by 1e9, so a tick is not exactly 0.001 s.
    monkeypatch.setattr(demo.time, "perf_counter", lambda: (1_234_567 + next(readings) // 10) * 1_000_000 / 1e9)
    assert demo.timer_resolution() == 0.001


def test_delta_candidates_use_the_earlier_checkpoint_as_the_base(demo: ModuleType) -> None:
    late = demo.load_archive(PRESETS / "tiny-gpt-step-100.jbr")
    early = demo.load_archive(PRESETS / "tiny-gpt-step-050.jbr")
    report = json.loads(demo.run(late, ["sub-delta/1", "xor-delta/1"], base=early))
    rows = [r for r in report["rows"] if r["role"] == "weight"]
    assert [r["candidate"] for r in rows] == ["sub-delta/1", "xor-delta/1"]
    assert all(r["needs_base"] and r["bit_exact"] and r["fallback_tensors"] == 0 for r in rows)


def test_lossy_candidates_report_their_error(demo: ModuleType) -> None:
    records = demo.load_archive(PRESETS / "tiny-gpt-step-100.jbr")
    report = json.loads(demo.run(records, ["quant8-linear/1"]))
    weights = next(r for r in report["rows"] if r["role"] == "weight")
    assert not weights["lossless"]
    assert weights["max_abs_err"] > 0


def test_a_safetensors_file_takes_the_roles_it_is_given(demo: ModuleType, tmp_path: Path) -> None:
    path = tmp_path / "state.safetensors"
    write_safetensors(path, {"w": np.ones(4, "<f4"), "state.0.exp_avg": np.ones(4, "<f4")})
    records = demo.load_safetensors(path, {"state.0.exp_avg": "adam_m"})
    assert {r.meta.name: r.meta.role for r in records} == {"w": "weight", "state.0.exp_avg": "adam_m"}


def test_a_file_that_is_not_safetensors_raises_the_library_error(demo: ModuleType, tmp_path: Path) -> None:
    path = tmp_path / "state.safetensors"
    path.write_bytes(b"not a checkpoint at all")
    with pytest.raises(ArchiveFormatError):
        demo.load_safetensors(path, {})


def test_every_non_cli_dependency_is_a_pinned_pyodide_package() -> None:
    """The browser installs the wheel without dependencies, so each one must be loaded as a Pyodide package."""
    import re

    pins = json.loads((WEB / "src" / "demo" / "pyodide.json").read_text())
    block = re.search(
        r"^dependencies = \[(.*?)\]", (WEB.parent / "pyproject.toml").read_text(), re.DOTALL | re.MULTILINE
    )
    assert block is not None
    names = {re.split(r"[<>=]", d)[0].replace("_", "-").lower() for d in re.findall(r'"([^"]+)"', block.group(1))}
    assert names - set(pins["notInstalled"]) <= set(pins["packages"])
    assert set(pins["notInstalled"]) <= names


@pytest.fixture
def visitor(demo: ModuleType) -> Iterator[ModuleType]:
    """The demo module, with the registry put back after the test: `define` removes every codec but the built-in
    ones, including those that other tests of the same process registered, such as the examples' `bytegroup-lzma/1`.
    """
    saved = dict(registry._CODECS)
    yield demo
    registry._CODECS.clear()
    registry._CODECS.update(saved)
    sys.modules.pop(demo.VISITOR_MODULE, None)


def codec_source(codec_id: str = "mine/1", decode: str = "return bytes(payload)", extra: str = "") -> str:
    return (
        "from jabara.codecs import Codec, register_codec\n"
        "\n"
        "@register_codec\n"
        "class Mine(Codec):\n"
        f"    id = {codec_id!r}\n"
        "    lossless = True\n"
        "\n"
        "    def encode(self, data, meta, ref=None):\n"
        "        return bytes(data)\n"
        "\n"
        "    def decode(self, payload, meta, raw_length, ref=None):\n"
        f"        {decode}\n"
        f"{extra}"
    )


def test_the_example_codec_registers_and_runs_bit_exact_twice(visitor: ModuleType) -> None:
    """The editor's example, from examples/extend/custom_codec.py, and a second run of the same code."""
    example = json.loads((WEB / "src" / "demo" / "example-codec.generated.ts").read_text().split(" = ", 1)[1])
    records = visitor.load_archive(PRESETS / "tiny-gpt-step-100.jbr")
    for _ in range(2):
        assert json.loads(visitor.define(example)) == {
            "ok": True,
            "codecs": [{"id": "bytegroup-lzma/1", "lossless": True, "needsBase": False}],
        }
    out = json.loads(visitor.run_visitor(records, "bytegroup-lzma/1"))
    assert out["ok"], out
    assert all(r["lossless"] and r["bit_exact"] for r in out["report"]["rows"])


def test_a_lossless_codec_that_decodes_other_bytes_fails_its_round_trip(visitor: ModuleType) -> None:
    json.loads(visitor.define(codec_source(decode="return bytes(raw_length)")))
    records = visitor.load_archive(PRESETS / "tiny-gpt-step-100.jbr")
    out = json.loads(visitor.run_visitor(records, "mine/1"))
    assert out["ok"], out
    rows = out["report"]["rows"]
    assert all(not r["bit_exact"] and r["decode_error"].endswith("checksum mismatch") for r in rows)
    weights = next(r for r in rows if r["role"] == "weight")
    assert weights["decode_error"].startswith("model/")


def test_an_exception_shows_only_the_lines_of_the_visitors_code(visitor: ModuleType) -> None:
    source = codec_source(decode="return bytes(payload)", extra="\ndef helper():\n    raise ValueError('nope')\n")
    source = source.replace("return bytes(data)", "return helper()")
    visitor.define(source)
    records = visitor.load_archive(PRESETS / "tiny-gpt-step-100.jbr")
    error = json.loads(visitor.run_visitor(records, "mine/1"))["error"]
    assert error["code"] == "codec-raised"
    assert error["line"] == 15
    assert error["detail"].splitlines()[0] == "Traceback (most recent call last):"
    assert 'File "my_codec.py", line 9, in encode' in error["detail"]
    assert error["detail"].endswith("ValueError: nope")
    assert "jabara" not in error["detail"]


@pytest.mark.parametrize(
    ("source", "code", "detail", "line"),
    [
        ("x = 1\ny = (\n", "codec-syntax", "SyntaxError", 2),
        ("import math\nmath.floor('x')\n", "codec-raised", "TypeError:", 2),
        ("import sys\nsys.exit(1)\n", "codec-raised", "SystemExit: 1", 2),
        ("x = 1\n", "codec-none", "", None),
        (
            codec_source() + "\n@register_codec\nclass Again(Mine):\n    id = 'mine/1'\n",
            "codec-duplicate",
            "mine/1",
            14,
        ),
        (codec_source("zstd/1"), "codec-builtin-id", "zstd/1", 3),
        (codec_source("my codec"), "codec-bad-id", "id = 'my codec'", 3),
        (codec_source("mine"), "codec-bad-id", "id = 'mine'", 3),
        (codec_source().replace("id = 'mine/1'", "id = ['mine/1']"), "codec-bad-id", "id = ['mine/1']", 3),
        (codec_source().replace("    id = 'mine/1'\n", ""), "codec-bad-id", "Mine sets no id", 3),
        (codec_source().replace("    lossless = True\n", ""), "codec-invalid", "Mine does not set lossless", 3),
        (codec_source().replace("    def decode", "    def other"), "codec-invalid", "Mine cannot be built", 3),
    ],
)
def test_each_way_the_code_can_fail_has_its_code(
    visitor: ModuleType, source: str, code: str, detail: str, line: int | None
) -> None:
    out = json.loads(visitor.define(source))
    assert out["ok"] is False
    assert out["error"]["code"] == code
    assert detail in out["error"]["detail"]
    assert out["error"]["line"] == line


def test_a_renamed_codec_replaces_the_old_one_and_a_built_in_id_stays_built_in(visitor: ModuleType) -> None:
    """Each run starts from the built-in codecs: the id of the last run is gone, and the visitor's own id from an
    earlier run is never taken for a built-in one.
    """
    from jabara.codecs import codec_ids

    assert json.loads(visitor.define(codec_source("first/1")))["codecs"][0]["id"] == "first/1"
    out = json.loads(visitor.define(codec_source("second/1")))
    assert [c["id"] for c in out["codecs"]] == ["second/1"]
    assert "first/1" not in codec_ids()
    assert json.loads(visitor.define(codec_source("second/1")))["ok"]
    assert "zstd/1" in visitor.BUILTIN_IDS
    assert "second/1" not in visitor.BUILTIN_IDS


def test_the_next_run_after_a_failed_definition_starts_from_the_built_in_codecs(visitor: ModuleType) -> None:
    from jabara.codecs import codec_ids

    visitor.define(codec_source() + "\nraise RuntimeError('after the class')\n")
    assert "mine/1" in codec_ids()
    assert json.loads(visitor.define(codec_source()))["ok"]
    visitor.define("")
    assert codec_ids() == sorted(visitor.BUILTIN_IDS)
