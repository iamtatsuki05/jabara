"""The Python half of the live demo, run on the host: loading, roles of a safetensors file, and the report."""

from __future__ import annotations

import importlib.util
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from jabara.errors import ArchiveFormatError

WEB = Path(__file__).resolve().parents[2] / "web"
PRESETS = WEB / "public" / "demo" / "presets"


@pytest.fixture(scope="module")
def demo() -> Any:
    spec = importlib.util.spec_from_file_location("demo_compare", WEB / "src" / "demo" / "demo_compare.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_safetensors(path: Path, tensors: dict[str, np.ndarray[Any, Any]]) -> None:
    header: dict[str, Any] = {}
    offset = 0
    for name, array in tensors.items():
        header[name] = {"dtype": "F32", "shape": list(array.shape), "data_offsets": [offset, offset + array.nbytes]}
        offset += array.nbytes
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(a.tobytes() for a in tensors.values()))


def test_a_preset_round_trips_every_lossless_candidate_bit_exact(demo: Any) -> None:
    records = demo.load_archive(PRESETS / "tiny-gpt-step-100.jbr")
    report = json.loads(demo.run(records, ["raw/1", "zstd/1", "bytegroup-zstd/1"]))
    assert {r["role"] for r in report["rows"]} == {"weight", "adam_m", "adam_v", "step"}
    assert all(r["lossless"] and r["bit_exact"] for r in report["rows"])
    assert report["environment"]["threads"] == 1


def test_the_report_leaves_out_what_the_browser_build_cannot_measure(demo: Any) -> None:
    """Under Pyodide, the load average and the CPU count are constants of Emscripten, not facts about the device."""
    records = demo.load_archive(PRESETS / "tiny-gpt-step-100.jbr")
    environment = json.loads(demo.run(records, ["raw/1"]))["environment"]
    assert (environment["load_average_1m"], environment["cpu_count"], environment["cpu_model"]) == (None, None, None)


def test_the_timer_resolution_is_the_tick_of_the_clock_compare_uses(
    demo: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Firefox and WebKit give pages a clock that ticks once a millisecond; each reading here is 0.1 ms after the last."""
    readings = iter(range(10**6))
    # Emscripten turns the milliseconds into nanoseconds and Python divides by 1e9, so a tick is not exactly 0.001 s.
    monkeypatch.setattr(demo.time, "perf_counter", lambda: (1_234_567 + next(readings) // 10) * 1_000_000 / 1e9)
    assert demo.timer_resolution() == 0.001


def test_delta_candidates_use_the_earlier_checkpoint_as_the_base(demo: Any) -> None:
    late = demo.load_archive(PRESETS / "tiny-gpt-step-100.jbr")
    early = demo.load_archive(PRESETS / "tiny-gpt-step-050.jbr")
    report = json.loads(demo.run(late, ["sub-delta/1", "xor-delta/1"], base=early))
    rows = [r for r in report["rows"] if r["role"] == "weight"]
    assert [r["candidate"] for r in rows] == ["sub-delta/1", "xor-delta/1"]
    assert all(r["needs_base"] and r["bit_exact"] and r["fallback_tensors"] == 0 for r in rows)


def test_lossy_candidates_report_their_error(demo: Any) -> None:
    records = demo.load_archive(PRESETS / "tiny-gpt-step-100.jbr")
    report = json.loads(demo.run(records, ["quant8-linear/1"]))
    weights = next(r for r in report["rows"] if r["role"] == "weight")
    assert not weights["lossless"] and weights["max_abs_err"] > 0


def test_a_safetensors_file_takes_the_roles_it_is_given(demo: Any, tmp_path: Path) -> None:
    path = tmp_path / "state.safetensors"
    write_safetensors(path, {"w": np.ones(4, "<f4"), "state.0.exp_avg": np.ones(4, "<f4")})
    records = demo.load_safetensors(path, {"state.0.exp_avg": "adam_m"})
    assert {r.meta.name: r.meta.role for r in records} == {"w": "weight", "state.0.exp_avg": "adam_m"}


def test_a_file_that_is_not_safetensors_raises_the_library_error(demo: Any, tmp_path: Path) -> None:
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
