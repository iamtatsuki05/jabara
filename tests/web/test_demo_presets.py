"""The committed demo presets are valid, listed correctly, and what web/scripts/make_demo_presets.py produces."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from jabara.container import Archive

WEB = Path(__file__).resolve().parents[2] / "web"
PRESETS = WEB / "public" / "demo" / "presets"
MAX_PRESET_BYTES = 4 * 2**20
MAX_TOTAL_BYTES = 10 * 2**20


@pytest.fixture(scope="module")
def manifest() -> dict[str, Any]:
    manifest: dict[str, Any] = json.loads((PRESETS / "presets.json").read_text())
    return manifest


def tensors(path: Path) -> dict[str, tuple[str, tuple[int, ...], str, np.ndarray[Any, Any]]]:
    with Archive.open(path) as archive:
        out = {}
        for name in archive.names():
            meta = archive.meta(name)
            out[name] = (meta.dtype, meta.shape, meta.role, np.frombuffer(archive.read(name), dtype="<f4"))
    return out


def test_manifest_matches_the_files(manifest: dict[str, Any]) -> None:
    entries = manifest["presets"]
    assert len(entries) == 2
    assert {p.name for p in PRESETS.glob("*.jabara")} == {e["file"] for e in entries}
    for entry in entries:
        data = (PRESETS / entry["file"]).read_bytes()
        assert entry["bytes"] == len(data) <= MAX_PRESET_BYTES
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
    assert sum(e["bytes"] for e in entries) <= MAX_TOTAL_BYTES


def test_presets_are_two_steps_of_one_run_with_real_optimizer_state(manifest: dict[str, Any]) -> None:
    early, late = (tensors(PRESETS / e["file"]) for e in manifest["presets"])
    assert [e["step"] for e in manifest["presets"]] == [50, 100]
    assert early.keys() == late.keys()
    assert {role for _, _, role, _ in late.values()} == {"weight", "adam_m", "adam_v", "step"}
    assert all(early[n][:3] == late[n][:3] for n in early)  # same dtype, shape and role: the delta codecs match
    for name, (_, _, role, values) in late.items():
        if role == "weight":
            assert not np.array_equal(values, early[name][3])  # the weights moved between the two steps
        if role == "adam_v":
            assert (values >= 0).all() and values.any()  # second moments are nonnegative and not all zero
        if role == "adam_m":
            assert values.any()


def test_presets_are_what_the_script_produces(manifest: dict[str, Any], tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("make_demo_presets", WEB / "scripts" / "make_demo_presets.py")
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    fresh = script.write(tmp_path)
    assert [(e["id"], e["file"], e["step"], e["parameters"]) for e in fresh["presets"]] == [
        (e["id"], e["file"], e["step"], e["parameters"]) for e in manifest["presets"]
    ]
    volatile = {"torch", "platform"}
    assert {k: v for k, v in fresh["run"].items() if k not in volatile} == {
        k: v for k, v in manifest["run"].items() if k not in volatile
    }
    # Adam amplifies the last-bit differences between CPUs and torch builds over 100 steps, so the values are compared
    # tightly only where the run is repeatable: the machine and torch version that made the committed files.
    same_machine = (fresh["run"]["torch"], fresh["run"]["platform"]) == (
        manifest["run"]["torch"],
        manifest["run"]["platform"],
    )
    for entry, new in zip(manifest["presets"], fresh["presets"], strict=True):
        committed, produced = tensors(PRESETS / entry["file"]), tensors(tmp_path / entry["file"])
        assert committed.keys() == produced.keys()
        assert new["loss"] == pytest.approx(entry["loss"], rel=None if same_machine else 0.5, abs=1e-3)
        for name, (dtype, shape, role, values) in committed.items():
            assert (dtype, shape, role) == produced[name][:3]
            if same_machine:
                np.testing.assert_allclose(values, produced[name][3], rtol=0, atol=1e-6, err_msg=name)
