"""The committed demo presets are valid, listed correctly, and what web/scripts/make_demo_presets.py produces."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from jabara.container import Archive
from tests.scripts import load_script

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
    assert {p.name for p in PRESETS.glob("*.jbr")} == {e["file"] for e in entries}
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
            assert (values >= 0).all()  # second moments are nonnegative and not all zero
            assert values.any()
        if role == "adam_m":
            assert values.any()


SCRIPT = WEB / "scripts" / "make_demo_presets.py"


@pytest.fixture(scope="module")
def fresh(manifest: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    """A fresh run of the script into a temporary directory: its presets.json contents and the directory.

    An archive's index names the library version that wrote it, so the run writes the version recorded in the
    committed presets; a version bump alone does not make them stale.
    """
    with Archive.open(PRESETS / manifest["presets"][0]["file"]) as archive:
        writer = archive.index.writer
    script = load_script(SCRIPT)
    directory = tmp_path_factory.mktemp("presets")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("jabara.container.__version__", writer.removeprefix("jabara "))
        return script.write(directory), directory


def test_presets_were_made_by_the_committed_script(manifest: dict[str, Any]) -> None:
    """Holds on every platform: editing the script without regenerating the presets fails here.

    A preset edited by hand together with its `bytes` and `sha256` in presets.json is not caught here; only
    `test_presets_are_byte_for_byte_what_the_script_produces` catches it, on the platform that made them.
    """
    assert manifest["run"]["script_sha256"] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest()


def test_presets_are_byte_for_byte_what_the_script_produces(
    manifest: dict[str, Any], fresh: tuple[dict[str, Any], Path]
) -> None:
    """On the platform and torch version that made the presets, a fresh run writes the committed files exactly."""
    produced, directory = fresh
    authoring = (manifest["run"]["platform"], manifest["run"]["torch"])
    if (produced["run"]["platform"], produced["run"]["torch"]) != authoring:
        pytest.skip(
            f"the presets were made on {authoring[0]} with torch {authoring[1]}; training is repeatable only there"
        )
    for entry in manifest["presets"]:
        assert hashlib.sha256((directory / entry["file"]).read_bytes()).hexdigest() == entry["sha256"], entry["file"]
    assert produced == manifest


def test_the_script_still_produces_presets_of_the_same_shape(
    manifest: dict[str, Any], fresh: tuple[dict[str, Any], Path]
) -> None:
    """Holds on every platform, and is all that is checked off the authoring platform.

    Adam amplifies the last-bit differences between CPUs and torch builds over 100 steps, so elsewhere a fresh run
    is compared only by tensor names, dtypes, shapes, and roles, and by a loss within 50%. A changed value in a
    preset passes this test.
    """
    produced, directory = fresh
    assert [(e["id"], e["file"], e["step"], e["parameters"]) for e in produced["presets"]] == [
        (e["id"], e["file"], e["step"], e["parameters"]) for e in manifest["presets"]
    ]
    volatile = {"torch", "platform"}
    assert {k: v for k, v in produced["run"].items() if k not in volatile} == {
        k: v for k, v in manifest["run"].items() if k not in volatile
    }
    for entry, new in zip(manifest["presets"], produced["presets"], strict=True):
        committed, regenerated = tensors(PRESETS / entry["file"]), tensors(directory / entry["file"])
        assert {n: t[:3] for n, t in committed.items()} == {n: t[:3] for n, t in regenerated.items()}
        assert new["loss"] == pytest.approx(entry["loss"], rel=0.5)
