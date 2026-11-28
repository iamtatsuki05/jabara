"""The site and the library cannot drift: the committed generated files follow the code, and the shipped data is valid."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

from jabara.bench import BenchReport
from jabara.codecs import get_codec

WEB = Path(__file__).resolve().parents[2] / "web"
STALE = "{name} is out of date; run: uv run python web/scripts/gen_site_data.py"


@pytest.fixture(scope="module")
def gen() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gen_site_data", WEB / "scripts" / "gen_site_data.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["report.generated.ts", "codecs.generated.ts", "snippets.generated.ts"])
def test_generated_file_is_current(gen: ModuleType, name: str) -> None:
    path = WEB / "src" / name
    assert path.exists() and path.read_text() == gen.outputs()[path], STALE.format(name=name)


def test_codec_table_lists_every_registered_codec(gen: ModuleType) -> None:
    table = (WEB / "src" / "codecs.generated.ts").read_text()
    for codec_id in gen.builtin_codec_ids():
        codec = get_codec(codec_id)
        entry = {"id": codec_id, "lossless": codec.lossless, "needsBase": codec.needs_ref}
        assert json.dumps(entry, indent=2).replace("\n", "\n  ") in table


def test_every_manifest_report_validates_as_bench_report() -> None:
    manifest = json.loads((WEB / "public" / "data" / "manifest.json").read_text())
    assert manifest["reports"]
    for entry in manifest["reports"]:
        report = BenchReport.model_validate_json((WEB / "public" / "data" / entry["file"]).read_text())
        assert report.rows


def test_synthetic_report_covers_roles_and_both_kinds() -> None:
    report = BenchReport.model_validate_json((WEB / "public" / "data" / "bench-synthetic.json").read_text())
    assert {r.role for r in report.rows} == {"weight", "adam_m", "adam_v", "step"}
    assert all(r.bit_exact for r in report.rows if r.lossless)
    assert any(not r.lossless for r in report.rows)
    assert any(r.needs_base for r in report.rows)
