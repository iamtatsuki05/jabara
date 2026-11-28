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


@pytest.mark.parametrize("name", ["src/report.generated.ts", "index.html"])
def test_generated_file_is_current(gen: ModuleType, name: str) -> None:
    path = WEB / name
    assert path.read_text() == gen.outputs()[path], STALE.format(name=name)


def test_project_page_carries_its_content_in_static_html() -> None:
    page = (WEB / "index.html").read_text()
    assert "<script" not in page  # nothing is filled in after load, so the page reads without JavaScript
    assert "git clone" in page and "pip install ." in page
    assert page.count("<pre") == 4
    for name in ("custom_codec", "custom_assigner", "custom_schema"):
        assert f"examples/extend/{name}.py" in page


def test_codec_table_lists_every_builtin_codec_with_its_kind(gen: ModuleType) -> None:
    page = (WEB / "index.html").read_text()
    ids = gen.builtin_codec_ids()
    assert len(ids) == 8
    for codec_id in ids:
        codec = get_codec(codec_id)
        row = (
            f'<tr><th scope="row"><code>{codec_id}</code></th>'
            f"<td>{'lossless' if codec.lossless else 'lossy'}</td><td>{'yes' if codec.needs_ref else 'no'}</td></tr>"
        )
        assert row in page


def test_install_section_is_from_source_until_the_package_is_published(gen: ModuleType) -> None:
    assert gen.PUBLISHED_ON_PYPI is False
    assert "pip install git+" not in (WEB / "index.html").read_text()
    gen.PUBLISHED_ON_PYPI = True
    try:
        assert "pip install jabara" in gen.install_html() and "git clone" not in gen.install_html()
    finally:
        gen.PUBLISHED_ON_PYPI = False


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
