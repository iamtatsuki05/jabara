"""The site and the library cannot drift: the committed generated files follow the code, and the shipped data is valid."""

from __future__ import annotations

import getpass
import json
import socket
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from jabara.bench import BenchReport
from jabara.codecs import get_codec
from tests.scripts import load_script

WEB = Path(__file__).resolve().parents[2] / "web"
STALE = "{name} is out of date; run: uv run python web/scripts/gen_site_data.py"


@pytest.fixture(scope="module")
def gen() -> ModuleType:
    return load_script(WEB / "scripts" / "gen_site_data.py")


@pytest.mark.parametrize("name", ["src/report.generated.ts", "src/demo/registry.generated.ts", "index.html"])
def test_generated_file_is_current(gen: ModuleType, name: str) -> None:
    path = WEB / name
    assert path.read_text() == gen.outputs()[path], STALE.format(name=name)


def test_project_page_carries_its_content_in_static_html() -> None:
    page = (WEB / "index.html").read_text()
    assert "<script" not in page  # nothing is filled in after load, so the page reads without JavaScript
    assert "git clone" in page
    assert "pip install ." in page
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
            f"<td>{'lossless' if codec.lossless else 'lossy'}</td><td>{'yes' if codec.needs_ref else 'no'}</td>"
            f"<td>{gen.references_cell(codec)}</td></tr>"
        )
        assert row in page
        for reference in codec.references:
            assert f'{reference.relation} <a href="{reference.work.url}"' in row


def test_install_section_is_from_source_until_the_package_is_published(
    gen: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert gen.PUBLISHED_ON_PYPI is False
    assert "pip install git+" not in (WEB / "index.html").read_text()
    monkeypatch.setattr(gen, "PUBLISHED_ON_PYPI", True)
    assert "pip install jabara" in gen.install_html()
    assert "git clone" not in gen.install_html()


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


# --- the published data -------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def publisher() -> ModuleType:
    return load_script(WEB / "scripts" / "publish_report.py")


def test_the_published_data_name_no_path_host_job_or_person(publisher: ModuleType) -> None:
    """Every file of web/public/data is public: it holds the allowed environment fields and no absolute path, host
    name, job id, e-mail address, or the name of this machine or its user."""
    assert publisher.data_problems() == []
    private = {getpass.getuser(), socket.gethostname()}
    for path in (WEB / "public" / "data").glob("*.json"):
        text = path.read_text(encoding="utf-8")
        assert not [p for p in private if p in text], path.name


@pytest.mark.parametrize(
    ("name", "data", "found"),
    [
        ("r.json", {"bench": 1, "environment": {"hostname": "node1"}, "rows": []}, "environment fields ['hostname']"),
        (
            "r.json",
            {"bench": 1, "environment": {"optional_packages": {"cuda": "13"}}, "rows": []},
            "optional packages",
        ),
        ("r.json", {"bench": 1, "environment": {}, "rows": [], "path": "x"}, "fields ['path']"),
        ("manifest.json", {"reports": [{"file": "a", "host": "b"}]}, "reports[0] has fields ['host']"),
        ("r.json", {"note": "read /tmp/run/compare.json"}, "an absolute path"),
        ("r.json", {"note": "C:\\Users\\me"}, "an absolute path"),
        ("r.json", {"note": "ran on gpu01.cluster.example.ac.jp"}, "a host name"),
        ("r.json", {"note": "ask someone@example.org"}, "an e-mail address"),
        ("r.json", {"note": "Slurm job 73063"}, "a job id"),
    ],
)
def test_the_published_data_check_finds_what_it_must(
    publisher: ModuleType, name: str, data: dict[str, Any], found: str
) -> None:
    assert any(found in p for p in publisher.problems(name, data)), publisher.problems(name, data)


def test_model_ids_platforms_and_cpu_names_are_not_paths_or_hosts(publisher: ModuleType) -> None:
    note = "run r (HuggingFaceTB/SmolLM2-135M, adamw); Linux-6.8.0-147-generic-x86_64-with-glibc2.39; Xeon @ 2.90GHz"
    assert publisher.problems("manifest.json", {"reports": [{"file": "a", "note": note}]}) == []


def _report_dir(root: Path, runs: dict[str, str]) -> Path:
    site = root / "report" / "site" / "data"
    site.mkdir(parents=True)
    entries = []
    for run in runs:
        name = f"{run}-step-000001-lossless.json"
        (site / name).write_text('{"bench": 1, "environment": {}, "rows": []}\n')
        entries.append({"file": name, "title": run, "synthetic": False, "note": "Measured."})
    (site / "manifest.json").write_text(json.dumps({"reports": entries}))
    sources = [{"run": run, "stage": "compare", "git_commit": commit} for run, commit in runs.items()]
    (root / "report" / "numbers.json").write_text(json.dumps({"sources": sources}))
    return root / "report"


def test_publishing_copies_the_reports_adds_their_commit_and_keeps_the_synthetic_one_last(
    publisher: ModuleType, tmp_path: Path
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    synthetic: dict[str, Any] = {"file": "bench-synthetic.json", "title": "s", "synthetic": True, "note": "Synthetic."}
    stale: dict[str, Any] = {
        "file": "old-step-000001-lossless.json",
        "title": "old",
        "synthetic": False,
        "note": "Measured.",
    }
    (data / "manifest.json").write_text(json.dumps({"reports": [stale, synthetic]}))
    (data / stale["file"]).write_text("{}")
    (data / synthetic["file"]).write_text('{"bench": 1, "environment": {}, "rows": []}\n')
    report_dir = _report_dir(tmp_path, {"a": "1" * 40, "b": "2" * 40})
    reports = publisher.publish(report_dir, data)
    assert [(r["file"], r.get("commit")) for r in reports] == [
        ("a-step-000001-lossless.json", "1" * 40),
        ("b-step-000001-lossless.json", "2" * 40),
        ("bench-synthetic.json", None),
    ]
    assert json.loads((data / "manifest.json").read_text())["reports"] == reports
    assert not (data / stale["file"]).exists()
    for r in reports[:2]:
        assert (data / r["file"]).read_bytes() == (report_dir / "site" / "data" / r["file"]).read_bytes()
