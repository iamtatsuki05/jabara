"""Publish the measured reports of a report's output into the results page's data.

    uv run python web/scripts/publish_report.py data/outputs/llm/report/paper

copies every report file of `<report>/site/data/` into `web/public/data/` unchanged, removes the measured files of an
earlier publication, and writes `web/public/data/manifest.json`: the report's entries, each with the commit its
compare.json records (`commit`, from the report's numbers.json), followed by the synthetic entries of the committed
manifest. It then runs `problems` over every file of `web/public/data/` and fails on any, as
tests/web/test_site_data.py does in CI.

What a published file may say about a machine: the fields of `BenchEnvironment` (`ENVIRONMENT`), of its optional
packages only torch and zipnn, and in the manifest the entry fields of `MANIFEST_ENTRY`. `problems` reports any other
field there, and in any string an absolute path, a host name, a job id, or an e-mail address.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

DATA = Path(__file__).resolve().parents[1] / "public" / "data"
ENVIRONMENT = {
    "jabara",
    "python",
    "platform",
    "machine",
    "cpu_model",
    "cpu_count",
    "load_average_1m",
    "threads",
    "repeats",
    "warmup_passes",
    "spin_seconds",
    "chunk_size",
    "numpy",
    "zstandard",
    "optional_packages",
}
OPTIONAL_PACKAGES = {"torch", "zipnn"}
REPORT = {"bench", "environment", "rows"}
MANIFEST_ENTRY = {"file", "title", "synthetic", "note", "commit"}
# A path starts after a separator: `https://` and `HuggingFaceTB/SmolLM2-135M` are not paths.
ABSOLUTE_PATH = re.compile(r"(?:^|[\s\"'(=,;:])(?:/(?!/)|~/|[A-Za-z]:\\)[\w.-]")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
HOST = re.compile(
    r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:local|localdomain|lan|internal|cluster|com|org|net|edu|io|jp)\b", re.IGNORECASE
)
JOB_ID = re.compile(r"\b(?:slurm|job)[ _-]?(?:id)?[ =:#]*\d{3,}", re.IGNORECASE)


def _strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in (k, *_strings(v))]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def problems(name: str, data: dict[str, Any]) -> list[str]:
    """What in the published file `name` (parsed JSON) may name a machine, a person, or a place beyond the allowed
    fields."""
    out = []
    if name == "manifest.json":
        out += [
            f"{name}: reports[{i}] has fields {sorted(set(e) - MANIFEST_ENTRY)}"
            for i, e in enumerate(data["reports"])
            if set(e) - MANIFEST_ENTRY
        ]
    else:
        if set(data) - REPORT:
            out.append(f"{name}: fields {sorted(set(data) - REPORT)}")
        env = data.get("environment", {})
        if set(env) - ENVIRONMENT:
            out.append(f"{name}: environment fields {sorted(set(env) - ENVIRONMENT)}")
        if set(env.get("optional_packages", {})) - OPTIONAL_PACKAGES:
            out.append(f"{name}: optional packages {sorted(set(env['optional_packages']) - OPTIONAL_PACKAGES)}")
    for s in _strings(data):
        for what, pattern in (
            ("an absolute path", ABSOLUTE_PATH),
            ("an e-mail address", EMAIL),
            ("a host name", HOST),
            ("a job id", JOB_ID),
        ):
            if pattern.search(s):
                out.append(f"{name}: {what} in {s!r}")
    return out


def data_problems(data: Path = DATA) -> list[str]:
    return [
        p for f in sorted(data.glob("*.json")) for p in problems(f.name, json.loads(f.read_text(encoding="utf-8")))
    ]


def _commits(numbers: dict[str, Any]) -> dict[str, str]:
    """The commit of each run's compare.json, by run name."""
    return {s["run"]: s["git_commit"] for s in numbers["sources"] if s["stage"] == "compare"}


def publish(report_dir: Path, data: Path = DATA) -> list[dict[str, Any]]:
    site = report_dir / "site" / "data"
    measured = json.loads((site / "manifest.json").read_text(encoding="utf-8"))["reports"]
    commits = _commits(json.loads((report_dir / "numbers.json").read_text(encoding="utf-8")))
    old = json.loads((data / "manifest.json").read_text(encoding="utf-8"))["reports"]
    synthetic = [e for e in old if e["synthetic"]]
    for entry in old:
        if not entry["synthetic"]:
            (data / entry["file"]).unlink(missing_ok=True)
    entries = []
    for entry in measured:
        if entry["synthetic"]:
            raise ValueError(f"{site / 'manifest.json'}: {entry['file']} is labelled synthetic")
        run = entry["file"].split("-step-")[0]
        if run not in commits:
            raise ValueError(f"{report_dir / 'numbers.json'}: no compare.json source of run {run}")
        shutil.copyfile(site / entry["file"], data / entry["file"])
        entries.append({**entry, "commit": commits[run]})
    reports = [*entries, *synthetic]
    (data / "manifest.json").write_text(json.dumps({"reports": reports}, indent=2) + "\n", encoding="utf-8")
    if found := data_problems(data):
        raise ValueError("the published data must not hold these:\n" + "\n".join(found))
    return reports


if __name__ == "__main__":
    match sys.argv[1:]:
        case [report_dir]:
            print(f"published {len(publish(Path(report_dir)))} reports into {DATA}")
        case _:
            sys.exit(__doc__)
