import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
needs_bash = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="runs the workflow's bash script"
)


def workflow(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    return loaded


def step(job: dict[str, Any], step_id: str) -> str:
    script: str = next(s["run"] for s in job["steps"] if s.get("id") == step_id or s.get("name") == step_id)
    return script


def test_every_container_image_is_pinned_by_digest() -> None:
    images = [
        (path.name, job["container"]["image"])
        for path in sorted(WORKFLOWS.glob("*.yml"))
        for job in workflow(path.name)["jobs"].values()
        if "container" in job
    ]
    assert images
    assert [(name, image) for name, image in images if not re.search(r"@sha256:[0-9a-f]{64}$", image)] == []


def test_the_browser_image_holds_the_playwright_that_the_web_app_locks() -> None:
    # web-e2e runs in Playwright's image instead of installing browsers, and a Playwright release starts only the
    # browser builds it was released with.
    lock = json.loads((ROOT / "web" / "package-lock.json").read_text(encoding="utf-8"))["packages"]
    locked = {
        lock[f"node_modules/{name}"]["version"] for name in ("@playwright/test", "playwright", "playwright-core")
    }
    image = workflow("tests.yml")["jobs"]["web-e2e"]["container"]["image"]
    tagged = re.fullmatch(r"mcr\.microsoft\.com/playwright:v([0-9.]+)-[a-z]+@sha256:[0-9a-f]{64}", image)
    assert len(locked) == 1
    assert tagged is not None
    assert [tagged.group(1)] == list(locked)


def test_the_browser_tests_keep_the_cdn_files_under_a_key_of_what_decides_them() -> None:
    # The demo downloads the Pyodide version and packages that web/src/demo/pyodide.json pins, and the cache holds them
    # in the form web/e2e/cdn-cache.ts writes: a change to either must miss the cache instead of reusing stale files.
    steps = workflow("tests.yml")["jobs"]["web-e2e"]["steps"]
    [cache] = [s for s in steps if s.get("uses", "").startswith("actions/cache@")]
    key = re.fullmatch(r"e2e-cdn-\$\{\{ hashFiles\((.*)\) \}\}", cache["with"]["key"])
    assert key is not None
    assert [p.strip(" '") for p in key.group(1).split(",")] == ["web/src/demo/pyodide.json", "web/e2e/cdn-cache.ts"]
    assert "from './pyodide.json'" in (ROOT / "web" / "src" / "demo" / "config.ts").read_text(encoding="utf-8")
    # The directory the fixture reads, restored before the tests run; a failed restore leaves the downloads to the tests.
    fixture = (ROOT / "web" / "e2e" / "cdn-fixture.ts").read_text(encoding="utf-8")
    assert cache["with"]["path"] == "web/.cache/cdn"
    assert "resolve(import.meta.dirname, '..', '.cache', 'cdn')" in fixture
    assert steps.index(cache) < next(i for i, s in enumerate(steps) if "playwright test" in s.get("run", ""))
    assert cache["continue-on-error"] is True


def test_only_a_pull_request_cancels_its_superseded_ci_run() -> None:
    # Runs on main, scheduled runs and the runs that pages.yml calls each get a group of their own and finish.
    concurrency = workflow("ci.yml")["concurrency"]
    group = " ".join(concurrency["group"].split())
    assert group == (
        "${{ github.event_name == 'pull_request' && format('ci-pr-{0}', github.event.pull_request.number) "
        "|| format('ci-run-{0}', github.run_id) }}"
    )
    assert concurrency["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"


@needs_bash
def test_ci_ok_waits_for_every_job_and_passes_on_success_alone() -> None:
    jobs = workflow("ci.yml")["jobs"]
    ci_ok = jobs["ci-ok"]
    assert ci_ok["if"] == "always()"
    assert set(ci_ok["needs"]) == set(jobs) - {"ci-ok"}
    script = step(ci_ok, "Fail unless every job passed")
    for results, status in [
        ("success success", 0),
        ("success skipped", 1),
        ("success failure", 1),
        ("cancelled success", 1),
    ]:
        env = {**os.environ, "RESULTS": results}
        run = subprocess.run(["bash", "-e", "-c", script], env=env, capture_output=True, check=False)
        assert run.returncode == status, results


def test_the_library_and_integration_halves_of_test_uv_run_every_test_once() -> None:
    jobs = workflow("tests.yml")["jobs"]
    parts = {entry["part"]: shlex.split(entry["args"]) for entry in jobs["test-uv"]["strategy"]["matrix"]["include"]}
    assert set(jobs["test-uv"]["strategy"]["matrix"]["part"]) == set(parts)
    assert parts == {
        "library": ["--ignore=tests/jabara_experiments", "--ignore=tests/integrations"],
        "integrations": ["tests/integrations"],
    }
    # What the library half leaves out, test-experiments runs.
    shards = [shlex.split(entry["args"])[0] for entry in jobs["test-experiments"]["strategy"]["matrix"]["include"]]
    assert {s.split("/")[1] for s in shards} == {"jabara_experiments"}


def test_a_pull_request_runs_the_experiment_tests_under_the_newest_python_alone() -> None:
    tests = workflow("tests.yml")
    # The matrix is `fromJSON(inputs.experiments-oldest && '<both>' || '<newest>')`: read both lists, whatever the
    # spacing of the expression.
    matrix = re.sub(r"\s+", "", tests["jobs"]["test-experiments"]["strategy"]["matrix"]["python-version"])
    found = re.fullmatch(r"\$\{\{fromJSON\(inputs\.experiments-oldest&&'(.+)'\|\|'(.+)'\)\}\}", matrix)
    assert found is not None, matrix
    everywhere, on_a_pull_request = (json.loads(group) for group in found.groups())
    library = tests["jobs"]["test-uv"]["strategy"]["matrix"]["python-version"]
    assert everywhere == library == ["3.10", "3.13"]
    assert on_a_pull_request == [max(everywhere, key=lambda v: tuple(map(int, v.split("."))))]
    # On by default, so every caller but a pull request keeps 3.10: pages.yml and release.yml pass nothing.
    # YAML 1.1 reads the key `on` as true.
    trigger = next(value for key, value in tests.items() if key in ("on", True))
    assert trigger["workflow_call"]["inputs"]["experiments-oldest"]["default"] is True
    passed = {
        name: job.get("with", {}).get("experiments-oldest")
        for name in ("ci.yml", "pages.yml", "release.yml")
        for job in workflow(name)["jobs"].values()
        if job.get("uses") == "./.github/workflows/tests.yml"
    }
    assert passed == {
        "ci.yml": "${{ github.event_name != 'pull_request' }}",
        "pages.yml": None,
        "release.yml": None,
    }


def test_a_pull_request_still_runs_the_library_tests_under_python_3_10() -> None:
    jobs = workflow("tests.yml")["jobs"]
    assert "3.10" in jobs["test-uv"]["strategy"]["matrix"]["python-version"]
    lowest = [s for s in jobs["test-lowest"]["steps"] if s.get("uses", "").startswith("actions/setup-python@")]
    assert [s["with"]["python-version"] for s in lowest] == ["3.10"]
    for name in ("test-uv", "test-core", "test-lowest"):
        assert jobs[name]["if"] == "inputs.python"
        assert "experiments-oldest" not in json.dumps(jobs[name])


# A pull request that changes only paths like these skips the browser tests (web-e2e). Adding a path here is a
# decision that the browser tests cannot read it.
SKIPS_E2E = [
    "tests/jabara/test_cli.py",
    "src/jabara_experiments/llm/train.py",
    "scripts/llm/run.py",
    "config/llm/smoke.yaml",
    "data/x.json",
    "skills/jabara/SKILL.md",
    "AGENTS.md",
    "CHANGELOG.md",
    "changelog.d/x.md",
    "DESIGN.md",
    "README_JA.md",
    "tox.ini",
    "docs/how-to/compare-codecs.md",
    "docs/ja/index.md",
    "examples/extend.py",
    "web/tests/demo.test.ts",
    "web/vitest.config.ts",
    "web/README.md",
]
RUNS_E2E = [
    "src/jabara/files.py",
    "docs/man/man1/jabara.1",
    "web/src/demo/worker.ts",
    "web/e2e/demo.spec.ts",
    "web/package-lock.json",
    "web/playwright.config.ts",
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "LICENSE",
    ".github/workflows/tests.yml",
    "a-path-nobody-has-classified-yet",
]
SKIP_PATTERNS = {
    "tests/*",
    "src/jabara_experiments/*",
    "scripts/*",
    "config/*",
    "data/*",
    "skills/*",
    "AGENTS.md",
    "CHANGELOG.md",
    "changelog.d/*",
    "DESIGN.md",
    "README_JA.md",
    "tox.ini",
    "docs/*",
    "examples/*",
    "web/tests/*",
    "web/vitest.config.ts",
    "web/README.md",
}


def choose(script: str, path: str, tmp_path: Path) -> dict[str, str]:
    # The script lists the changed paths with git diff; a stand-in git prints the one path instead.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    git = bin_dir / "git"
    git.write_text(f"#!/bin/sh\nprintf '%s\\n' {shlex.quote(path)}\n", encoding="utf-8")
    git.chmod(0o755)
    output = tmp_path / "output"
    output.write_text("", encoding="utf-8")
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "EVENT": "pull_request",
        "GITHUB_OUTPUT": str(output),
    }
    subprocess.run(["bash", "-e", "-c", script], env=env, capture_output=True, check=True)
    return dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())


@needs_bash
def test_the_browser_tests_are_skipped_for_the_listed_paths_alone(tmp_path: Path) -> None:
    script = step(workflow("ci.yml")["jobs"]["changes"], "Choose the jobs from the changed paths")
    assert {path: choose(script, path, tmp_path)["e2e"] for path in SKIPS_E2E} == dict.fromkeys(SKIPS_E2E, "false")
    assert {path: choose(script, path, tmp_path)["e2e"] for path in RUNS_E2E} == dict.fromkeys(RUNS_E2E, "true")
    # tests/test_workflows.py reads the lock, so a pull request that changes it alone runs the Python tests.
    assert choose(script, "web/package-lock.json", tmp_path)["python"] == "true"
    # Every pattern of the first case statement that leaves e2e off, so that a new one fails here until listed.
    first_case = script.split('case "$path" in', 1)[1].split("esac", 1)[0]
    code = " ".join(line for line in first_case.splitlines() if not line.strip().startswith("#"))
    skipping = set()
    for arm in code.split(";;"):
        if ")" in arm:
            patterns, body = arm.split(")", 1)
            if "e2e=true" not in body:
                skipping |= {p.strip() for p in patterns.replace("\\", " ").split("|")}
    assert skipping == SKIP_PATTERNS
