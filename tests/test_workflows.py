import json
import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def test_every_container_image_is_pinned_by_digest() -> None:
    images = [
        (path.name, image)
        for path in sorted(WORKFLOWS.glob("*.yml"))
        for image in re.findall(r"^\s+image: (\S+)$", path.read_text(encoding="utf-8"), flags=re.MULTILINE)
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
    workflow = (WORKFLOWS / "tests.yml").read_text(encoding="utf-8")
    tagged = re.findall(r"image: mcr\.microsoft\.com/playwright:v([0-9.]+)-[a-z]+@", workflow)
    assert len(locked) == 1
    assert tagged == list(locked)


def test_only_a_pull_request_cancels_its_superseded_ci_run() -> None:
    # Runs on main, scheduled runs and the runs that pages.yml calls each get a group of their own and finish.
    workflow = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    assert "format('ci-pr-{0}', github.event.pull_request.number)" in workflow
    assert "|| format('ci-run-{0}', github.run_id) }}" in workflow
    assert "  cancel-in-progress: ${{ github.event_name == 'pull_request' }}\n" in workflow
