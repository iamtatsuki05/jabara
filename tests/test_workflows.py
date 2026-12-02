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
