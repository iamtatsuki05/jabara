from __future__ import annotations

from pathlib import Path
from types import ModuleType

import pytest

from jabara import __version__
from tests.scripts import load_script

ROOT = Path(__file__).resolve().parents[1]

CHANGELOG = """# Changelog

## [0.2.0] - 2026-12-01

- Added a thing.

## [0.1.0] - 2026-07-16

First release.

[0.2.0]: https://github.com/o/r/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/o/r/releases/tag/v0.1.0
"""

GENERATED = """## What's Changed
* Fix A by @alice in https://github.com/o/r/pull/12
* Add B by @owner in https://github.com/o/r/pull/10
* Port https://github.com/other/x/pull/999 by @bob in https://github.com/o/r/pull/13
* Fix A by @alice in https://github.com/o/r/pull/12

## New Contributors
* @alice made their first contribution in https://github.com/o/r/pull/12

**Full Changelog**: https://github.com/o/r/compare/v0.1.0...v0.2.0
"""


@pytest.fixture(scope="module")
def rn() -> ModuleType:
    # registered: the dataclass looks its module up in sys.modules
    return load_script(ROOT / "scripts" / "release_notes.py", register=True)


def pr(rn: ModuleType, number: int, **overrides: object) -> object:
    fields: dict[str, object] = {
        "number": number,
        "title": f"PR {number}",
        "author": "owner",
        "is_bot": False,
        "association": "OWNER",
        "labels": frozenset(),
    }
    fields.update(overrides)
    return rn.PullRequest(**fields)


def test_changelog_section_stops_at_next_section_and_link_definitions(rn: ModuleType) -> None:
    assert rn.changelog_section(CHANGELOG, "0.2.0") == "- Added a thing."
    assert rn.changelog_section(CHANGELOG, "0.1.0") == "First release."


@pytest.mark.parametrize("version", ["0.3.0", "0.1"])
def test_changelog_section_missing_fails(rn: ModuleType, version: str) -> None:
    with pytest.raises(SystemExit, match="no '## \\["):
        rn.changelog_section(CHANGELOG, version)


def test_repository_changelog_has_a_section_for_the_current_version(rn: ModuleType) -> None:
    # The release workflow fails on main when a version bump lands without its section; this fails the PR instead.
    assert rn.changelog_section((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), __version__)


def test_previous_tag_picks_highest_older_semver(rn: ModuleType) -> None:
    tags = ["v0.1.10", "v0.1.9", "v0.2.0", "nightly", "v0.1.2"]
    assert rn.previous_tag(tags, "0.2.0") == "v0.1.10"
    assert rn.previous_tag(tags, "0.1.2") is None
    assert rn.previous_tag(["v0.1.0"], "0.1.0") is None


def test_previous_tag_refuses_a_version_that_is_not_x_y_z(rn: ModuleType) -> None:
    with pytest.raises(SystemExit, match=r"is not X\.Y\.Z"):
        rn.previous_tag([], "0.2.0rc1")


def test_generated_notes_parsing(rn: ModuleType) -> None:
    assert rn.pr_numbers(GENERATED, "o/r") == [12, 10, 13]
    assert rn.first_time_contributors(GENERATED) == {"alice"}


def test_render_credits_community_and_links_compare(rn: ModuleType) -> None:
    prs = [
        pr(rn, 12, title="Fix A", author="alice", association="CONTRIBUTOR", labels=frozenset({"bug"})),
        pr(rn, 10, title="Add B"),
        pr(rn, 11, title="Bump x", author="dependabot[bot]", is_bot=True, association="NONE"),
    ]
    notes = rn.render(
        repo="o/r", version="0.2.0", summary="- Added a thing.", prs=prs, first_timers={"alice"}, prev="v0.1.0"
    )
    assert notes == (
        "# Release v0.2.0\n"
        "\n"
        "- Added a thing.\n"
        "\n"
        "## Bugfixes\n"
        "\n"
        "* Fix A (#12) by @alice\n"
        "\n"
        "## Other changes\n"
        "\n"
        "* Add B (#10) by @owner\n"
        "* Bump x (#11) by @dependabot[bot]\n"
        "\n"
        "## Community contributions\n"
        "\n"
        "The following contributors made changes in this release. Thank you!\n"
        "\n"
        "* @alice (first contribution)\n"
        "    * Fix A (#12)\n"
        "\n"
        "**Full Changelog**: [`v0.1.0...v0.2.0`](https://github.com/o/r/compare/v0.1.0...v0.2.0)\n"
    )


def test_render_without_labels_uses_one_changes_section_and_no_compare_for_first_release(rn: ModuleType) -> None:
    notes = rn.render(
        repo="o/r", version="0.1.0", summary="First release.", prs=[pr(rn, 1)], first_timers=set(), prev=None
    )
    assert notes == "# Release v0.1.0\n\nFirst release.\n\n## Changes\n\n* PR 1 (#1) by @owner\n"
