# Changelog fragments

A pull request that makes a change users can see adds one file here instead of editing `CHANGELOG.md`, so pull
requests do not conflict over the same lines.

- Name: `<slug>.md`, where `<slug>` is the branch name after the first `/`: branch `bugfix/split-rollback` writes
  `changelog.d/split-rollback.md`.
- Content: what would go under `## [Unreleased]` in `CHANGELOG.md`, and nothing else. One or more sections, each a
  heading `### Added`, `### Changed`, `### Deprecated`, `### Removed`, `### Fixed`, or `### Security`, a blank line,
  and bullets that start with `- ` and fit on one line. A blank line separates two sections, and the file ends with
  one newline.

```markdown
### Fixed

- `jabara split` leaves the archive as it was when a part cannot be written.
```

`tests/test_changelog.py` checks the form of every fragment here. A release runs `python3 scripts/changelog.py`, which
puts the bullets of every fragment, in the order of the file names, under the same heading of `## [Unreleased]`
after the bullets already there, and deletes the fragments (`docs/README.md`, "Releasing").
