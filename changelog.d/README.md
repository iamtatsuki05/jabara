# Changelog fragments

For each user-visible change, add a file here. Leave `CHANGELOG.md` to the release process. This keeps pull requests from editing the same lines.

## Name

Use `<slug>.md`, where `<slug>` is the branch name after the first `/`. For example, the branch `bugfix/split-rollback` uses `changelog.d/split-rollback.md`.

## Content

Write the entry as it should appear under `## [Unreleased]` in `CHANGELOG.md`.

1. Choose one or more headings from `### Added`, `### Changed`, `### Deprecated`, `### Removed`, `### Fixed`, and `### Security`.
2. Leave a blank line after each heading. Add bullets that start with `- ` and fit on one line.
3. Separate sections with a blank line. End the file with one newline.

```markdown
### Fixed

- `jabara split` leaves the archive as it was when a part cannot be written.
```

## Validation and releases

`tests/test_changelog.py` checks each fragment. During a release, `python3 scripts/changelog.py` reads fragments in filename order. It appends each bullet to the matching section under `## [Unreleased]` and deletes the fragments. See [Releasing](../docs/README.md#releasing).
