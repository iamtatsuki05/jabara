# Documentation sources

Read the [English](https://jabara.iamtatsuki05.com/docs/) or [Japanese](https://jabara.iamtatsuki05.com/docs/ja/) site to see the examples and generated reference. GitHub displays MyST directives as raw text.

## Build

Run these commands from the repository root. The `docs` job runs the same checks in CI.

```console
$ uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html
$ uv run --group docs sphinx-build -W --keep-going -b html docs/ja docs/_build/html/ja
$ uv run --group docs sphinx-build -W --keep-going -b doctest docs docs/_build/doctest
```

Build English first. The Japanese output sits inside the English output so that one deployment serves both. Open `docs/_build/html/index.html` or `docs/_build/html/ja/index.html`. Git ignores the build directory.

Sphinx checks internal links and anchors. With `-W`, a missing target fails the build. The build does not fetch external links.

## Pages

The landing page highlights common tasks. Its hidden MyST `toctree` blocks populate the Furo sidebar. Each entry shows a page title. Section headings appear on the page itself.

Keep paths stable across languages. When you add a page, update both indexes, the list below, and `web/public/llms.txt`. The four groups under `how-to/` cover training, file management, compression methods, and automation.

```text
index.md
getting-started/
    installation.md
    tutorial.md
how-to/
    hugging-face-trainer.md
    pytorch-lightning.md
    pytorch-loop.md
    compress-many-runs.md
    restore-many-files.md
    export-weights.md
    split-archives.md
    run-from-a-config-file.md
    choose-codecs.md
    compare-codecs.md
    delta-checkpoints.md
    lossy.md
    use-from-an-agent.md
    extend.md
explanation/
    use-cases.md
    archivers.md
    tensor-roles.md
    lossless-by-default.md
    synchronous-save.md
    scope.md
reference/
    cli.md
    api.md
    formats.md
    codecs.md
    archive-format.md
    schemas.md
```

### Supporting files

- `_ext/jabara_reference.py` generates reference material when Sphinx starts.
- `_generated/` contains fragments shared by both languages. Sphinx includes them in pages and excludes them from the page list.
- `_snippets/` contains scripts that pages include with `literalinclude`. The doctest setup adds this directory to `sys.path`. The training guides import `tiny_trainer.py` and `tiny_lightning.py` in `{testcode}` blocks. The delta guide uses `make_next_checkpoint.py` to create `checkpoint-1100/`.

### Fonts

Both sites use BIZ UDPGothic for prose and JetBrains Mono for code. `conf.py` sets the font stacks. Each language's `_templates/base.html` links to `fonts.css` at the site root. The web build generates it from `web/src/pages/fonts.css.ts`.

A local Sphinx build needs no Node. Without `fonts.css`, the browser uses installed fonts or the system fallbacks. `_static/font-rules.css` disables synthetic styles. Neither font has italics, and BIZ UDPGothic has only weights 400 and 700. Emphasis appears in bold.

`web/scripts/check-site.mjs` checks that both sites load the fonts and serve every font file under the base path.

### Links from the top-level README

Link to the published page in the README's language. Use a full URL such as `https://jabara.iamtatsuki05.com/docs/reference/cli.html` or `https://jabara.iamtatsuki05.com/docs/ja/reference/cli.html`. The language badges always link to their respective sites. A new page returns 404 until deployment.

Use `href` and `src` in the HTML header. Use Markdown links in the body. If the site moves, update both READMEs and `SITE_DOCS` in `tests/docs/test_pages.py`.

| Check | What it verifies |
| --- | --- |
| `tests/docs/test_pages.py` | Each documentation link names a built page. Relative links and images name existing files. |
| `tests/docs/test_translation.py` | The Japanese README links to the corresponding pages in the same order. |
| `web/scripts/check-site.mjs` | The assembled site serves the links under its base path in the `site` job. |
| `tests/test_wheel.py` | PyPI gets full URLs for links and images. `pyproject.toml` rewrites relative URLs to point to the release tag. |

## Generated reference

`python docs/_ext/jabara_reference.py` rewrites the files in `docs/_generated/` from the code:

- `cli.md` from the parsers of `jabara.cli` (Tap classes, which are `argparse` parsers).
- `codecs.md` from the codec registry: flags, `Params` defaults, docstrings, and the dtypes each codec accepts, found by coding a chunk of every dtype.
- `formats.md` from the format registry: the frameworks and file names of each checkpoint file format, and the size of its module in non-blank lines.
- `format-entry.txt` and `format-entry-test.txt`: the source of the built-in `.npy` format and of its test, which the extend how-to shows as a whole entry.
- `archive-index.schema.json` and `bench-report.schema.json` from `model_json_schema()`.

The Sphinx build runs the generator when it starts, so the site shows the current code. The generator imports every codec's package, so it needs the `dev` group, which `uv run --group docs` installs with the `docs` group. `tests/docs/test_reference.py` fails when a committed file differs from the generator's output, so commit the regenerated files with the code change.

## How the examples are tested

Use `{testcode}` and `{testoutput}` for Python examples, or include a file from `docs/_snippets/` or `examples/` with `literalinclude`. The doctest build runs the test blocks. `tests/docs/test_pages.py` rejects plain Python blocks on site pages and runs the Python examples in both root READMEs.

For shell examples, use `console` blocks. The same test runs the `$` lines of each page in order. It skips installation and clone commands. Each page gets a temporary directory with only the scripts it includes or links. Run `python make_checkpoint.py` before using `checkpoint-1000/`. The root READMEs assume the checkpoint already exists.

Each command must exit with status 0. The test compares standard output and ignores standard error.

- Show every output line. Use `...` for variable text within a line. A command with no output shown must print nothing.
- For a single line starting with `{`, show one JSON object. Top-level keys must match in order. Use `...` for variable values.
- For `jabara bench`, the test omits the optional `zipnn/1` row before comparing output.

## Japanese translation

Use the [Japanese glossary and style guide](ja/README.md). Mirror the English page path under `docs/ja/`. Translate the root README in `README_JA.md`.

1. View the change with `git diff <recorded id> $(git hash-object -w docs/<page>.md)`. In a shallow clone, run `git fetch --unshallow` first.
2. Translate the prose. Keep code, comments, generated fragments, and `automodule` directives in English. Add one `../` to each `include` or `literalinclude` path.
3. Run `git hash-object docs/<page>.md | cut -c1-12`. Record the result on the first line as `% translated-from: blob <id>`. In `README_JA.md` use `<!-- translated-from: blob <id> -->` with the hash of `README.md`.

`tests/docs/test_translation.py` checks the page set, navigation, examples, inline code, links, and source hashes. It checks section levels in the READMEs too. Identical examples let us run doctests only in English.

- List untranslated page IDs in `NOT_YET_TRANSLATED`. Those pages must be absent from the Japanese site.
- Declare translated files outside the site in `TRANSLATED_FILES` and link to the Japanese version.

### Site configuration

`docs/conf.py` excludes `ja/`. `docs/ja/conf.py` loads that configuration and sets the language, title, edit links, sidebar, and templates. Each site's `_templates/language-switch.html` links to the corresponding page in the other language. The Japanese sidebar also links to the project page.

`ja/locale/` overrides the Sphinx translation of “alias of” because the original translation breaks reStructuredText.

## Releasing

Merging a version bump into `main` triggers a release. Prepare one pull request for a version of the form `X.Y.Z`.

### Prepare the release

1. Set the version in `pyproject.toml` and `src/jabara/__init__.py`. Run `uv lock`. `tests/test_version.py` checks that the versions agree.
2. Update the `writer` string in `DESIGN.md` and `reference/archive-format.md`. Update the `jabara --version` example in `reference/cli.md`. Update both Japanese pages and their source hashes.
3. Update `web/package.json` and `web/package-lock.json`.
4. Set `DATE` in `src/jabara/_man.py` to the release date. Run `uv run python scripts/gen_man_pages.py` to refresh the version and date on each manual page. See `tests/jabara/test_man.py`.
5. Update the branch from `main`. Run `python3 scripts/changelog.py`. It moves fragments from `changelog.d/` into `## [Unreleased]` in `CHANGELOG.md` and deletes the fragments. If a fragment is malformed, it reports the file and line without writing changes.
6. Rename that heading to `## [X.Y.Z] - YYYY-MM-DD`. Add any release notes and a `[X.Y.Z]:` link at the bottom comparing the new tag with the previous tag. `tests/test_release_notes.py` requires the version section.

After each update from `main`, rerun `python3 scripts/changelog.py`. Move any new bullets from `## [Unreleased]` into the release section.

### Check the release

On a push to `main`, `.github/workflows/release.yml` stops if release `vX.Y.Z` already exists. Otherwise it runs `python3 scripts/changelog.py --check`. If fragments or unreleased notes remain, move them into the release section in a follow-up pull request.

The workflow runs the tests and builds the notes with `scripts/release_notes.py`. It tags the merged commit and marks release `vX.Y.Z` as the latest. The notes include, in order,

- the version's `CHANGELOG.md` section
- merged pull requests since the previous tag as “Title (#N) by @author”, grouped by `enhancement`, `bug`, `documentation`, and `dependencies`, or one “Changes” list if none have these labels
- contributors outside the maintainers
- the comparison link

### Publishing to PyPI

Publishing requires a manual run of `.github/workflows/publish.yml`. The workflow checks out the released tag, builds the source distribution and wheel with `uv build`, and checks that the version in `pyproject.toml` matches the tag. It runs `twine check --strict` before uploading via trusted publishing. The repository stores no API token.

An index will not accept the same version twice. Fixes after an upload require a new version.

1. Start the workflow from Actions or run `gh workflow run publish.yml -f tag=vX.Y.Z -f index=testpypi`.
2. Install the test release with `pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ jabara==X.Y.Z`. Dependencies come from PyPI.
3. Run the workflow again with `pypi`.

#### One-time setup

To set up trusted publishing once, on each of pypi.org and test.pypi.org:

1. Sign in and open "Your account" > "Publishing" (for a project that does not exist yet, this adds a pending publisher).
2. Add a GitHub publisher with the project name `jabara`, the owner `iamtatsuki05`, the repository `jabara`, the workflow `publish.yml`, and the environment `pypi` (on test.pypi.org, `testpypi`).
3. In the repository's settings on GitHub, create the environments `pypi` and `testpypi`, and set the deployment branches of each to `main` only. PyPI checks the workflow file's name and the environment, not the branch, so without this a `publish.yml` edited on another branch could upload. Add yourself as a required reviewer of `pypi` if an upload should wait for an approval.

The first upload creates the project on the index and turns the pending publisher into a regular one. Jabara is on PyPI from 0.2.1. The README is the project's page there, and its links point at the release tag, so a README change reaches PyPI with the next version.
