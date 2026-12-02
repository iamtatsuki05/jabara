# Documentation sources

This directory is the Sphinx project for the Jabara documentation: MyST Markdown pages with the furo theme. This note is for maintainers and is not part of the site.

Read the built site (`docs/_build/html/index.html`, see Build below) or the deployed one, not the Markdown in the repository browser. GitHub shows the MyST directives (`literalinclude`, `include`, `automodule`) as raw text, and the generated reference is not in the sources.

## Pages

The page set and the file names are stable, and a translation mirrors them with the same relative paths. `index.md` holds one toctree per section, in this order:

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
    choose-codecs.md
    delta-checkpoints.md
    lossy.md
    export-weights.md
    split-archives.md
    run-from-a-config-file.md
    compare-codecs.md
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
    codecs.md
    formats.md
    archive-format.md
    schemas.md
    api.md
```

The sections follow Diátaxis.

Files that are not pages:

- `_ext/jabara_reference.py` generates the reference fragments and is the Sphinx extension that refreshes them.
- `_generated/` holds the generated fragments. Pages include them, and Sphinx does not read them as pages. They hold the text of the code itself (argparse help, docstrings, JSON schemas), so a translation includes the same files.
- `_templates/base.html` and `_static/font-rules.css` set the pages in the fonts of the project page (see Fonts below).
- `_snippets/` holds scripts that pages include with `literalinclude` and that the tests run. The Trainer and Lightning guides import `tiny_trainer.py` and `tiny_lightning.py` from it in their `{testcode}` blocks, and the doctest setup puts the directory on `sys.path`. `make_next_checkpoint.py` writes `checkpoint-1100/` for the delta guide.

## Build

Run these from the repository root. The CI job `docs` runs the same three commands.

```console
$ uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html
$ uv run --group docs sphinx-build -W --keep-going -b html docs/ja docs/_build/html/ja
$ uv run --group docs sphinx-build -W --keep-going -b doctest docs docs/_build/doctest
```

The English site goes to `docs/_build/html` and the Japanese site to `docs/_build/html/ja`, so one deployment serves both. Build the English site first, because the Japanese output sits inside its output directory. Git ignores both. The HTML build checks internal cross-references and anchors, and `-W` turns a missing target into an error. No `linkcheck` build runs. The HTML build already covers internal links, and the build does not fetch external URLs, so it needs no network.

### Fonts

The documentation uses the fonts of the project page: BIZ UDPGothic for text and JetBrains Mono for code, with the same fallbacks. `conf.py` names them in furo's font stacks. The font files are not in `docs/`. `_templates/base.html` (and `ja/_templates/base.html`) link `fonts.css` at the root of the deployed site, which the web build writes from the files it already serves (`web/src/pages/fonts.css.ts`). A local build therefore needs no Node. It has no `fonts.css`, so its pages show these fonts only where they are installed and the system fonts of the stacks elsewhere. `_static/font-rules.css` stops the browser from faking a bold or an italic, because neither font has an italic and BIZ UDPGothic has only the weights 400 and 700. As on the project page, emphasis is bold. `web/scripts/check-site.mjs` fails when a page of either site loads no font face of the two families, or names a font file that the assembled site does not serve under its base path.

### Links from the top-level README

GitHub shows the MyST sources as raw text, and the built pages are not in the repository. So `README.md` links the pages of the deployed English site by their full address, such as `https://jabara.iamtatsuki05.com/docs/reference/cli.html`, and `README_JA.md` links the same pages of the Japanese site, such as `https://jabara.iamtatsuki05.com/docs/ja/reference/cli.html`. The exception is the language choice near the top of both, whose `English` and `日本語` links name the site of that language. The top of each README is an HTML header (the centred title, the badges, and the picture), so its links and images are `href` and `src` attributes, not Markdown links. A link to a page added in a pull request answers 404 until the next deployment. If the site moves, change the links in both READMEs and `SITE_DOCS` in `tests/docs/test_pages.py`, the one place the tests name the address.

Four checks cover these links. `tests/docs/test_pages.py` requires each link into the documentation, Markdown or `href`, to name a page that the English or the Japanese build writes, and each relative link or image to name an existing file. `tests/docs/test_translation.py` requires `README_JA.md` to link the Japanese twin of each English page that `README.md` links, in the same order. `web/scripts/check-site.mjs` fetches each link from the assembled site, served under its base path, in the CI job `site`. `tests/test_wheel.py` builds the package and requires its long description, which PyPI shows outside the repository, to name every link and image by its full address at the release's tag (`pyproject.toml` rewrites the relative ones).

## Generated reference

`python docs/_ext/jabara_reference.py` rewrites the files in `docs/_generated/` from the code:

- `cli.md` from the parsers of `jabara.cli` (Tap classes, which are `argparse` parsers).
- `codecs.md` from the codec registry: flags, `Params` defaults, docstrings, and the dtypes each codec accepts, found by coding a chunk of every dtype.
- `formats.md` from the format registry: the frameworks and file names of each checkpoint file format, and the size of its module in non-blank lines.
- `format-entry.txt` and `format-entry-test.txt`: the source of the built-in `.npy` format and of its test, which the extend how-to shows as a whole entry.
- `archive-index.schema.json` and `bench-report.schema.json` from `model_json_schema()`.

The Sphinx build runs the generator when it starts, so the site shows the current code. The generator imports every codec's package, so it needs the `dev` group, which `uv run --group docs` installs with the `docs` group. `tests/docs/test_reference.py` fails when a committed file differs from the generator's output, so commit the regenerated files with the code change.

## How the examples are tested

- Python examples on pages are `{testcode}` blocks with `{testoutput}`, which the doctest build runs, or a `literalinclude` of a file under `docs/_snippets/` or `examples/`. `tests/docs/test_pages.py` fails on a plain `python` block.
- Shell examples are `console` blocks. `tests/docs/test_pages.py` runs every `$` line of a page, in order, in an empty temporary directory. Each command must exit with status 0, and its standard output must match the lines shown after it. Standard error is not compared.
  - The directory holds only the `_snippets/` scripts that the page includes or links. A guide that uses `checkpoint-1000/` says so and runs `python make_checkpoint.py` first. The top-level `README.md` starts with that checkpoint already in place, because it works on one that the reader has.
  - The output must have as many lines as shown, so a command shown with no output must print nothing. `...` in a shown line matches any text within that line.
  - A shown output of one line that starts with `{` is JSON. The command must print exactly one line: a JSON object with the same top-level keys in the same order. `...` stands for a value that varies, and every other shown value must equal the printed one.
  - For `jabara bench`, the lines of a `zipnn/1` row are dropped before the comparison, because that row exists only where the optional package is installed.
  - Install and clone commands are not run. The CI job `docs` runs the commands in this note.
- The same test file runs the Python blocks of the top-level `README.md` and `README_JA.md`. The Japanese pages have no example tests of their own: `tests/docs/test_translation.py` requires their blocks to equal the English ones, which run.

## Japanese translation

`docs/ja/` holds the Japanese pages, with the same relative paths as the English ones, and `README_JA.md` translates the top-level README. `docs/ja/README.md` is the maintainers' note for the translation and keeps the term list.

- **Build.** `docs/ja/conf.py` runs `docs/conf.py`, then sets `language = "ja"`, the title, the source directory of the "Edit this page" link, and its own sidebar and templates. The two sites share all other configuration. The English configuration excludes `ja/`. The served site has the English pages at its root and the Japanese pages below `ja/`.
- **Generated fragments stay English.** A Japanese page includes the same files of `_generated/` and the same `automodule` directives as the English one, and translates the prose around them. The landing page says so.
- **Includes.** A Japanese page sits one directory deeper, so its `literalinclude` and `include` paths have one more `../` (`../../_snippets/make_checkpoint.py`). Nothing else in a code block differs from the English page, comments in code included.
- **Language switch.** The sidebar of every page links to the same page in the other language, with a relative link from `_templates/language-switch.html` (English) or `ja/_templates/language-switch.html` (Japanese). The Japanese sidebar also links back to the project page.
- **Sphinx's own Japanese catalog** breaks the reStructuredText of one string ("alias of"), so `ja/locale/` overrides it.

`tests/docs/test_translation.py` keeps the Japanese pages from drifting. It requires the English page set, apart from the page ids in `NOT_YET_TRANSLATED` (empty when the translation is complete), the same toctree entries, equal fenced blocks in order, and the same inline code and link targets. A page listed in `NOT_YET_TRANSLATED` must not exist in Japanese. A file that has a Japanese version, such as `scripts/integrations/transformers/README_JA.md`, is declared in `TRANSLATED_FILES`, and a Japanese page links that version. `README_JA.md` must have the sections and blocks of `README.md`, link the Japanese pages in the same places, and link `README.md` at the top. The module docstring gives the details.

Each Japanese page starts with the git blob id (first 12 hex digits) of the English source it was translated from, as `% translated-from: blob <id>`. `README_JA.md` puts it in an HTML comment. The test computes the id from the file, so it works in a shallow checkout. After an English edit it fails until you update the translation:

1. Show the English change with `git diff <recorded id> $(git hash-object -w docs/<page>.md)`. In a shallow clone, run `git fetch --unshallow` first.
2. Translate the change.
3. Set the line to the output of `git hash-object docs/<page>.md | cut -c1-12`.

`docs/ja/README.md` gives the same steps in Japanese. The doctest build does not run for the Japanese pages, because their blocks equal the English ones.

## Releasing

A release is a version bump merged into `main`, in one pull request:

- Set the version in `pyproject.toml` and `src/jabara/__init__.py` (`tests/test_version.py` checks that they agree), and run `uv lock`. Update the other places that quote it: the `writer` string in `DESIGN.md` and in `reference/archive-format.md` with its Japanese page (the doctest build prints it), the example output of `jabara --version` in `reference/cli.md` with its Japanese page, and `web/package.json` with `web/package-lock.json`. Then set the `translated-from` line of each Japanese page whose English page the bump edits (`archive-format.md` and `cli.md`), as in step 3 of Japanese translation above.
- Set `DATE` in `src/jabara/_man.py` to the release date and run `uv run python scripts/gen_man_pages.py`: each manual page names the version and its date (`tests/jabara/test_man.py`).
- Update the branch from `main`, then run `python3 scripts/changelog.py`. It moves the bullets of every fragment in `changelog.d/` under `## [Unreleased]` in `CHANGELOG.md` and deletes the fragments; a malformed fragment stops it with the file and the line, and nothing is written.
- Rename `## [Unreleased]` to `## [X.Y.Z] - YYYY-MM-DD`, add short notes if the version needs them, and at the bottom a `[X.Y.Z]:` link that compares the new tag with the previous one. `tests/test_release_notes.py` fails while the current version has no section.
- Fragments keep reaching `main` while the pull request is open. Each time you update the branch from `main`, run `python3 scripts/changelog.py` again and move the bullets it puts under the new `## [Unreleased]` into the `## [X.Y.Z]` section.

On the push to `main`, `.github/workflows/release.yml` reads the version and stops if release `vX.Y.Z` exists. Otherwise it fails while a fragment is left in `changelog.d/` or `## [Unreleased]` holds notes, which the release notes would leave out (`python3 scripts/changelog.py --check`); a fix is a pull request that moves them into the version's section. Then it runs the test suite, writes the notes with `scripts/release_notes.py`, and creates the tag and the release `vX.Y.Z` at the merged commit, marked as the latest. The notes are, in order:

- the version's `CHANGELOG.md` section
- every pull request merged since the previous tag as "Title (#N) by @author", grouped by the labels `enhancement`, `bug`, `documentation`, and `dependencies` (one "Changes" list when no pull request has one)
- the contributors outside the maintainers
- the compare link

Versions are plain `X.Y.Z`.

### Publishing to PyPI

A release does not reach PyPI by itself. `.github/workflows/publish.yml` uploads a released tag when someone starts it from the Actions tab or with `gh workflow run publish.yml -f tag=vX.Y.Z -f index=testpypi`, and never on a push or a pull request. It checks out the tag, builds the sdist and the wheel with `uv build`, fails unless the version in `pyproject.toml` equals the tag, runs `twine check --strict`, and uploads to the chosen index with trusted publishing: no API token is stored in the repository. Publish to `testpypi` first, install from there with `pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ jabara==X.Y.Z` (the dependencies come from PyPI), then run it again with `pypi`. An index refuses a version it already has, so a fix after an upload is a new version.

To set up trusted publishing once, on each of pypi.org and test.pypi.org:

1. Sign in and open "Your account" > "Publishing" (for a project that does not exist yet, this adds a pending publisher).
2. Add a GitHub publisher with the project name `jabara`, the owner `iamtatsuki05`, the repository `jabara`, the workflow `publish.yml`, and the environment `pypi` (on test.pypi.org, `testpypi`).
3. In the repository's settings on GitHub, create the environments `pypi` and `testpypi`, and set the deployment branches of each to `main` only. PyPI checks the workflow file's name and the environment, not the branch, so without this a `publish.yml` edited on another branch could upload. Add yourself as a required reviewer of `pypi` if an upload should wait for an approval.

The first upload creates the project on the index and turns the pending publisher into a regular one. Jabara is on PyPI from 0.2.1. The README is the project's page there, and its links point at the release tag, so a README change reaches PyPI with the next version.
