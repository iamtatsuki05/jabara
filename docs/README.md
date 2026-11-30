# Documentation sources

This directory is the Sphinx project for the Jabara documentation. Pages are MyST Markdown, and the theme is furo. This note is for maintainers and is not part of the site.

Build the site (see Build below) and open `docs/_build/html/index.html`, or read the deployed site. Do not browse the Markdown sources in the repository browser: they use MyST directives (`literalinclude`, `include`, `automodule`) that GitHub shows as raw text, and the generated reference is not in them.

## Pages

The page set and the file names are stable. A translation mirrors this tree page for page, with the same relative paths. `index.md` holds the toctrees, one per section, in this order:

```text
index.md
getting-started/
    installation.md
    tutorial.md
how-to/
    hugging-face-trainer.md
    pytorch-lightning.md
    pytorch-loop.md
    choose-codecs.md
    delta-checkpoints.md
    lossy.md
    export-weights.md
    compare-codecs.md
    extend.md
explanation/
    tensor-roles.md
    lossless-by-default.md
    synchronous-save.md
    scope.md
reference/
    cli.md
    codecs.md
    archive-format.md
    schemas.md
    api.md
```

The sections follow Diátaxis. Getting started holds the installation page and a tutorial. How-to guides each answer one task, and explanation pages say why. Reference describes the command, the codecs, the archive format, the JSON schemas, and the Python API.

Files that are not pages:

- `_ext/jabara_reference.py` generates the reference fragments and is the Sphinx extension that refreshes them.
- `_generated/` holds the generated fragments. Pages include them, and Sphinx does not read them as pages. They hold the text of the code itself (argparse help, docstrings, JSON schemas), so a translation includes the same files.
- `_templates/base.html` and `_static/font-rules.css` set the pages in the fonts of the project page (see Fonts below).
- `_snippets/` holds scripts that pages include with `literalinclude` and that the tests run. The guides for the Trainer and Lightning import `tiny_trainer.py` and `tiny_lightning.py` from it in their `{testcode}` blocks (the doctest setup puts the folder on `sys.path`); `make_next_checkpoint.py` writes `checkpoint-1100/` for the delta guide.

## Build

Run these from the repository root. The CI job `docs` runs the same three commands. The second builds the Japanese site into the `ja/` folder of the first, so that one deployment serves both (see Japanese translation below).

```console
$ uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html
$ uv run --group docs sphinx-build -W --keep-going -b html docs/ja docs/_build/html/ja
$ uv run --group docs sphinx-build -W --keep-going -b doctest docs docs/_build/doctest
```

The English site is written to `docs/_build/html` and the Japanese site to `docs/_build/html/ja`. Git ignores both. Build the English site first, because the Japanese output sits inside its output folder. Internal cross references are checked by the HTML build, where a missing target is a warning and `-W` makes it an error. A `linkcheck` build would add nothing: it does not fetch external URLs, which keeps the build independent of the network, and the HTML build already fails on a broken internal link or anchor.

### Fonts

The documentation uses the fonts of the project page: BIZ UDPGothic for text and JetBrains Mono for code, with the same fallbacks. `conf.py` names them in furo's font stacks. The font files are not in `docs/`. `_templates/base.html` (and `ja/_templates/base.html`) link `fonts.css` at the root of the deployed site, which the web build writes from the files it already serves (`web/src/pages/fonts.css.ts`). A local build therefore needs no Node. It has no `fonts.css`, so its pages show these fonts only where they are installed and the system fonts of the stacks elsewhere. `_static/font-rules.css` stops the browser from faking a bold or an italic, because neither font has an italic and BIZ UDPGothic has only the weights 400 and 700. As on the project page, emphasis is bold. `web/scripts/check-site.mjs` fails when a page of either site loads no font face of the two families, or names a font file that the assembled site does not serve under its base path.

### Links from the top-level README

GitHub shows the MyST sources as raw text and the built pages are not in the repository, so `README.md` links the pages of the deployed English site by their full address, such as `https://iamtatsuki05.github.io/jabara/docs/reference/cli.html`. `README_JA.md` links the same pages of the Japanese site, such as `https://iamtatsuki05.github.io/jabara/docs/ja/reference/cli.html`. The exception is the language choice at the top of both, whose `English` and `日本語` links name the site of that language. A link to a page added in a pull request answers 404 until the next deployment. If the site moves, change the links in both READMEs and `SITE_DOCS` in `tests/docs/test_pages.py`, the one place the tests name the address.

- `tests/docs/test_pages.py` checks that every link of both READMEs into the documentation names a page that the English or the Japanese build writes, and that every relative link names an existing file.
- `tests/docs/test_translation.py` checks that `README_JA.md` links the Japanese twin of each English page that `README.md` links, in the same order.
- `web/scripts/check-site.mjs` fetches each of these links from the assembled site, served under its base path, in the CI job `site`.

## Generated reference

`python docs/_ext/jabara_reference.py` rewrites the files in `docs/_generated/` from the code:

- `cli.md` from the parsers of `jabara.cli` (Tap classes, which are `argparse` parsers).
- `codecs.md` from the codec registry: flags, `Params` defaults, docstrings, and the dtypes each codec accepts, found by coding a chunk of every dtype.
- `archive-index.schema.json` and `bench-report.schema.json` from `model_json_schema()`.

The Sphinx build runs the generator when it starts, so the site always shows the current code. The generator imports every codec's package, so it needs the `dev` group, which `uv run --group docs` installs with the docs group. `tests/docs/test_reference.py` fails when a committed file differs from what the generator produces. Commit the regenerated files with the code change.

## How the examples are tested

- Python examples on pages are `{testcode}` blocks with `{testoutput}`, which the doctest build runs, or `literalinclude` of a file under `docs/_snippets/` or `examples/`. `tests/docs/test_pages.py` fails on a plain `python` block.
- Shell examples are `console` blocks. `tests/docs/test_pages.py` runs every `$` line of a page, in order, in an empty temporary directory, requires exit status 0, and compares what the command writes to standard output with the lines shown after it. Standard error is not compared.
  - The directory holds only the `_snippets/` scripts that the page includes or links. A guide that uses `checkpoint-1000/` says so and runs `python make_checkpoint.py` first. The top-level `README.md` is the exception: it starts with that checkpoint, because it works on one that the reader has.
  - The number of lines must equal the number shown, so a command shown with no output lines must print nothing. `...` in a shown line matches any text within that line.
  - A shown output of one line that starts with `{` is JSON. The command must print exactly one line, which parses as a JSON object with the same top-level keys in the same order. `...` stands for a value that varies, and any other shown value must equal the printed one.
  - For `jabara bench`, the lines of a `zipnn/1` row are dropped before the comparison, because that row exists only where the optional package is installed.
  - Install and clone commands are not run, and the commands in this note are run by the CI job `docs`.
- The Python blocks in the top-level `README.md` and `README_JA.md` are run by the same test file. The Japanese pages have no tests of their own for examples: `tests/docs/test_translation.py` requires their blocks to equal the English ones, so the English examples are the ones that run.

## Japanese translation

`docs/ja/` holds the Japanese pages, with the same relative paths as the English ones, plus `README_JA.md` for the top-level README. `docs/ja/README.md` is the maintainers' note for it and keeps the term list.

- **Build.** `docs/ja/conf.py` runs `docs/conf.py` and sets `language = "ja"`, the title, the source directory of the "Edit this page" link, and its own sidebar and templates, so the two sites share all other configuration. The English configuration excludes `ja/`, and the Japanese site is built into `ja/` of the English output. The site that is served has the English pages at its root and the Japanese pages below `ja/`.
- **Generated fragments stay English.** A Japanese page includes the same files of `_generated/` and the same `automodule` directives as the English one, and translates the prose around them. The landing page says so.
- **Includes.** A Japanese page sits one folder deeper, so its `literalinclude` and `include` paths have one more `../` (`../../_snippets/make_checkpoint.py`). Nothing else in a code block differs from the English page, comments in code included.
- **Language switch.** The sidebar of every page links to the same page in the other language, with a relative link from `_templates/language-switch.html` (English) or `ja/_templates/language-switch.html` (Japanese). The Japanese sidebar also links back to the project page.
- **Sphinx's own Japanese catalog** breaks the reStructuredText of one string ("alias of"), so `ja/locale/` overrides it.

`tests/docs/test_translation.py` keeps the Japanese pages from drifting:

- The page set equals the English one, apart from the page ids in `NOT_YET_TRANSLATED`. The list is empty when the translation is complete. A page that is listed must not exist in Japanese, so the list cannot hide a finished page.
- The toctrees of the two `index.md` files have the same options and entries. Captions differ.
- The fenced blocks of a page equal those of its English page, in order. An include counts by the file it names.
- The inline code and the link targets of a page form the same set in both languages, with one exception. A file that has a Japanese version, such as `scripts/integrations/transformers/README_JA.md`, is declared in `TRANSLATED_FILES`; a Japanese page must link the Japanese version, which counts as the English file in the comparison. Any other difference fails.
- The first line of a Japanese page records the git blob id (first 12 hex digits) of the English source it was translated from, as `% translated-from: blob <id>`. `README_JA.md` records the blob id of `README.md` in an HTML comment on its first line. The test computes the id from the file, so it needs no git history and runs in a shallow checkout. After an English edit it fails until the translation is updated and the line shows the new id. To see what changed in English, run `git diff <recorded id> $(git hash-object -w docs/<page>.md)`; in a shallow clone, run `git fetch --unshallow` first. Then translate the change and set the line to the output of `git hash-object docs/<page>.md | cut -c1-12`. `docs/ja/README.md` gives the same steps in Japanese.
- `README_JA.md` has the sections and blocks of `README.md`, links the Japanese pages in the same places, and the two READMEs link to each other at the top.

The doctest build is not repeated for the Japanese pages, because their blocks equal the English ones.

## Releasing

A release is a version bump merged into `main`. Make it in one pull request:

- Set the version in `pyproject.toml` and `src/jabara/__init__.py` (`tests/test_version.py` checks that they agree), run `uv lock`, and update the other places that quote it: the `writer` string in `DESIGN.md` and in `reference/archive-format.md` with its Japanese page (the doctest build prints it), and `web/package.json` with `web/package-lock.json`.
- Add a `## [X.Y.Z] - YYYY-MM-DD` section of short notes to `CHANGELOG.md`, and at the bottom a `[X.Y.Z]:` link that compares the new tag with the previous one. `tests/test_release_notes.py` fails while the current version has no section.

On the push to `main`, `.github/workflows/release.yml` reads the version. If release `vX.Y.Z` exists, it stops there. Otherwise it runs the test suite, writes the notes with `scripts/release_notes.py`, and creates the tag and the release `vX.Y.Z` at the merged commit, marked as the latest. The notes are the version's `CHANGELOG.md` section, then every pull request merged since the previous tag as "Title (#N) by @author", grouped by the labels `enhancement`, `bug`, `documentation`, and `dependencies` (one "Changes" list when no pull request has one), the contributors outside the maintainers, and the compare link. Versions are plain `X.Y.Z`. Nothing is published to PyPI.
