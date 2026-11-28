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
- `_snippets/` holds scripts that pages include with `literalinclude` and that the tests run. The guides for the Trainer and Lightning import `tiny_trainer.py` and `tiny_lightning.py` from it in their `{testcode}` blocks (the doctest setup puts the folder on `sys.path`); `make_next_checkpoint.py` writes `checkpoint-1100/` for the delta guide.

## Build

Run these from the repository root. The CI job `docs` runs the same two commands.

```console
$ uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html
$ uv run --group docs sphinx-build -W --keep-going -b doctest docs docs/_build/doctest
```

The site is written to `docs/_build/html`, which git ignores. Internal cross references are checked by the HTML build, where a missing target is a warning and `-W` makes it an error. A `linkcheck` build would add nothing: it does not fetch external URLs, which keeps the build independent of the network, and the HTML build already fails on a broken internal link or anchor.

### Links from the top-level README

`README.md` is plain Markdown and links to the built pages by relative paths such as `docs/reference/cli.html`. These links assume that the site is deployed so that its root page is at `docs/index.html`, relative to the address that serves the README. If the site goes to another base path, change those links. `tests/docs/test_pages.py` checks that every relative link of the README names an existing file, and that a `docs/<page>.html` link names a page of this tree.

## Generated reference

`python docs/_ext/jabara_reference.py` rewrites the files in `docs/_generated/` from the code:

- `cli.md` from the argparse parser of `jabara.cli`.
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
- The Python blocks in the top-level `README.md` are run by the same test file.
