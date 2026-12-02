# Notes for coding agents

This file is for agents that change the Jabara code base. To use Jabara on checkpoints, read
[skills/jabara/SKILL.md](skills/jabara/SKILL.md) instead.

[DESIGN.md](DESIGN.md) is the contract: data shapes, module boundaries, file formats, and the behaviour of every
command. Change it first when a shape or a behaviour changes, and keep code, tests, and docs in agreement with it.
[docs/README.md](docs/README.md) explains how the documentation is built, tested, and translated.

## Set up and check

```console
$ uv sync                                        # Python 3.10 or newer; the default groups include torch
$ uv run pytest tests/jabara/test_cli.py -n 2    # run the test files your change touches
$ uv run ruff check src tests && uv run ruff format --check src tests
$ uv run mypy src tests
$ uv run tox -e lint                             # every linter on every path that CI checks
```

The full suite (`uv run tox -e py`) runs `pytest -n auto` and loads the machine heavily. Leave it to CI unless the
change touches shared code such as `jabara.container`. Set `OMP_NUM_THREADS=2` for runs that import torch or numpy.

On a pull request, CI runs the tests of `tests/jabara_experiments` under Python 3.13 alone; the library tests still
run under 3.10 there. The run on `main` after a merge, the weekly run and a release run the experiment tests under 3.10
as well. A break of the experiment code under 3.10 alone therefore shows after the merge, and GitHub notifies only the
person who started that run: whoever merged, or, for the weekly run, whoever last edited its schedule in
`.github/workflows/ci.yml`. Check the Actions tab after a merge that can affect the experiment tests under 3.10, such
as one that touches `src/jabara_experiments/`, `tests/jabara_experiments/`, `uv.lock` or `pyproject.toml`.

Pages and generated files:

- `uv run python docs/_ext/jabara_reference.py` rewrites `docs/_generated/` (the command help, the codec table, the
  JSON schemas). Run it after you change a parser, a codec, or a pydantic model, and commit the result;
  `tests/docs/test_reference.py` fails otherwise.
- `tests/docs/test_pages.py` runs every `$` line of the `console` blocks on the pages and compares the output.
- An English page under `docs/` has a Japanese twin under `docs/ja/` with a `% translated-from: blob <id>` line. After
  you edit the English page, update the Japanese one and that line (steps in `docs/README.md`).
- A new documentation page goes into a toctree of `docs/index.md` and `docs/ja/index.md`, the page list in
  `docs/README.md`, and `web/public/llms.txt`.

## Rules that are easy to break

- The core never imports torch, transformers, lightning, safetensors, or zipnn at module level (`DESIGN.md`,
  "Layers"). Import them inside the function that needs them. Ruff rule TID253 enforces this, and tests check that
  `import jabara` and the cheap commands load no torch.
- Lossless by default. Nothing may pick a lossy codec unless the caller passes `allow_lossy=True`; the command has no
  way to do it.
- Archives already written must stay readable. The format versions are 1 and 2 (`DESIGN.md`, "Archive format"), and
  `tests/jabara/test_archive_bytes.py` pins the bytes that the writer produces; do not change its digests to make a
  change pass. Every archive records the id of each tensor's codec, which carries a version (`bytegroup-zstd/1`), so
  a codec whose output changes gets a new version instead.
- The command's text output, messages, and exit statuses are documented in `docs/reference/cli.md` and quoted by tests
  and pages. Changing one means changing all three. The output of `compress`, `verify`, and `decompress` on a
  checkpoint directory appears in a published demo video; keep it unchanged.
- Every value that crosses a boundary is a pydantic model with `frozen=True` and `extra="forbid"`.
- The API reference shows each module's `__all__`. A name meant for users or extension authors goes into `__all__`
  with a docstring (a `#:` comment for a constant); any other public-looking name goes into `INTERNAL` in
  `tests/docs/test_public_api.py`.

## Do not edit

- `scripts/integrations/{transformers/run_clm,pytorch_imagenet/main,pytorch_lightning/imagenet}.py` outside the
  fenced `# >>> jabara` blocks: the rest is upstream code, byte for byte, and CI compares it
  (`scripts/integrations/README.md`).
- Measured results: the reports in `web/public/data/` are copied unchanged from experiment runs by
  `web/scripts/publish_report.py`. Do not edit or regenerate a number by hand.
- Generated files: `docs/_generated/`, the `*.generated.ts` files under `web/src/`, the generated blocks of
  `web/index.html` (`web/scripts/gen_site_data.py`), and `uv.lock` (use `uv lock`).
- `LICENSE`, and the upstream license files and `THIRD_PARTY.md` under `scripts/integrations/`.

## Pull requests

- One reviewable change per pull request, from a branch off `main`. Titles and commits are `type(scope): subject`
  or `type: subject`, in English, imperative.
- For a change users can see, add one fragment to `changelog.d/`, named after the branch (`bugfix/split-rollback`
  writes `changelog.d/split-rollback.md`), and leave `CHANGELOG.md` alone: a release folds the fragments into it.
  [changelog.d/README.md](changelog.d/README.md) gives the form, and `tests/test_changelog.py` checks it. Do not bump
  the version: a version bump merged into `main` creates a release (`docs/README.md`, "Releasing").
- The repository is public. Do not put local absolute paths, host names, e-mail addresses, or tokens in commits,
  pull requests, or files.
