# Jabara

A unified library for compressing training checkpoints: model weights and optimizer state.

The library is being landed through reviewed pull requests. See the open and merged pull requests for the current state.

## Install from source

```bash
git clone https://github.com/iamtatsuki05/jabara
cd jabara
uv sync
```

Python 3.10 or newer. `uv sync` installs the `dev` group, which includes the optional dependencies the tests use.

## Development

```bash
uv sync          # install the locked dependencies
uv run tox       # pytest, ruff check, ruff format --check, mypy
```

## Directory structure

```text
./
├── .github/workflows   # CI: tox on pull requests and on pushes to main
├── config/             # JSON experiment configs
├── data/
│   ├── raw/            # input data
│   ├── datasets/       # prepared datasets
│   ├── models/         # model weights and checkpoints
│   ├── outputs/        # experiment outputs
│   └── misc/           # everything else
├── docs/               # documentation
├── scripts/            # thin entry-point scripts
├── src/jabara/         # the library
├── tests/
├── DESIGN.md           # data shapes and module boundaries
├── pyproject.toml
├── tox.ini
└── uv.lock
```

Only `.gitkeep` files under `data/` are tracked.

## License

MIT. See [LICENSE](LICENSE).
