# Installation

Jabara needs Python 3.10 or newer. It is not on PyPI yet, so install it from a clone, into a virtual environment. On a Python that your operating system or Homebrew manages, `pip install .` outside a virtual environment stops with `externally-managed-environment`.

With uv, `uv sync` creates `.venv` and installs the locked dependencies of the core and of the extras you name with `--extra`. `--no-dev` leaves out the test tools:

```console
$ git clone https://github.com/iamtatsuki05/jabara
$ cd jabara
$ uv sync --no-dev --extra torch
$ source .venv/bin/activate
```

With pip, create and activate the virtual environment first, then install with the extras:

```console
$ git clone https://github.com/iamtatsuki05/jabara
$ cd jabara
$ python -m venv .venv
$ source .venv/bin/activate
$ pip install ".[torch]"
```

On Windows, run `.venv\Scripts\activate` in place of the `source` line. Later pages assume the environment is active. With uv you can skip activation and start each command with `uv run`.

The core depends on `numpy`, `zstandard`, and `pydantic`. It does not import torch, and it runs without a GPU.

## Optional extras

Each integration needs its extra. Name an extra after `--extra` for uv, or in brackets for pip. Several extras go together: `uv sync --no-dev --extra hf --extra zipnn` and `pip install ".[hf,zipnn]"` install the same set.

| Extra | Installs | Needed for |
| --- | --- | --- |
| `torch` | `torch` | `jabara.torch` (`save_state`, `load_state`), `jabara compress` and `jabara bench` on `.pt` and `.pth` files, and `jabara decompress` of their archives |
| `hf` | `torch`, `transformers`, `accelerate` | `jabara.hf`, the Hugging Face `Trainer` adapter |
| `lightning` | `torch`, `lightning` | `jabara.lightning`, the PyTorch Lightning plugin |
| `zipnn` | `zipnn` | the `zipnn/1` codec, which raises `MissingDependencyError` without it |

Importing `jabara`, `jabara.torch`, or `jabara.hf` does not import torch. Jabara imports torch when you call a function that needs it. `jabara.lightning` imports torch and Lightning when you import it. The `zipnn` package imports torch itself, so the first `zipnn/1` encode or decode in a process loads torch.

## Check the installation

`jabara codecs` lists the registered codecs:

```console
$ jabara codecs
bytegroup-zstd/1
quant8-linear/1
quant8-log/1
raw/1
sub-delta/1
xor-delta/1
zipnn/1
zstd/1
```

## Develop Jabara

`uv sync` in the clone installs the locked dependencies of the `dev` group, which holds the packages of every extra and the test tools. `uv run tox` runs the tests, ruff, and mypy.

Next, follow the {doc}`tutorial`.
