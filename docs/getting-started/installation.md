# Installation

Jabara needs Python 3.10 or newer. Install it from [PyPI](https://pypi.org/project/jabara/) into a virtual environment. Outside one, `pip install` stops with `externally-managed-environment` on a Python that your operating system or Homebrew manages.

With pip, create and activate the virtual environment, then install:

```console
$ python -m venv .venv
$ source .venv/bin/activate
$ pip install "jabara[torch]"
```

In a uv project, `uv add` records Jabara in `pyproject.toml` and installs it into the project's `.venv`:

```console
$ uv add "jabara[torch]"
```

On Windows, run `.venv\Scripts\activate` in place of the `source` line. Later pages assume that the environment is active. With uv, you can instead start each command with `uv run`.

The library's tests run on Linux with Python 3.10 to 3.14, and on macOS (Apple silicon) and Windows with Python 3.13. A change is merged only when they pass on all three. On Windows, these differ:

- The `zipnn` extra does not install (see below), so the `zipnn/1` codec is missing. An archive written with it elsewhere can still be listed, split, and joined; the commands that decode it (`verify`, `decompress`, `export-weights`, `bench`) exit with status 1 and name the extra.
- The paths that the commands print use `\`, where these pages show `/`.
- Windows does not let a program replace or delete a file that another program holds open. `compress`, `decompress`, `split`, and `join` then exit with status 1 and the system's message, such as `[WinError 5] Access is denied` or `[WinError 32] The process cannot access the file because it is being used by another process`. When a file could not be replaced, it stays as it was: close the other program and run the command again. When the new file is in place and the old one could not be deleted (the source of `compress` without `--keep`, the archive of `decompress` without `--keep`, or a part after `join`), the new file is complete, and `jabara verify` on the archive confirms it; delete the leftover yourself once the other program has closed it. Running the command again would stop at the leftover.
- Windows cannot sync a directory to the disk. Jabara syncs a file's contents before it renames the file into place, but after a power loss a rename that the command finished may not have reached the disk, so the old file can be the one you find.
- `save_state` and `write_archive` refuse a skeleton (the nested structure that `save_state` records) more than 97 levels deep on Windows, about 200 on Linux and macOS. An archive written elsewhere with a deeper one still opens on Windows. Model and optimizer states nest far less.
- The tests that use symbolic links run on Windows with administrator rights.
- Training with more than one process through `torchrun` does not start with the Windows build of PyTorch: `torchrun` asks for libuv, which that build does not have. The Hugging Face `Trainer` adapter's support for more than one process is therefore not tested on Windows.

The core depends on `numpy`, `zstandard`, and `pydantic`. It does not import torch and needs no GPU.

## Optional extras

Each optional feature needs its extra. Name it in brackets after the package name: `pip install "jabara[hf,zipnn]"` and `uv add "jabara[hf,zipnn]"` install the same two extras.

| Extra | Installs | Needed for |
| --- | --- | --- |
| `torch` | `torch` | `jabara.torch` (`save_state`, `load_state`), the names and roles of the tensors of a `torch.save` file when `jabara compress` or `jabara bench` reads one (without it they are `storage/<key>` with the role `other`), and `jabara decompress` of an archive that Jabara 0.1.0 wrote from a torch file |
| `hf` | `torch`, `transformers`, `accelerate` | `jabara.hf`, the Hugging Face `Trainer` adapter |
| `lightning` | `torch`, `lightning` | `jabara.lightning`, the PyTorch Lightning plugin |
| `zipnn` | `zipnn` | the `zipnn/1` codec, which raises `MissingDependencyError` without it (`jabara bench` skips it with a notice on stderr) |
| `yaml` | `pyyaml` | `--config` with a `.yaml` or `.yml` file; without it the command prints how to install it and exits with status 1 (see {doc}`../how-to/run-from-a-config-file`) |
| `hdf5` | `h5py` | `jabara compress` and `jabara bench` on HDF5 files (`*.h5`, `*.hdf5`, a Keras `*.weights.h5`) and Keras `*.keras` files; without it they exit with status 1 and name the extra |

The `torch`, `hf`, and `lightning` extras require torch 2.10 or later. Up to 2.9.1, `torch.load(weights_only=True)`, which Jabara calls on a torch file, can run code that the file holds (CVE-2026-24747, and up to 2.5.1 CVE-2025-32434). Under an older torch that another package installed, Jabara does not call it: the tensors of a torch file get the role `other`, and `load_state` refuses the archive of one. Under such a torch, the state of Lightning's `StochasticWeightAveraging` also holds a function, so `JabaraCheckpointIO` raises `UnsupportedStateError` at the first save of a run that uses it.

The `hf` extra also requires transformers 5.10 or later, and the `lightning` extra lightning 2.6.6 or later: older releases have advisories with a fix (in transformers, code that a model repository names runs on loading, and `save_pretrained` writes outside its directory; in lightning, `load_from_checkpoint` runs code that a checkpoint names).

The `zipnn` extra does not install on Windows: zipnn publishes no wheel for Windows, and its source does not build with the Microsoft C compiler.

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

To change Jabara itself, install it from a clone of https://github.com/iamtatsuki05/jabara instead. `uv sync` in the clone installs the locked dependencies of the `dev` group, which holds the packages of every extra and the test tools. `uv run tox` runs the tests, Ruff, and mypy.

Next, follow the {doc}`tutorial`.
