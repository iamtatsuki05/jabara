# Installation

Jabara requires Python 3.10 or newer. Install it from [PyPI](https://pypi.org/project/jabara/) into a virtual environment. Outside a virtual environment, `pip install` stops with `externally-managed-environment` on Python installations managed by your operating system or Homebrew.

With pip, create and activate a virtual environment, then install Jabara:

```console
$ python -m venv .venv
$ source .venv/bin/activate
$ pip install "jabara[torch]"
```

In a uv project, `uv add` records Jabara in `pyproject.toml` and installs it into the project's `.venv`:

```console
$ uv add "jabara[torch]"
```

On Windows, run `.venv\Scripts\activate` instead of the `source` line. Later pages assume the virtual environment is active. With uv, you can prefix each command with `uv run` instead of activating the environment.

The test suite runs on Linux with Python 3.10 to 3.14, and on macOS (Apple silicon) and Windows with Python 3.13. Changes merge only when tests pass on all three platforms. Windows has the following platform differences:

- The `zipnn` extra does not install on Windows, so the `zipnn/1` codec is unavailable. You can still list, split, and join an archive created with `zipnn/1` on another platform. Commands that decode `zipnn/1` (`verify`, `decompress`, `export-weights`, and `bench`) exit with status 1 and report the missing extra.
- Command output prints `\` as the path separator instead of the `/` shown in this documentation.
- Windows prevents a program from replacing or deleting a file held open by another process. When that happens, `compress`, `decompress`, `split`, and `join` exit with status 1 and print the system error, such as `[WinError 5] Access is denied` or `[WinError 32] The process cannot access the file because it is being used by another process`. If Jabara could not replace a file, the original file remains unchanged. Close the other program and run the command again. If Jabara wrote the new file but could not delete the old one, such as the source file after `compress` without `--keep`, the archive after `decompress` without `--keep`, or a part file after `join`, the new file is already complete. Run `jabara verify` on the archive to confirm, then delete the leftover file once the other program closes it, because rerunning the command stops at the leftover file.
- Windows cannot flush directory metadata to disk. Jabara syncs each file's contents before renaming it into place, but a completed rename may not survive a sudden power loss, leaving the old file on disk.
- `save_state` and `write_archive` record a skeleton describing the nested state structure, and they reject skeletons deeper than 97 levels on Windows or about 200 levels on Linux and macOS. Archives written on another platform with a deeper skeleton still open on Windows. Typical model and optimizer states are far shallower.
- Tests that create symbolic links require administrator rights on Windows.
- Multi-process training with `torchrun` does not start on the Windows build of PyTorch because `torchrun` requires libuv, which that build omits. Multi-process support in the Hugging Face `Trainer` adapter is therefore not tested on Windows.

The core package depends on `numpy`, `zstandard`, and `pydantic`. It does not import torch and needs no GPU.

## Optional extras

Each optional feature requires its matching extra in brackets after the package name. For example, `pip install "jabara[hf,zipnn]"` and `uv add "jabara[hf,zipnn]"` install the same two extras.

| Extra | Installs | Needed for |
| --- | --- | --- |
| `torch` | `torch` | `jabara.torch` (`save_state` and `load_state`), reading tensor names and roles from `torch.save` files in `jabara compress` and `jabara bench` (otherwise named `storage/<key>` with role `other`), and running `jabara decompress` on torch archives written by Jabara 0.1.0 |
| `hf` | `torch`, `transformers`, `accelerate` | `jabara.hf`, the Hugging Face `Trainer` adapter |
| `lightning` | `torch`, `lightning` | `jabara.lightning`, the PyTorch Lightning plugin |
| `zipnn` | `zipnn` | The `zipnn/1` codec. Without it, `zipnn/1` raises `MissingDependencyError` and `jabara bench` skips the codec with a notice on stderr |
| `yaml` | `pyyaml` | Passing a `.yaml` or `.yml` file to `--config`. Without it, the command prints install instructions and exits with status 1. See {doc}`../how-to/run-from-a-config-file` |
| `hdf5` | `h5py` | Running `jabara compress` and `jabara bench` on HDF5 files (`*.h5`, `*.hdf5`, and Keras `*.weights.h5`) and Keras `*.keras` files. Without it, both commands exit with status 1 and report the missing extra |

The `torch`, `hf`, and `lightning` extras require torch 2.10 or later. In torch versions up to 2.9.1, `torch.load(weights_only=True)` can execute code embedded in a torch file under CVE-2026-24747, and versions up to 2.5.1 are also affected by CVE-2025-32434. When another package installs an older torch version, Jabara skips `torch.load(weights_only=True)`. As a result, tensors in a torch file receive the role `other`, and `load_state` refuses to load archives created from torch files. Under an older torch version, Lightning's `StochasticWeightAveraging` state also contains a function, so `JabaraCheckpointIO` raises `UnsupportedStateError` on the first save.

The `hf` extra also requires transformers 5.10 or later, and the `lightning` extra requires lightning 2.6.6 or later. Earlier releases have security advisories with fixes available. In older transformers versions, loading a model can run code named by the repository and `save_pretrained` can write outside its target directory. In older lightning versions, `load_from_checkpoint` can run code named by a checkpoint.

The `zipnn` extra does not install on Windows because zipnn publishes no Windows wheel and its source does not build with the Microsoft C compiler.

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

To modify Jabara itself, install it from a clone of https://github.com/iamtatsuki05/jabara instead. Running `uv sync` in the clone installs the locked dependencies of the `dev` group, which includes every extra and the test tools. Run `uv run tox` to run the tests, Ruff, and mypy.

Next, follow the {doc}`tutorial`.
