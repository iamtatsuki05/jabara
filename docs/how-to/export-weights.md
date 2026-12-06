# Export weights to a standard safetensors file

You can export model weights from a Jabara archive into a standard safetensors file without restoring the full checkpoint. Both `jabara export-weights ARCHIVE OUT` and `jabara.files.export_weights(archive_path, out)` write only the tensors with role `weight`. If `OUT` already exists, the CLI command refuses to overwrite it, prints `jabara: OUT: already exists`, and exits with status 1. By contrast, `export_weights` replaces an existing `out` file without raising an error.

## Before you start

Start in an empty directory. Save [make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) there and run it. Like the {doc}`../getting-started/tutorial`, this script requires the `torch` extra and `safetensors`, and it writes `checkpoint-1000/` for the examples below.

```console
$ python make_checkpoint.py
```

## Export an archive of a safetensors file

When an archive was created from a `*.safetensors` file, `export-weights` rebuilds the whole file from the header stored in the archive. The output matches the original file byte for byte, and the archive stays in place. If `checkpoint-1000/model.safetensors.jbr` already exists and restores to the same file, the `compress` command below prints `checkpoint-1000/model.safetensors: skipped, already compressed` and changes nothing. If it exists with different content, the command stops and prints what it found and how to proceed (see {doc}`../reference/cli`).

```console
$ jabara compress checkpoint-1000/model.safetensors --keep
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
$ jabara export-weights checkpoint-1000/model.safetensors.jbr exported.safetensors
```

`export-weights` prints nothing on success. To share a model while keeping its checkpoint compressed, run this command on the `model.safetensors.jbr` archive written by the Hugging Face `Trainer` adapter.

You can run the same export from Python and verify that the output equals the original file.

```{testsetup}
import runpy

runpy.run_path(f"{SNIPPETS}/make_checkpoint.py")
```

```{testcode}
import filecmp

from jabara.files import compress_file, export_weights

compress_file("checkpoint-1000/model.safetensors", keep=True)
export_weights("checkpoint-1000/model.safetensors.jbr", "exported.safetensors")
print(filecmp.cmp("checkpoint-1000/model.safetensors", "exported.safetensors", shallow=False))
```

```{testoutput}
True
```

Calling `export_weights` again with the same `out` path replaces the existing file.

```{testcode}
from pathlib import Path

Path("exported.safetensors").write_bytes(b"not a safetensors file")
export_weights("checkpoint-1000/model.safetensors.jbr", "exported.safetensors")
print(filecmp.cmp("checkpoint-1000/model.safetensors", "exported.safetensors", shallow=False))
```

```{testoutput}
True
```

## Export from `save_state`

For any archive not created from a safetensors file, `export-weights` writes only tensors with role `weight` using their archive names and archive order, omitting all other tensors. To give every tensor in a model's `state_dict` the role `weight`, save it with `WeightsSchema` (see {doc}`pytorch-loop`).

```{testcode}
import torch
from safetensors.torch import load_file

from jabara.schemas import WeightsSchema
from jabara.torch import save_state

model = torch.nn.Linear(4, 2)
save_state(model.state_dict(), "model.jbr", schema=WeightsSchema())
export_weights("model.jbr", "linear.safetensors")

exported = load_file("linear.safetensors")
print(sorted(exported))
print(all(torch.equal(exported[name], tensor) for name, tensor in model.state_dict().items()))
```

```{testoutput}
['bias', 'weight']
True
```

Jabara pads the safetensors header with spaces to a multiple of 8 bytes. If a tensor has a dtype that safetensors cannot store, export raises `UnsupportedDtypeError`.

## When there is nothing to export

If an archive has no `weight` tensors, `export_weights` raises `ArchiveFormatError`. The CLI command prints `jabara: <archive>: no tensors with role 'weight'` and exits with status 1. Two kinds of archive have no `weight` tensors by default:

- An archive of `optimizer.pt`, whose tensors contain optimizer state.
- An archive created by `jabara compress` from a `.pt` or `.pth` file. Because `compress` assigns optimizer roles to those files, tensors in a model `state_dict` receive role `other`.

To export weights from a `.pt` file, load it in Python and save it with `save_state` and `WeightsSchema` as shown above. Because `export-weights` does not accept a base archive, it cannot read a delta archive (see {doc}`delta-checkpoints`).
