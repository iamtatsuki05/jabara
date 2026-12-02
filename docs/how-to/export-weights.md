# Export weights to a standard safetensors file

You can write the weights in a Jabara archive to a safetensors file that any tool can load, without restoring the whole checkpoint. `jabara export-weights ARCHIVE OUT` and `jabara.files.export_weights(archive_path, out)` write the tensors with the role `weight`. The command refuses an `OUT` that exists: it prints `jabara: OUT: already exists` and exits with status 1. `export_weights` replaces an existing `out` file without an error.

## Before you start

Start in an empty directory. Save [make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) there and run it. Like the {doc}`../getting-started/tutorial`, it needs the `torch` extra and `safetensors`. It writes `checkpoint-1000/`, which the examples use.

```console
$ python make_checkpoint.py
```

## Export an archive of a safetensors file

For an archive made from a `*.safetensors` file, `export-weights` writes the file back whole from the header that the archive keeps, so the output is the original file, byte for byte. The archive stays in place. If `checkpoint-1000/model.safetensors.jbr` already exists and gives the file back, the first command prints `checkpoint-1000/model.safetensors: skipped, already compressed` and changes nothing; otherwise it refuses with a line that says what it found and what to do (see {doc}`../reference/cli`):

```console
$ jabara compress checkpoint-1000/model.safetensors --keep
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
$ jabara export-weights checkpoint-1000/model.safetensors.jbr exported.safetensors
```

`export-weights` prints nothing. To share the model while the checkpoint stays compressed, run it on the `model.safetensors.jbr` that the Hugging Face `Trainer` adapter writes.

In Python, make the same call and check that the file equals the original:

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

A second call with the same `out` replaces the file:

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

For any other archive, the output holds the tensors with the role `weight`, under their archive names and in archive order, and leaves out the rest. Save a model's `state_dict` with `WeightsSchema` so that every tensor has that role (see {doc}`pytorch-loop`):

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

The header is padded with spaces to a multiple of 8 bytes. A dtype that safetensors cannot hold raises `UnsupportedDtypeError`.

## When there is nothing to export

An archive with no `weight` tensor raises `ArchiveFormatError`, and the command prints `jabara: <archive>: no tensors with role 'weight'` and exits with status 1. By default, two kinds of archive have none:

- The archive of `optimizer.pt`, whose tensors are optimizer state.
- The archive that `jabara compress` makes of a `.pt` or `.pth` file. `compress` gives those files the optimizer roles, so the tensors of a model `state_dict` get the role `other`.

For a `.pt` file, load it and call `save_state` with `WeightsSchema` as above. `export-weights` takes no base, so it cannot read a delta archive (see {doc}`delta-checkpoints`).
