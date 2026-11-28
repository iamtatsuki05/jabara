# Export weights to a standard safetensors file

This guide shows how to turn the weights in a Jabara archive back into a safetensors file that any tool can load, without restoring the whole checkpoint. The examples use a small checkpoint that a script writes.

`jabara export-weights ARCHIVE OUT` and `jabara.files.export_weights(archive_path, out)` write the tensors with the role `weight`. The command refuses an `OUT` that exists: it prints `jabara: OUT: already exists` and exits with status 1. `export_weights` replaces an existing `out` file without an error.

## Before you start

This guide works on its own, in an empty directory. Save [make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) there, as in the {doc}`../getting-started/tutorial`, and run it. It writes `checkpoint-1000/`, the checkpoint that the examples use, and needs the `torch` extra and `safetensors`, as in the tutorial.

```console
$ python make_checkpoint.py
```

## Export an archive of a safetensors file

Every tensor of an archive made from a `*.safetensors` file has the role `weight`, and the archive keeps the file's header. The output is the original file, byte for byte. The archive stays where it is. Skip the first command if `checkpoint-1000/model.safetensors.jbr` exists already, because `jabara compress` refuses a directory that holds both a file and its archive:

```console
$ jabara compress checkpoint-1000/model.safetensors --keep
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
$ jabara export-weights checkpoint-1000/model.safetensors.jbr exported.safetensors
```

`export-weights` prints nothing. This is the right command for the `model.safetensors.jbr` that the Hugging Face `Trainer` adapter writes, when you want to share the model and keep the checkpoint compressed.

In Python, the same call and a check that the file is identical to the original:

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

For any other archive, the output holds the tensors with the role `weight`, named as in the archive and in archive order. It leaves the other tensors out. Save a model's `state_dict` with `WeightsSchema` so that every tensor has that role (see {doc}`pytorch-loop`):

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

An archive with no `weight` tensor raises `ArchiveFormatError`, and the command prints `jabara: <archive>: no tensors with role 'weight'` and exits with status 1. Two archives are like this by default:

- The archive of `optimizer.pt`, whose tensors are optimizer state.
- The archive that `jabara compress` makes of a `.pt` or `.pth` file. `compress` saves those files with the optimizer roles, so the tensors of a model `state_dict` get the role `other`.

For a `.pt` file, load it and call `save_state` with `WeightsSchema` as above. `export-weights` takes no base, so it cannot read a delta archive (see {doc}`delta-checkpoints`).
