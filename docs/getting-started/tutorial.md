# Tutorial: compress and restore a checkpoint

In this tutorial you compress a small checkpoint directory with the `jabara` command, inspect it, verify it, and restore it. Then you do the same from Python with `save_state` and `load_state`.

You need Jabara with the `torch` extra, installed in an active virtual environment (see {doc}`installation`), and the `safetensors` package, which the checkpoint script below uses to write the model weights. Install it into the same environment:

```console
$ pip install safetensors
```

If you created the environment with `uv sync`, run `uv pip install safetensors` instead, because uv environments have no `pip`.

## Make a checkpoint directory

In an empty directory, save this script as `make_checkpoint.py` (`docs/_snippets/make_checkpoint.py` in the clone, or [on GitHub](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py)). It trains a small model of two 256 by 256 linear layers for three AdamW steps with a fixed seed, and writes three files with the names that a Hugging Face `Trainer` checkpoint uses for the weights, the optimizer state, and the trainer state.

```{literalinclude} ../_snippets/make_checkpoint.py
:language: python
```

Run it:

```console
$ python make_checkpoint.py
```

You now have a directory `checkpoint-1000` with `model.safetensors`, `optimizer.pt`, and `trainer_state.json`.

## Compress the directory

```console
$ jabara compress checkpoint-1000
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
checkpoint-1000/optimizer.pt.jbr: ... -> ... bytes (...% of original)
```

Each line names a new archive and gives the tensor bytes before and after compression, with the stored size as a percentage of the original.

`model.safetensors` and `optimizer.pt` are gone. Jabara wrote and verified both archives before it deleted them. `trainer_state.json` is unchanged, because in a directory `jabara compress` takes only the `*.safetensors` files and `optimizer.pt`.

## Inspect the archives

```console
$ jabara ls checkpoint-1000
checkpoint-1000/model.safetensors.jbr: 4 tensors, ... -> ... bytes (...% of original)
  0.bias float32 [256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
  0.weight float32 [256, 256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
  2.bias float32 [256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
  2.weight float32 [256, 256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
checkpoint-1000/optimizer.pt.jbr: 12 tensors, ... -> ... bytes (...% of original)
  state/0/step float32 [] step bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/0/exp_avg float32 [256, 256] adam_m bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/0/exp_avg_sq float32 [256, 256] adam_v bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/1/step float32 [] step bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/1/exp_avg float32 [256] adam_m bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/1/exp_avg_sq float32 [256] adam_v bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/2/step float32 [] step bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/2/exp_avg float32 [256, 256] adam_m bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/2/exp_avg_sq float32 [256, 256] adam_v bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/3/step float32 [] step bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/3/exp_avg float32 [256] adam_m bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/3/exp_avg_sq float32 [256] adam_v bytegroup-zstd/1 ... -> ... bytes (...% of original)
```

Jabara gives each tensor a role from its place in the state, such as `weight` or `adam_m`. An assigner picks a codec for each tensor, and with no assigner Jabara uses `DefaultAssigner`. Each tensor line gives the name, dtype, shape, role, and codec. Every tensor of a safetensors file has the role `weight`. In the optimizer state, `exp_avg` has the role `adam_m` and `exp_avg_sq` has the role `adam_v`. All of these tensors are `float32`, so the default assigner gave each of them `bytegroup-zstd/1`.

## Verify the archives

```console
$ jabara verify checkpoint-1000
ok checkpoint-1000/model.safetensors.jbr
ok checkpoint-1000/optimizer.pt.jbr
```

`verify` decodes every chunk and checks its CRC-32. A damaged archive makes it print `jabara: <message>` and exit with status 1.

## Restore the directory

```console
$ jabara decompress checkpoint-1000
checkpoint-1000/model.safetensors
checkpoint-1000/optimizer.pt
```

`model.safetensors` is byte-identical to the file the script wrote. `optimizer.pt` holds the same nested state with the same bits in every tensor. Its file bytes can differ, because `torch.save` writes the file again. The archives are deleted. Add `--keep` to `compress` or `decompress` to keep the input files.

## Do the same from Python

`save_state` writes a nested state of tensors and plain values to an archive. Load the optimizer state from `optimizer.pt` and save it:

```{testsetup}
import runpy

runpy.run_path(f"{SNIPPETS}/make_checkpoint.py")
```

```{testcode}
import torch
from jabara.torch import save_state

state = torch.load("checkpoint-1000/optimizer.pt", weights_only=True)
info = save_state(state, "optimizer.jbr")
print(info.path)
```

```{testoutput}
optimizer.jbr
```

Open the archive to inspect and verify it. `stats()` gives one entry per tensor, and `verify()` raises an error if any chunk does not match its checksum:

```{testcode}
from jabara.container import Archive

with Archive.open("optimizer.jbr") as archive:
    archive.verify()
    for stat in archive.stats():
        print(stat.meta.name, stat.meta.role, stat.codec)
```

```{testoutput}
state/0/step step bytegroup-zstd/1
state/0/exp_avg adam_m bytegroup-zstd/1
state/0/exp_avg_sq adam_v bytegroup-zstd/1
state/1/step step bytegroup-zstd/1
state/1/exp_avg adam_m bytegroup-zstd/1
state/1/exp_avg_sq adam_v bytegroup-zstd/1
state/2/step step bytegroup-zstd/1
state/2/exp_avg adam_m bytegroup-zstd/1
state/2/exp_avg_sq adam_v bytegroup-zstd/1
state/3/step step bytegroup-zstd/1
state/3/exp_avg adam_m bytegroup-zstd/1
state/3/exp_avg_sq adam_v bytegroup-zstd/1
```

`load_state` returns the same nested state. Compare it with the state you saved:

```{testcode}
from jabara.torch import load_state

restored = load_state("optimizer.jbr")
print(restored["param_groups"] == state["param_groups"])
print(all(
    torch.equal(restored["state"][i][key], state["state"][i][key])
    for i in state["state"]
    for key in state["state"][i]
))
```

```{testoutput}
True
True
```

The restored state loads into an optimizer as the output of `torch.load` does:

```{testcode}
model = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256))
optimizer = torch.optim.AdamW(model.parameters())
optimizer.load_state_dict(restored)
```

## Next steps

- {doc}`../reference/cli` lists every command and its options.
- {doc}`../reference/codecs` lists the built-in codecs.
- {doc}`../reference/api` documents `save_state`, `load_state`, `Archive`, and the rest of the Python API.
