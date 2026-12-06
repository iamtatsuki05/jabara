# Tutorial: compress and restore a checkpoint

In this tutorial, you compress, inspect, verify, and restore a small checkpoint directory using the `jabara` command. You then run the same workflow from Python with `save_state` and `load_state`.

You need Jabara installed with the `torch` extra in an active virtual environment. See {doc}`installation` for setup steps. The checkpoint script also requires `safetensors`. Install it into the same environment:

```console
$ pip install safetensors
```

In a uv project, run `uv add safetensors` instead, because uv environments do not include `pip`.

## Make a checkpoint directory

In an empty directory, save the script below as `make_checkpoint.py`. You can also copy `docs/_snippets/make_checkpoint.py` from the repository or download it [on GitHub](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py). The script trains a model with two 256 by 256 linear layers for three AdamW steps using a fixed seed. It then writes the weights, optimizer state, and trainer state using Hugging Face `Trainer` checkpoint file names.

```{literalinclude} ../_snippets/make_checkpoint.py
:language: python
```

Run the script:

```console
$ python make_checkpoint.py
```

You now have a `checkpoint-1000` directory containing `model.safetensors`, `optimizer.pt`, and `trainer_state.json`.

## Compress the directory

```console
$ jabara compress checkpoint-1000
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
checkpoint-1000/optimizer.pt.jbr: ... -> ... bytes (...% of original)
```

Each output line lists a new archive, its tensor byte size before and after compression, and the stored size as a percentage of the original.

Jabara writes and verifies both archives, then deletes `model.safetensors` and `optimizer.pt`. When given a directory, `jabara compress` processes only `*.safetensors` files and `optimizer.pt`, leaving `trainer_state.json` unchanged.

## Inspect the archives

```console
$ jabara ls checkpoint-1000
checkpoint-1000/model.safetensors.jbr: 4 tensors, ... -> ... bytes (...% of original)
  0.bias float32 [256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
  0.weight float32 [256, 256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
  2.bias float32 [256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
  2.weight float32 [256, 256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
checkpoint-1000/optimizer.pt.jbr: 13 tensors, ... -> ... bytes (...% of original)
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
  (remainder) uint8 [...] other bytegroup-zstd/1 ... -> ... bytes (...% of original)
```

Each tensor line prints the tensor name, dtype, shape, role, and codec. Jabara assigns each tensor a role based on its path in the checkpoint state. Tensors in a safetensors file receive the role `weight`. Tensors with a dtype that Jabara does not natively represent, such as FP8, are stored as raw bytes with the role `other`. In the optimizer state, `exp_avg` gets the role `adam_m` and `exp_avg_sq` gets the role `adam_v`.

An assigner selects the codec for each tensor. When you do not specify an assigner, Jabara uses `DefaultAssigner`, which assigns `bytegroup-zstd/1` to these `float32` tensors.

## Verify the archives

```console
$ jabara verify checkpoint-1000
ok checkpoint-1000/model.safetensors.jbr
ok checkpoint-1000/optimizer.pt.jbr
```

`verify` decodes every chunk and checks its CRC-32 checksum. If an archive is damaged, the command prints `jabara: <message>` and exits with status 1.

## Restore the directory

```console
$ jabara decompress checkpoint-1000
checkpoint-1000/model.safetensors
checkpoint-1000/optimizer.pt
```

`model.safetensors` and `optimizer.pt` match the original files byte for byte, and Jabara deletes the archives. Pass `--keep` to `compress` or `decompress` to preserve the input files. Pass `--recursive` to process a parent directory containing multiple checkpoints, such as `checkpoint-1000` and `checkpoint-2000`.

## Do the same from Python

`save_state` writes a nested state dictionary of tensors and plain Python values to an archive. Load the optimizer state from `optimizer.pt` and save it:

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

Open the archive to inspect and verify its contents. `stats()` returns one entry per tensor, and `verify()` raises an error if any chunk fails its checksum check:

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

`load_state` restores the same nested state. Compare it with the saved state:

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

Load the restored state into an optimizer just like the output of `torch.load`:

```{testcode}
model = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256))
optimizer = torch.optim.AdamW(model.parameters())
optimizer.load_state_dict(restored)
```

## Next steps

- {doc}`../reference/cli` lists every command and its options.
- {doc}`../reference/codecs` lists the built-in codecs.
- {doc}`../reference/api` documents `save_state`, `load_state`, `Archive`, and the rest of the Python API.
