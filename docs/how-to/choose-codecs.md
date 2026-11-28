# Choose codecs per role

This guide shows how to give the weights and each kind of optimizer state their own codec. It assumes that you know what a role is (see {doc}`../explanation/tensor-roles`) and that you have a checkpoint to try it on.

An assigner picks a `CodecChoice` for every tensor from its `TensorMeta`, which includes the tensor's role. Pass the assigner as `assign=` to `save_state`, `write_archive`, `compress_file`, `compress_dir`, `jabara.hf.attach`, or `JabaraCheckpointIO`. With no assigner, Jabara uses `DefaultAssigner`: `bytegroup-zstd/1` for float dtypes and `zstd/1` for everything else.

## Before you start

This guide works on its own, in an empty directory. Save [make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) there, as in the {doc}`../getting-started/tutorial`, and run it. It writes `checkpoint-1000/`, the checkpoint that the examples use, and needs the `torch` extra and `safetensors`, as in the tutorial.

```console
$ python make_checkpoint.py
```

## Pick codecs with `RoleAssigner`

`RoleAssigner` maps a role name to a `CodecChoice`. A role that the mapping does not list goes to `default`, which is `DefaultAssigner()` when you leave it out.

```{testsetup}
import runpy

runpy.run_path(f"{SNIPPETS}/make_checkpoint.py")
```

```{testcode}
import torch

from jabara.assign import CodecChoice, RoleAssigner
from jabara.container import Archive
from jabara.torch import save_state

state = torch.load("checkpoint-1000/optimizer.pt", weights_only=True)
assigner = RoleAssigner(
    {
        "adam_m": CodecChoice(codec_id="zstd/1", params={"level": 9}),
        "adam_v": CodecChoice(codec_id="zstd/1", params={"level": 9}),
    }
)
save_state(state, "optimizer.jbr", assign=assigner)

with Archive.open("optimizer.jbr") as archive:
    for role, codec in sorted({(s.meta.role, s.codec) for s in archive.stats()}):
        print(role, codec)
```

```{testoutput}
adam_m zstd/1
adam_v zstd/1
step bytegroup-zstd/1
```

The first and second moments use `zstd/1` at level 9. The `step` tensors are not listed, so the default assigner picks `bytegroup-zstd/1` for them. `params` takes the codec's parameters, checked against the codec's `Params` model, and the codec's defaults fill in what you leave out. The archive records the id and the full parameters of every tensor, so a reader rebuilds the same codec. {doc}`../reference/codecs` lists the codecs and their parameters.

A choice that names an unknown codec raises `UnknownCodecError`. Parameters that the codec does not accept raise `pydantic.ValidationError`. Both come when the archive is written, not when you build the assigner.

## The other built-in assigners

- `UniformAssigner(choice)` applies one choice to every float tensor and `DefaultAssigner` to the rest.
- `RoleAssigner(by_role, default=...)` takes another assigner as `default`, so `RoleAssigner({"weight": ...}, default=UniformAssigner(...))` sends every other role to one codec.

A role is any string. The built-in schemas produce `weight`, `adam_m`, `adam_v`, `adam_vmax`, `momentum`, `muon_momentum`, `step`, and `other`. A schema that you write can add more (see {doc}`extend`).

## Choose from the command line

`jabara compress` has no option that picks a codec. It uses the default assigner, or `xor-delta/1` against a base when you pass `--base` (see {doc}`delta-checkpoints`). To use a `RoleAssigner`, call `compress_file` or `save_state` from Python.

The command line helps you decide. `jabara bench` runs each candidate codec on every role of a checkpoint and prints one row per candidate and role, so you can compare the codecs for the first moments apart from the second moments:

```console
$ jabara bench checkpoint-1000/optimizer.pt --candidates zstd/1,bytegroup-zstd/1 --repeats 1
... threads, best of 1, 1 warm-up, chunk ... bytes
zstd/1 step: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
zstd/1 adam_m: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
zstd/1 adam_v: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 step: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 adam_m: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 adam_v: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

{doc}`compare-codecs` explains how to read these rows. `jabara ls` on the archive that you wrote shows the codec of every tensor.
