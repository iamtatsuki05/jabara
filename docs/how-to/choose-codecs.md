# Choose codecs per role

An assigner lets you select different codecs for model weights and each type of optimizer state. For each tensor, the assigner inspects its `TensorMeta` (which includes the tensor's role; see {doc}`../explanation/tensor-roles`) and returns a `CodecChoice`. Pass the assigner via `assign=` to `save_state`, `write_archive`, `compress_file`, `compress_dir`, `jabara.hf.attach`, or `JabaraCheckpointIO`. If you omit `assign`, Jabara uses `DefaultAssigner`, which picks `bytegroup-zstd/1` for floating-point dtypes and `zstd/1` for all other dtypes.

## Before you start

Start in an empty directory, save [make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) there, and run it. As in {doc}`../getting-started/tutorial`, this requires the `torch` extra and `safetensors`. Running the script creates `checkpoint-1000/`, which the following examples use.

```console
$ python make_checkpoint.py
```

## Pick codecs with `RoleAssigner`

`RoleAssigner` maps role names to `CodecChoice` objects. Any role absent from the mapping falls back to `default`, which is `DefaultAssigner()` when omitted.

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

In this example, the first and second moments use `zstd/1` at compression level 9. Because `step` is not in the mapping, `DefaultAssigner` assigns those tensors `bytegroup-zstd/1`. `params` holds codec-specific parameters validated by the codec's `Params` model, with omitted fields filled from defaults. The archive stores the codec ID and resolved parameters for each tensor so any reader can reconstruct the exact same codec. See {doc}`../reference/codecs` for all built-in codecs and their parameters.

Specifying an unknown codec raises `UnknownCodecError`, and passing invalid codec parameters raises `pydantic.ValidationError`. Both errors occur when writing the archive rather than when constructing the assigner.

## Other built-in assigners

- `UniformAssigner(choice)` applies a single `CodecChoice` to every floating-point tensor and delegates non-floating-point tensors to `DefaultAssigner`.
- `RoleAssigner(by_role, default=...)` accepts another assigner as `default`. For example, `RoleAssigner({"weight": ...}, default=UniformAssigner(...))` assigns one codec to weights and another codec to all other roles.

A role can be any string. Built-in schemas assign `weight`, `adam_m`, `adam_v`, `adam_vmax`, `momentum`, `muon_momentum`, `step`, and `other`. You can define additional roles in a custom schema (see {doc}`extend`).

## Choose from the command line

`jabara compress` does not have an option to pick a codec per role. It always uses `DefaultAssigner`, or `xor-delta/1` when you pass `--base` (see {doc}`delta-checkpoints`). To use `RoleAssigner`, call `compress_file` or `save_state` from Python.

To benchmark which codec works best for each role, run `jabara bench`. It evaluates each candidate codec on every role in the checkpoint and prints one row per candidate and role, letting you compare first and second moments separately:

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

See {doc}`compare-codecs` for how to interpret the benchmark output. To inspect which codec was used for each tensor in an archive, run `jabara ls`.
