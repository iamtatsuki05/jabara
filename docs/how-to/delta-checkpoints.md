# Store a checkpoint as a difference against a base

This guide shows how to store a checkpoint as the difference from an earlier one, and what happens when the earlier one is missing or is not the one the archive was written against. It assumes that you know `jabara compress` and `jabara decompress` (see the {doc}`../getting-started/tutorial`).

A delta codec codes each chunk of a float tensor against the same chunk of the tensor with the same name in the base checkpoint. The default is `xor-delta/1`, which XORs the bytes of the two chunks and then codes the result with `bytegroup-zstd/1`. The restore is exact. The base is a full archive, never another delta archive.

## Before you start

This guide works on its own, in an empty directory. Save [make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) there, as in the {doc}`../getting-started/tutorial`, and run it. It writes `checkpoint-1000/`, the checkpoint that the examples use, and needs the `torch` extra and `safetensors`, as in the tutorial.

```console
$ python make_checkpoint.py
```

## Make a second checkpoint

Save this script as `make_next_checkpoint.py` (`docs/_snippets/make_next_checkpoint.py` in the clone, or [on GitHub](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_next_checkpoint.py)). It trains three more AdamW steps from `checkpoint-1000` and writes `checkpoint-1100` with the same file names:

```{literalinclude} ../_snippets/make_next_checkpoint.py
:language: python
```

```console
$ python make_next_checkpoint.py
```

## Use the command line

Compress the earlier checkpoint on its own and keep the file. Compress the later one against that archive. Restore it with the same `--base`, then compare the codecs on it:

```console
$ jabara compress checkpoint-1000/model.safetensors --keep
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
$ jabara compress checkpoint-1100/model.safetensors --base checkpoint-1000/model.safetensors.jbr
checkpoint-1100/model.safetensors.jbr: ... -> ... bytes (...% of original)
$ jabara decompress checkpoint-1100/model.safetensors.jbr --base checkpoint-1000/model.safetensors.jbr
checkpoint-1100/model.safetensors
$ jabara bench checkpoint-1100/model.safetensors --base checkpoint-1000/model.safetensors.jbr --repeats 1
... threads, best of 1, 1 warm-up, chunk ... bytes
bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
raw/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
sub-delta/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
xor-delta/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
$ jabara bench checkpoint-1100/ --candidates zstd/1,quant8-linear/1 --repeats 1 --json
{"bench":1,"environment":...,"rows":...}
```

1. The first command writes `checkpoint-1000/model.safetensors.jbr` and keeps `model.safetensors`, because the archive is the base of the next one.
2. The second command writes a delta archive and deletes `checkpoint-1100/model.safetensors` after it has written and verified the archive. `--base` works on one file, not on a directory. The command has no codec option. Float tensors become `xor-delta/1` and the rest become `zstd/1`.
3. `decompress` needs the same base. It writes the original file back and deletes the archive. `verify` needs `--base` too.
4. The first `bench` adds the delta codecs to the candidates, because `--base` is given, and prints a header and one row per candidate and role. The rows in the block are the ones that need no optional package. With the optional `zipnn` package installed, a `zipnn/1` row follows `xor-delta/1`. Without it, `bench` leaves that codec out and prints a `jabara: skipped zipnn/1: ...` line on stderr.
5. The second `bench` reads a directory and names its candidates, so it runs those two codecs and prints the report as one line of JSON with the keys `bench`, `environment`, and `rows`. `...` stands for the parts that differ from run to run. A lossy candidate such as `quant8-linear/1` runs without any opt-in, because `bench` writes no archive.

The base for `bench` can be any path that `bench` reads: an archive, a safetensors file, a torch file, or a directory. To see only the delta codecs, name them. `jabara bench` then prints a header and one row per candidate:

```console
$ jabara bench checkpoint-1100/model.safetensors --base checkpoint-1000/model.safetensors.jbr --candidates xor-delta/1,bytegroup-zstd/1 --repeats 1
... threads, best of 1, 1 warm-up, chunk ... bytes
xor-delta/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

## Use Python

`compress_file` and `decompress_file` take `base` as a path. `save_state` and `load_state` take an open `Archive`. This example stores the optimizer state of the later checkpoint against the earlier one:

```{testsetup}
import runpy

runpy.run_path(f"{SNIPPETS}/make_checkpoint.py")
runpy.run_path(f"{SNIPPETS}/make_next_checkpoint.py")
```

```{testcode}
import torch

from jabara.assign import CodecChoice, UniformAssigner
from jabara.container import Archive
from jabara.torch import load_state, save_state

earlier = torch.load("checkpoint-1000/optimizer.pt", weights_only=True)
later = torch.load("checkpoint-1100/optimizer.pt", weights_only=True)
save_state(earlier, "optimizer-1000.jbr")

delta = UniformAssigner(CodecChoice(codec_id="xor-delta/1", fallback=CodecChoice(codec_id="bytegroup-zstd/1")))
with Archive.open("optimizer-1000.jbr") as base:
    save_state(later, "optimizer-1100.jbr", assign=delta, base=base)
    restored = load_state("optimizer-1100.jbr", base=base)

print(all(
    torch.equal(restored["state"][i][key], later["state"][i][key])
    for i in later["state"]
    for key in later["state"][i]
))
```

```{testoutput}
True
```

Give a delta `CodecChoice` a `fallback` for the tensors that the base cannot supply. Without one, the write raises `MissingBaseError` for such a tensor.

## What the archive records about its base

A delta archive records the base's file name, without its directory, and the CRC-32 of the base's index. The `jabara ls` listing does not show them. Read them from the index:

```{testcode}
with Archive.open("optimizer-1100.jbr") as archive, Archive.open("optimizer-1000.jbr") as base:
    print(archive.index.base.name)
    print(archive.index.base.index_crc == base.index_crc)
```

```{testoutput}
optimizer-1000.jbr
True
```

A reader compares the CRC, not the name, so you can rename or move the base archive. An archive in which no tensor ended up as a delta records no base, and a reader then needs none.

## When the base is missing or different

```{testcode}
from jabara.errors import JabaraError

other = {key: value + 1 for key, value in earlier["state"][0].items()}
save_state(other, "other.jbr")

for base_path in [None, "other.jbr"]:
    base = None if base_path is None else Archive.open(base_path)
    try:
        load_state("optimizer-1100.jbr", base=base)
    except JabaraError as error:
        print(type(error).__name__)
    finally:
        if base is not None:
            base.close()
```

```{testoutput}
MissingBaseError
BaseMismatchError
```

- With no base, reading a delta tensor raises `MissingBaseError`. On the command line, `decompress` and `verify` print `jabara: <archive>: tensor '<name>' is a delta and needs its base archive` and exit with status 1.
- With a base whose index CRC differs from the recorded one, opening the archive raises `BaseMismatchError` with both CRC values. Use the archive that the checkpoint was written against.
- A base that is itself a delta archive raises `BaseMismatchError` when you write, so a chain of deltas is not possible. Every later checkpoint is stored against the same full archive, and a restore needs exactly two files. Keep the base archive for as long as you need the archives that refer to it. Deleting it makes them unreadable.

## Tensors the base does not match

A base tensor is the reference for a tensor when the name, the dtype, and the shape are equal. The role plays no part. A tensor without a reference takes the choice's `fallback`, and the archive records the fallback codec for it:

```{testcode}
earlier = {"a": torch.randn(64), "b": torch.randn(64)}
later = {"a": torch.randn(64), "b": torch.randn(32), "c": torch.randn(64)}
save_state(earlier, "small-1.jbr")
with Archive.open("small-1.jbr") as base:
    save_state(later, "small-2.jbr", assign=delta, base=base)
with Archive.open("small-2.jbr") as archive:
    for stat in archive.stats():
        print(stat.meta.name, stat.codec)
```

```{testoutput}
a xor-delta/1
b bytegroup-zstd/1
c bytegroup-zstd/1
```

`b` changed shape and `c` is new, so both use the fallback. With the command line and no assigner, the fallback is `bytegroup-zstd/1` for float tensors and the other tensors use `zstd/1`. A choice with no `fallback` makes the write raise `MissingBaseError` for such a tensor.

`jabara.bench.compare` counts these tensors in `fallback_tensors`. A delta candidate that finds a reference for none of its tensors raises `MissingBaseError` instead of reporting a row that measures only its fallback. {doc}`compare-codecs` explains how to read the rows.
