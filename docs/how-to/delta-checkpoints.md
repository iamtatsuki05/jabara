# Store a checkpoint as a difference against a base

A delta archive stores a checkpoint as the difference from an earlier checkpoint, called its base. This guide assumes familiarity with `jabara compress` and `jabara decompress` (see {doc}`../getting-started/tutorial`).

A delta codec encodes each chunk of a floating-point tensor against the matching chunk of the same-named tensor in the base. The default delta codec, `xor-delta/1`, computes the bitwise XOR of the two chunks and compresses the result with `bytegroup-zstd/1`. Restoration is bit for bit exact. The base can be a full archive, or another delta archive when chaining checkpoints sequentially (see "Code each checkpoint against the one before it" below).

## Before you start

Start in an empty directory, save [make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) there, and run it. As in {doc}`../getting-started/tutorial`, this requires the `torch` extra and `safetensors`. Running the script creates `checkpoint-1000/`, which the following examples use.

```console
$ python make_checkpoint.py
```

## Make a second checkpoint

Save the following script as `make_next_checkpoint.py` (`docs/_snippets/make_next_checkpoint.py` in the clone, or [on GitHub](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_next_checkpoint.py)). It runs three additional AdamW steps from `checkpoint-1000` and writes `checkpoint-1100` with the same file names:

```{literalinclude} ../_snippets/make_next_checkpoint.py
:language: python
```

```console
$ python make_next_checkpoint.py
```

## Use the command line

First compress the earlier checkpoint with `--keep`, then compress the later checkpoint against that archive. Restore it with the same `--base`, and benchmark delta codecs against full codecs:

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

1. The first command keeps `model.safetensors` alongside its archive, which serves as the base for the next command.
2. The second command writes a delta archive, verifies it, and deletes `checkpoint-1100/model.safetensors`. `--base` accepts either an archive or a directory (see the next section). Because the CLI has no codec flag, floating-point tensors use `xor-delta/1` and other tensors use `zstd/1`.
3. Both `decompress` and `verify` require the same base. `decompress` restores the original file and deletes the delta archive.
4. When `--base` is passed, `bench` includes delta codecs in the candidate list. A `zipnn/1` row appears after `xor-delta/1` only when the optional `zipnn` package is installed; otherwise `bench` prints `jabara: skipped zipnn/1: ...` on stderr.
5. The second `bench` reads a directory, evaluates the two named codecs, and prints a single JSON line with the keys `bench`, `environment`, and `rows` (where `...` represents run-dependent values). Lossy candidates such as `quant8-linear/1` need no opt-in because `bench` does not write archives.

For `bench`, `--base` accepts any input that `bench` can read, including an archive, safetensors file, torch file, or directory. To compare a specific subset of codecs, list them with `--candidates`:

```console
$ jabara bench checkpoint-1100/model.safetensors --base checkpoint-1000/model.safetensors.jbr --candidates xor-delta/1,bytegroup-zstd/1 --repeats 1
... threads, best of 1, 1 warm-up, chunk ... bytes
xor-delta/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

## Compress a whole checkpoint directory

Pass the earlier checkpoint directory to `--base` to delta-compress every file in the later checkpoint against it. Every checkpoint file in the base directory must already be compressed. Since `checkpoint-1000/model.safetensors.jbr` already exists from the previous section, compress `optimizer.pt` as well:

```console
$ jabara compress checkpoint-1000/optimizer.pt --keep
checkpoint-1000/optimizer.pt.jbr: ... -> ... bytes (...% of original)
$ jabara compress checkpoint-1100 --base checkpoint-1000
checkpoint-1100/model.safetensors.jbr: ... -> ... bytes (...% of original)
checkpoint-1100/optimizer.pt.jbr: ... -> ... bytes (...% of original)
$ jabara decompress checkpoint-1100 --base checkpoint-1000
checkpoint-1100/model.safetensors
checkpoint-1100/optimizer.pt
```

- Each tensor is encoded against the tensor with the matching name, dtype, and shape in any archive within the base directory. Two checkpoints can therefore split weights across different shard layouts, such as when saved with a different `max_shard_size`.
- Every checkpoint file in the base directory must have an archive. If any file lacks an archive, Jabara refuses the run before writing anything.
- Pass the same base directory to `decompress` and `verify`. Jabara locates each base archive by its index CRC-32. If a base archive is missing, modified, or damaged, the command names it, exits with status 1, and leaves all files untouched.
- You can also pass a base directory when compressing a single file, such as `jabara compress checkpoint-1100/optimizer.pt --base checkpoint-1000`.

## Code a whole run against its first checkpoint

A training run typically stores `checkpoint-1000`, `checkpoint-1100`, and later steps inside one parent directory. Combine `--recursive` with `--delta first` to store the first checkpoint as full archives and every later checkpoint as a delta against it:

```text
$ jabara compress run --recursive --delta first
$ jabara verify run --recursive
$ jabara decompress run --recursive
```

`verify --recursive` and `decompress --recursive` locate base archives by index CRC-32 across sibling checkpoints, the parent directory itself, and subdirectories of the archive's checkpoint, so renamed or moved bases are still found. `decompress --recursive` restores the first checkpoint last. Under `first`, every delta archive references a full archive. Pass `--dry-run` to `compress` to preview the plan. See {doc}`../reference/cli` for checkpoint ordering, failure output lines, and how skipped checkpoints let you re-run interrupted commands.

Keep the first checkpoint for as long as you need the later checkpoints, and do not delete or move it while they remain compressed. Running `decompress` on the first checkpoint alone is refused until dependent checkpoints are restored or you pass `--keep`. In Python, `decompress_file` and `decompress_dir` enforce the same check unless you pass `keep=True`. The Hugging Face adapter supports the same layout and preserves the first checkpoint during `Trainer` rotation (see {doc}`hugging-face-trainer`).

## Code each checkpoint against the one before it

`--delta previous` encodes each checkpoint against the immediately preceding checkpoint, forming a chain where the second is a delta of the first, the third is a delta of the second, and so on. The commands match `first`:

```text
$ jabara compress run --recursive --delta previous
$ jabara verify run --recursive
$ jabara decompress run --recursive
```

If new checkpoints are added to the run later, running `compress --recursive --delta previous` again encodes them against the last compressed checkpoint. The archive format requires no new fields because each archive records only its immediate base, and readers follow the chain using those names and index CRC-32 values. Jabara 0.1.0 never writes chains.

Using a chain introduces the following trade-offs:

- **Longer restore times.** Restoring the checkpoint at position *k* decodes *k* archives per tensor. Running `decompress --recursive` or `verify --recursive` on *n* checkpoints decodes roughly *n*²/2 archives per tensor. Under `first`, restoring any checkpoint decodes only one extra archive per tensor.
- **Higher blast radius.** Losing or corrupting one archive makes every subsequent checkpoint unreadable. Under `first`, only the first checkpoint is a single point of failure.
- **Chain length limit.** An archive can depend on at most 100 preceding archives (`jabara.container.MAX_CHAIN`), allowing at most 101 checkpoints per chain. `compress --delta previous` stops before writing any checkpoint that would exceed this limit, printing a message ending with `keep a long run as several parents`. In Python, `write_archive` and `save_state` raise `BaseMismatchError` before writing an over-limit archive. If an earlier version wrote a longer chain via `write_archive`, the Python library can still open and read it up to the Python recursion stack limit; beyond that depth, `Archive.open` succeeds, but reading raises `BaseMismatchError` stating that the chain is too long to read at this depth. The CLI refuses over-limit chains in all cases.
- **Restricted standalone decompression.** Running `decompress` on a checkpoint that a later checkpoint depends on is refused until later checkpoints are restored or you pass `--keep`. To restore only the last checkpoint, pass the preceding checkpoint as `--base`, and Jabara locates the rest of the chain alongside it, for example `jabara decompress run/checkpoint-3000 --base run/checkpoint-2000`.
- **Broken chain detection.** A missing or altered link halts the command before restoring or deleting anything and names the missing archive. If a link behind the archive's immediate base is missing, the error reads `jabara: <archive>: <owner>: base <name> (index crc <c>) is missing or changed`, where `<owner>` is the archive that references it.

Choose `previous` when weights keep drifting away from the first checkpoint, disk space is tight, and most checkpoints are rarely read. Split long runs across multiple parent directories so chains stay short. Choose `first` when you may need to restore any checkpoint quickly or cannot risk chain failure.

The following illustrative measurements were recorded with Jabara 0.2.1 (not Jabara's official benchmark) on an Apple silicon laptop running Python 3.13 with two threads, eight checkpoints per run, and the default delta codec. Sizes and verify times were measured once, while restore time is the median of three runs with files warm in the OS cache. The two synthetic runs use three 1024 by 1024 matrices drawn from a normal distribution with standard deviation 0.02, adding a normal step with standard deviation 0.0001 per checkpoint in `float32` or `bfloat16`. The third run trains a randomly initialized four-layer GPT-2 (width 192, vocabulary 2048 tokens) on 64 fixed random token sequences using AdamW at learning rate 0.0001, saving `model.safetensors` and `optimizer.pt` every 10 steps. Stored size is archive bytes divided by original file bytes; restore is `jabara decompress` of the last checkpoint, and verify is `jabara verify --recursive` on the whole run.

| Run (files of all eight checkpoints) | Coding | Stored, % of the files | Restore the last checkpoint, s | Verify the whole run, s |
| --- | --- | --- | --- | --- |
| `float32` steps, 101 MB | full | 85.5 | 0.02 | 0.08 |
| | `first` | 69.6 | 0.04 | 0.21 |
| | `previous` | 67.6 | 0.13 | 0.53 |
| `bfloat16` steps, 50 MB | full | 71.1 | 0.02 | 0.06 |
| | `first` | 39.2 | 0.03 | 0.15 |
| | `previous` | 35.3 | 0.10 | 0.40 |
| GPT-2 with optimizer, 210 MB | full | 83.8 | 0.04 | 0.22 |
| | `first` | 82.2 | 0.10 | 0.58 |
| | `previous` | 79.2 | 0.45 | 1.85 |

In every run, `previous` stored less than `first` by 2 percentage points (`float32`), 4 (`bfloat16`), and 3 (GPT-2), while restore time grew with chain length. For the eighth checkpoint, `previous` took 5 to 11 times as long as full coding, compared with 1.5 to 2.5 times for `first`. Because the GPT-2 run changed every weight substantially between saves, deltas saved little; runs with smaller inter-checkpoint updates benefit more. Because savings depend on step size and dtype, measure your own checkpoints with `jabara bench CHECKPOINT --base EARLIER`.

## Use Python

`compress_file`, `decompress_file`, `compress_dir`, and `decompress_dir` accept `base` as an archive path or directory path. `save_state` and `load_state` accept an open `Archive` or a list of open `Archive` objects. The following example stores the later checkpoint's optimizer state against the earlier one:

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

Always provide a `fallback` on a delta `CodecChoice` for tensors that do not match the base (see "Tensors the base does not match" below). Without a fallback, writing an unmatched tensor raises `MissingBaseError`.

## What the archive records about its base

A delta archive records its base's file name (without the directory) and the CRC-32 of the base's index. When tensors reference multiple base archives, the archive records a list of them using archive format 2, which Jabara 0.1.0 refuses with `ArchiveFormatError`. Because `jabara ls` does not display base references, inspect them via `base_refs()`, which always returns a list:

```{testcode}
with Archive.open("optimizer-1100.jbr") as archive, Archive.open("optimizer-1000.jbr") as base:
    (ref,) = archive.index.base_refs()
    print(ref.name)
    print(ref.index_crc == base.index_crc)
```

```{testoutput}
optimizer-1000.jbr
True
```

Readers verify the base by CRC rather than file name, so renaming or moving a base archive does not break it. An archive with no delta-encoded tensors records no base and needs none when opened.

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

- **No base supplied.** Reading a delta tensor without a base raises `MissingBaseError`. On the command line, `decompress` and `verify` print `jabara: <archive>: tensor '<name>' is a delta and needs its base archive` and exit with status 1.
- **Wrong base.** Opening a delta archive with a base whose index CRC does not match raises `BaseMismatchError` showing both CRC values. Supply the exact archive the checkpoint was encoded against.
- **Delta base opened without its own base.** Writing against a delta archive that was opened without its own base (or with any missing ancestor in its chain) raises `BaseMismatchError`, because decoding the base requires its own base. Open it with `Archive.open(delta, base=...)`, or pass a directory so the CLI and `jabara.files` can resolve chain bases from sibling archives. If an ancestor is missing, `BaseMismatchError` names both the archive and its missing base.
- **Overwriting a base in place.** In `write_archive` and `save_state`, writing to the path of the base or any earlier archive in its chain raises `ValueError` and leaves all files unchanged, preventing you from overwriting an archive needed to read the base. When chaining checkpoints, every earlier archive in the chain is an ancestor of the latest archive, so reusing any of those paths raises this error. Use a new file name for each save, or write a full archive without `base` before reusing a name.
- **Overwriting a referenced base via `jabara.files`.** `jabara.files.compress_file` and `compress_dir` enforce the same overwrite refusal (including parts of split archives) and raise `ValueError` before replacing anything. `compress_file` also refuses to overwrite any file needed as a base by a delta archive that could discover it (in the same directory, a subdirectory, the parent directory, or any sibling directory including hidden directories and symlinks). Damaged archives count as dependents too. Overwriting is allowed only if another copy exists in the location that the delta archive would read instead, and only after Jabara decodes and verifies that substitute copy in full. Delta archives stored further away, which could not discover the base automatically, are not checked. `jabara compress` refuses any output path that already exists because both the checkpoint file and its archive would remain on disk.

Keep every base archive for as long as you need the delta archives that reference it. Without the base, those archives cannot be read.

## Tensors the base does not match

A base tensor serves as a reference when its name, dtype, and shape match exactly. Tensor roles are ignored during matching. Any tensor without a matching base tensor uses the `fallback` codec from `CodecChoice`, and the archive records that fallback codec for it:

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

In this example, `b` changed shape and `c` is new, so both use the fallback codec. On the command line, floating-point tensors fall back to `bytegroup-zstd/1` and other tensors use `zstd/1`.

`jabara.bench.compare` reports the count of unmatched tensors in `fallback_tensors`. If a delta candidate finds no matching base tensors at all, benchmarking raises `MissingBaseError` because the result would measure only the fallback codec. See {doc}`compare-codecs` for details on benchmark rows.
