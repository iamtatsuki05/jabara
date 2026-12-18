# Jabara and general-purpose archivers

`tar` and `zip` pack a checkpoint directory into one file. `zip`, `gzip`, and `zstd` compress files as byte streams. Jabara reads the tensors inside those files and encodes each tensor with a codec chosen for its role and dtype. The table compares both approaches on a checkpoint containing `model.safetensors` and `optimizer.pt`.

| Property | `tar`, `zip`, `gzip`, `zstd` | Jabara |
| --- | --- | --- |
| Unit of work | The bytes of each file | Tensors, each with a name, dtype, shape, and role |
| What the compressor sees | One byte stream per file or per archive | One tensor at a time, allowing float byte-grouping, per-tensor deltas against an earlier checkpoint, or quantization |
| Integrity check | `gzip` stores a CRC-32 of the data, and `zip` stores a CRC-32 of each file. A `zstd` frame can carry a checksum, which the `zstd` command adds by default. `tar` checks only each header, not the data. | A CRC-32 for every chunk, checked on every read, plus a CRC-32 for the index. `jabara compress` verifies each archive before deleting the original. |
| Reading one item | `zip` lists files in a central directory so you can extract one file. `tar` has no index. | The index at the end of the archive lists every tensor, and `Archive.read` returns one tensor by name. |
| Delta against an earlier checkpoint | `zstd --patch-from` compresses one file against a reference file at the byte level | Encodes each tensor against the tensor of the same name in a base archive. The archive records its base, and readers reject any different base. |
| Lossy compression | None | Opt-in via `allow_lossy=True`. The archive records the maximum absolute error for each tensor. |
| Use from training code | A wrapper script around the tool, plus an unpack step before resuming | The `Trainer` adapter, the Lightning plugin, or `save_state` and `load_state`. Resuming reads the archives directly. |
| Comparing methods | Run each tool separately | `jabara bench` runs codecs on the same tensors with the same chunking and thread count |

## Sizes

We compared sizes on the 12 checkpoints from four fine-tuning runs described in {doc}`use-cases`. Piping `tar` into `zstd -3` compressed the two checkpoint files to 92.3% of their original bytes. At the same compression level, Jabara compressed the tensor bytes to 92.1% with `zstd/1`, 84.1% with `bytegroup-zstd/1`, and 82.9% with `zipnn/1`. The denominators differ.

The `tar` and `zstd -3` ratio divides by the full file sizes, which include file headers and pickle metadata in `optimizer.pt`. The Jabara ratios divide only by the raw tensor bytes. `zip` and `gzip` were not measured.

## Where the general-purpose tools are the better choice

- None of them requires a Python package, and `tar` and `gzip` ship with most Unix-like systems. Jabara requires Python 3.10 or newer and its dependencies.
- They handle any file. `jabara compress` supports only the formats in {doc}`../reference/formats`, and inside a directory it compresses only the file names listed there. Other files in a checkpoint directory, such as `trainer_state.json`, stay untouched, so Jabara is not a general backup tool.
- Their formats have long-standing published specifications, including RFC 1952 for `gzip`, RFC 8878 for Zstandard, and PKWARE's APPNOTE for `zip`. Jabara's archive format has versions 1 and 2 (see {doc}`../reference/archive-format`).
- They run outside the training loop. Compressing with Jabara inside the training loop makes each save slower than a plain save (see {doc}`use-cases`), and frameworks cannot memory-map a Jabara archive.

To send a whole checkpoint directory as a single file, run `tar` on the directory after Jabara has compressed it. To fit a file-size limit, `jabara compress --part-size 2GB` splits each archive into parts, and `jabara join` reassembles the archive byte for byte (see {doc}`../how-to/split-archives`).
