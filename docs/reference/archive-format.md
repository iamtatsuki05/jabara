# Archive format

An archive is a single file, conventionally named `<original name>.jbr`. The writer produces it front to back in one pass. A reader starts from the end. This page documents archive format versions 1 and 2. Version 2 differs only by allowing a list of multiple base archives in `base`.

## Layout

```text
offset 0      MAGIC      8 bytes   b"JABARA\x00\x01"
              chunks     ...       encoded chunks, back to back
              index      N bytes   UTF-8 JSON
              N          8 bytes   unsigned little-endian
              crc        4 bytes   CRC-32 of the index bytes, unsigned little-endian
end           MAGIC_END  8 bytes   b"\x01\x00ARABAJ"
```

## Index

The index is the JSON representation of the pydantic model `jabara.container.ArchiveIndex`. Its JSON schema is in {doc}`schemas`. The archive below holds one tensor stored with `raw/1`, so the encoded chunk length equals the raw length:

```{testcode}
import numpy as np
from jabara.assign import CodecChoice, UniformAssigner
from jabara.container import Archive, write_archive
from jabara.types import TensorMeta, TensorRecord

meta = TensorMeta(name="w", dtype="float32", shape=(2, 2), role="weight")
record = TensorRecord(meta, np.arange(4, dtype="<f4"))
write_archive("w.jbr", [record], assign=UniformAssigner(CodecChoice(codec_id="raw/1")))
with Archive.open("w.jbr") as archive:
    print(archive.index.model_dump_json(indent=2))
```

```{testoutput}
{
  "format": 1,
  "writer": "jabara 0.3.3",
  "tensors": [
    {
      "name": "w",
      "dtype": "float32",
      "shape": [
        2,
        2
      ],
      "role": "weight",
      "codec": "raw/1",
      "params": {},
      "lossless": true,
      "max_abs_err": null,
      "chunks": [
        {
          "offset": 8,
          "length": 16,
          "raw_length": 16,
          "crc32": 627055499
        }
      ]
    }
  ],
  "skeleton": null,
  "source": {
    "kind": "tensors"
  },
  "base": null
}
```

| Field | Meaning |
| --- | --- |
| `format` | `1`, or `2` when `base` is a list. Jabara 0.1.0 reads only `1`. |
| `writer` | `jabara <version>` of the writer. |
| `tensors` | One entry per tensor, in the order the writer received them. |
| `skeleton` | The nested structure of a saved state returned by `jabara.skeleton.flatten`, with each tensor replaced by a reference to its name. `save_state` writes this field; otherwise it is `null`. |
| `source` | Describes what the archive restores to. Plain tensors with no backing file use `{"kind": "tensors"}`, which is also the default. Safetensors files use `{"kind": "safetensors", "header": "<the file's JSON header>"}`. States written by `save_state` use `{"kind": "torch"}`. Any other file format uses that format's kind with the keys in the table below. |
| `base` | `null` unless a tensor uses a delta codec. For a single base archive, it is `{"name": "<file name of the base archive>", "index_crc": <CRC-32 of the base index>}`. When delta tensors refer to multiple base archives, it is a list of two or more such objects. Each tensor's reference comes from the first archive in the list holding a tensor with the same name, dtype, and shape. |

For file formats other than safetensors, `kind` is the format's kind listed in {doc}`formats` (`torch-zip`, `npy`, `gguf`, and the others), and `source` includes these additional keys:

| Key | Type | Meaning |
| --- | --- | --- |
| `size` | integer | The size of the file in bytes. |
| `crc32` | integer | The CRC-32 (`zlib.crc32`) of the whole file. |
| `storages` | list of `[offset, length, crc_at]` | One entry per tensor, ordered to match the file and `tensors`. Gives the byte offset and length of the tensor in the file, plus the offsets of any 4-byte little-endian fields recording a CRC-32 covering only those bytes (such as a zip member containing only that tensor). `crc_at` is an empty list when none exist. |
| `members` | list of `[offset, length, crc_at]` | Byte ranges that have their own CRC-32 and contain both tensors and other bytes, such as `.npz` zip members, in the same format. Empty list when none exist. |
| `remainder` | string | `"(remainder)"`, the name of the final `uint8` tensor containing all remaining bytes of the file in order. Omitted when no other bytes exist. |

Each tensor entry includes the fields of `TensorMeta` (`name`, `dtype`, `shape`, `role`) plus these fields:

| Field | Meaning |
| --- | --- |
| `codec` | The codec ID. |
| `params` | The full parameters of the codec, including defaults. |
| `lossless` | The `lossless` flag of the codec. |
| `max_abs_err` | For a lossy codec, the maximum absolute difference between input and decoded values across the tensor, measured by the writer. `null` for a lossless codec. |
| `chunks` | The chunks of the tensor, in order. A zero-byte tensor has an empty list. |

Each chunk entry has `offset` and `length` (position and byte size of the encoded chunk in the file), `raw_length` (byte size of the decoded chunk), and `crc32` (`zlib.crc32` of the bytes a reader must produce). Those bytes are the original bytes for a lossless codec and the decoded bytes for a lossy codec.

## Chunks

- The writer splits each tensor's raw bytes into chunks of `chunk_size` bytes, rounded down to a whole number of items and never smaller than one item. The default is 16 MiB (`CHUNK_SIZE`), and the maximum allowed value is 256 MiB (`MAX_CHUNK_SIZE`).
- Each chunk is encoded independently, so chunks from the same or different tensors can be encoded in parallel on a thread pool of `threads` workers. The writer outputs chunks in tensor and chunk order regardless of completion order.
- A delta tensor uses the same chunk boundaries as its reference in the base archive. Chunk *k* always references chunk *k* of the base tensor.

## What a reader checks

### Index validation

Before reading any chunk, `Archive.open` raises `ArchiveFormatError` if either magic number is wrong, the index CRC-32 does not match, `format` is unknown, or the index contradicts itself or the file.

The index must satisfy all of the following conditions: unique tensor names, chunk sizes that are whole numbers of items summing to each tensor's byte size, and non-overlapping chunks lying between the leading magic number and the index.

For registered codecs, the codec must accept the tensor's `params`, `lossless` must match the codec's flag, and `max_abs_err` must be null if and only if the codec is lossless.

An unregistered codec or a missing optional dependency does not prevent opening the archive; reading those tensors later raises `UnknownCodecError` or `MissingDependencyError`.

### Chunk checks

After decoding each chunk, the reader compares its length and CRC-32 against the index and raises `ChecksumError` on a mismatch.

### Base checks

A delta archive requires its base. Reading a delta tensor without its base raises `MissingBaseError`. Reading it with a base that lacks a tensor of the same name, dtype, and shape raises `BaseMismatchError`. Opening a delta archive when the supplied bases do not include a recorded `index_crc` also raises `BaseMismatchError`, naming the missing base.

### Delta chains

A delta archive can reference another delta archive, as produced by `jabara compress --recursive --delta previous`. Restoring it requires every archive in the chain back to a full archive. Jabara writes at most 100 archives behind a delta, or 101 archives in a chain (`jabara.container.MAX_CHAIN`).

Longer chains written by earlier versions through `write_archive` can still be opened and read through the library up to the Python recursion limit; beyond that depth, reading raises `BaseMismatchError`.

The CLI refuses chains exceeding the limit. The index has no chain field, and the format version is unchanged. Each archive records only its immediate base by filename and index CRC-32. Jabara 0.1.0 never writes chains, and passing a middle archive of a chain as a base to it raises `MissingBaseError` when reading a delta tensor.

## How the writer protects the file

### Atomic writes

`write_archive` writes to a new temporary file next to the target, named after the target with `.<random hex>.tmp` appended, created so it cannot overwrite an existing file. It syncs the file to disk, renames it to the target, and syncs the directory on POSIX systems. A crash never leaves a partially written archive at the target path. On macOS, `fsync` does not flush the drive's write cache.

### Record buffers

`write_archive` accepts a lazy iterable of records, such as a generator, and reads each record's bytes in place without copying. When `threads` is greater than 1, it pulls the next record while chunks of earlier records are still being encoded.

Each record's bytes must remain unchanged until `write_archive` returns, so a generator must allocate a fresh buffer per record. Reusing and refilling a single buffer goes undetected and silently writes corrupted bytes without raising an error.

### Index nesting

Before creating the file, `write_archive` rejects any `skeleton` or `source` that cannot be stored, such as JSON nested deeper than the reader's parser accepts. The nesting limit depends on the writing platform. It is about 200 levels on Linux and macOS, and 97 levels on Windows, where pydantic-core validates fewer levels during the index check in `write_archive`. Reading supports deeper nesting, so an archive written on Linux or macOS with a deeper `skeleton` still opens on Windows.

### Lossy error measurement

For a lossy tensor, the writer decodes every chunk once, compares it with the input, and records the result in `max_abs_err`. It raises `ValueError` if the error is not finite.

## Split archives

An archive can be split into multiple files, called parts, without changing its contents. Splitting and rejoining reproduces the exact original bytes. The archive's `format` remains 1 or 2, and single-file archives keep the same layout as before. Each part file begins with its own header instead of `MAGIC`, so a reader that does not support split archives raises `ArchiveFormatError` for the bad magic number and never misreads a part.

```text
part file     PART_MAGIC  8 bytes   b"JABARAP\x01"
              number      4 bytes   this part, from 1
              count       4 bytes   how many parts the archive has
              total       8 bytes   the size of the whole archive
              index crc   4 bytes   CRC-32 of the archive's index, the one a delta archive records
              start       8 bytes   where this part's bytes begin in the whole archive
              length      8 bytes   how many bytes this part holds
              data crc    4 bytes   CRC-32 of this part's data
              header crc  4 bytes   CRC-32 of the 48 bytes above
              data        length    bytes start to start + length of the whole archive
```

All integers are unsigned little-endian. The header is 52 bytes, and concatenating the parts' data in order of `number` reconstructs the archive.

- The first part keeps the archive's path. Part *n* appends `.` and *n* formatted to at least three digits, such as `model.safetensors.jbr.002`.
- Cuts fall only on chunk boundaries, the start of the index, or the end of the file (`Archive.boundaries`). No chunk, index, or trailer is split, and offsets in the index remain offsets within the whole archive. Each part holds at least one byte, and an archive has at most 100,000 parts.
- Calling `Archive.open` on the first part validates every part before reading any chunk. It verifies that each header's CRC-32 is valid, that `count`, `total`, and `index crc` agree across parts, that `number` matches the file's position, that each `start` follows the previous part's end, that the part lengths sum to `total`, and that each file is `52 + length` bytes. Any mismatch raises `ArchiveFormatError`, as does an index whose CRC-32 does not match the recorded value. Chunks are then checked as for a single file.
- `jabara.files.split_archive` writes every part to a temporary file, renames parts 2 and onward first, and renames the first part last. The first part's path therefore retains the complete original archive until the full split set is ready. `join_archive` verifies each part's `data crc` while copying, writes the combined archive to a temporary file, renames it over the first part, and deletes the remaining parts. `Archive.open` skips `data crc` because chunk CRCs already verify reads.
