# Archive format

An archive is one file, conventionally named `<original name>.jbr`. The writer produces it front to back in one pass, and a reader starts from the end. This page describes versions 1 and 2, which differ only in that a version 2 index lists several base archives in `base`.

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

The index is the JSON form of the pydantic model `jabara.container.ArchiveIndex`, whose JSON schema is in {doc}`schemas`. This archive holds one tensor stored with `raw/1`, so the chunk length equals the raw length:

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
  "writer": "jabara 0.3.0",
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
| `tensors` | One entry per tensor, in the order that the writer received them. |
| `skeleton` | The nested structure of a saved state, as `jabara.skeleton.flatten` returns it, with each tensor replaced by a reference to its name. `save_state` writes one. `null` when the writer was given none. |
| `source` | What the archive restores to. Jabara writes `{"kind": "tensors"}` (plain tensors, no file to restore, and the value when the writer was given none), `{"kind": "safetensors", "header": "<the file's JSON header>"}`, `{"kind": "torch"}` (a state written by `save_state`), and for a file of any other format that format's kind with the keys below. |
| `base` | `null`, unless a tensor uses a delta codec. Then it is `{"name": "<file name of the base archive>", "index_crc": <CRC-32 of the base index>}`, or, when the delta tensors refer to several base archives, a list of two or more such objects. A tensor's reference is in the first archive of the list that holds a tensor of the same name, dtype, and shape. |

For a file of a format other than safetensors, `kind` is the format's kind as {doc}`formats` lists it (`torch-zip`, `npy`, `gguf`, and the others), and `source` has these keys besides it:

| Key | Type | Meaning |
| --- | --- | --- |
| `size` | integer | The size of the file in bytes. |
| `crc32` | integer | The CRC-32 (`zlib.crc32`) of the whole file. |
| `storages` | list of `[offset, length, crc_at]` | One entry per tensor, in the order of the file and of `tensors`: where the tensor's bytes start in the file, how many there are, and the offsets of the 4-byte little-endian fields where the file records a CRC-32 of exactly those bytes, such as a zip member that holds only the tensor. `crc_at` is an empty list when there are none. |
| `members` | list of `[offset, length, crc_at]` | The ranges with a CRC-32 of their own that hold tensors and other bytes, such as the members of an `.npz` zip, in the same form. An empty list when there are none. |
| `remainder` | string | `"(remainder)"`, the name of the last tensor, a `uint8` tensor of every other byte of the file in order. Absent when the file has no other bytes. |

A tensor entry has the fields of `TensorMeta` (`name`, `dtype`, `shape`, `role`) and these:

| Field | Meaning |
| --- | --- |
| `codec` | The codec id. |
| `params` | The full parameters of the codec, defaults included. |
| `lossless` | The `lossless` flag of the codec. |
| `max_abs_err` | For a lossy codec, the largest absolute difference between the input and the decoded values over the tensor, measured by the writer. `null` for a lossless codec. |
| `chunks` | The chunks of the tensor, in order. A zero-byte tensor has none. |

A chunk entry has `offset` and `length`, the position and size of the encoded chunk in the file, `raw_length`, the size of the decoded chunk, and `crc32`, the CRC-32 (`zlib.crc32`) of the bytes that a reader must produce. Those are the original bytes for a lossless codec and the decoded bytes for a lossy one.

## Chunks

- The writer splits the raw bytes of each tensor into chunks of `chunk_size` bytes, rounded down to a whole number of items and never less than one item. The default is 16 MiB (`CHUNK_SIZE`). The largest allowed value is 256 MiB (`MAX_CHUNK_SIZE`).
- Each chunk is coded on its own, so chunks can be coded in parallel on a thread pool of `threads` workers, the chunks of different tensors at the same time. The writer writes the chunks in tensor and chunk order, whatever order they finish in.
- A delta tensor has the same chunk boundaries as its reference in the base, so the reference of chunk *k* is chunk *k* of the base tensor.

## What a reader checks

- Before it reads any chunk, `Archive.open` raises `ArchiveFormatError` for a wrong magic number at either end, an index whose CRC-32 does not match, an unknown `format`, or an index that contradicts itself or the file. The index must have unique tensor names, chunk sizes that are whole numbers of items and add up to the size of each tensor, and chunks that lie between the magic number and the index without overlapping. For a codec that is registered, the codec must accept the tensor's `params`, `lossless` must be the codec's own flag, and `max_abs_err` must be null exactly when the codec is lossless. A codec that is not registered, or whose package is missing, does not stop the archive from opening; reading its tensors raises `UnknownCodecError` or `MissingDependencyError`.
- After decoding a chunk, a reader compares its length and CRC-32 with the index and raises `ChecksumError` on a mismatch.
- A delta archive needs its base. Reading a delta tensor without it raises `MissingBaseError`, and reading it with a base that has no tensor of the same name, dtype, and shape raises `BaseMismatchError`. Opening a delta archive with base archives that lack one with a recorded `index_crc` also raises `BaseMismatchError`, naming it. A delta archive may refer to another delta archive (`jabara compress --recursive --delta previous`), so restoring one needs the archive and every archive behind it, down to a full one. Jabara writes at most 100 archives behind one, 101 in a chain (`jabara.container.MAX_CHAIN`). A longer chain, which earlier versions could write through `write_archive`, still opens and reads through the library while the Python stack allows; beyond that, reading it raises `BaseMismatchError` saying that the chain is too long to read at this depth. The command refuses such a chain, as before. The index has no field for a chain: each archive names only its own base, by file name and index CRC-32, and the format version is unchanged. Jabara 0.1.0 never writes a chain, and given the middle archive of one as the base it raises `MissingBaseError` when it reads a delta tensor.

## How the writer protects the file

- `write_archive` writes to a new temporary file next to the target, named after it with `.<random hex>.tmp` added. The writer creates it so that it cannot replace an existing file. It syncs the file to disk, renames it to the target, and on POSIX syncs the directory. A crash never leaves a partly written archive under the final name. On macOS, `fsync` does not flush the write cache of the drive.
- `write_archive` accepts a lazy iterable of records, such as a generator. It reads the bytes of each record in place, without a copy. With `threads` above 1, it takes the next record while chunks of earlier records are still being coded. The bytes of a record must not change until `write_archive` returns, so a generator must make a new buffer for each record. A generator that refills one buffer goes undetected: the archive then holds wrong bytes, and no error is raised.
- `write_archive` refuses, before it creates the file, a `skeleton` or `source` that it cannot store, such as JSON nested deeper than the reader's parser accepts. The depth depends on the platform where the archive is written: about 200 levels on Linux and macOS, 97 on Windows, where pydantic-core validates fewer levels of the index that `write_archive` builds to check it. Reading goes deeper, so an archive written on Linux or macOS with a deeper `skeleton` opens on Windows too.
- For a lossy tensor, the writer decodes every chunk once, compares it with the input, and records the result in `max_abs_err`. It raises `ValueError` if the error is not finite.

## Split archives

An archive can be laid out as several files, called parts, without changing the archive. Cutting it into parts and joining them again give back the same bytes. The archive's `format` stays 1 or 2, and every archive written before is still read, because a single file is laid out as before. A part file does not start with `MAGIC` but with its own header, so a reader that does not know parts raises `ArchiveFormatError` for the bad magic and never misreads one.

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

All integers are unsigned little-endian. The header is 52 bytes, and the parts' data, laid end to end in order of `number`, is the archive.

- The first part has the path of the archive, and part *n* has that path with `.` and *n* in at least three digits added (`model.safetensors.jbr.002`).
- A cut falls on an offset that is the end of a chunk, the start of the index, or the end of the file (`Archive.boundaries`), so no chunk, index, or trailer is split, and the offsets in the index are those of the whole archive, not of a part. A part holds at least one byte, and an archive has at most 100,000 parts.
- `Archive.open` on the first part checks every part before it reads a chunk: each header's CRC-32, `count`, `total`, and `index crc` agree, `number` is the place of the file, `start` follows the end of the part before, the data adds up to `total`, and each file is `52 + length` bytes. It raises `ArchiveFormatError` otherwise, and again when the index that it reads from the joined bytes does not have the recorded CRC-32. Chunks are then checked as for a single file.
- `jabara.files.split_archive` writes every part under a temporary name and renames the parts after the first, then the first part, so the first part's path holds the whole archive until the set is complete. `join_archive` checks each part's data against its `data crc` while it copies (`Archive.open` does not; chunk CRCs cover a read), writes the whole archive under a temporary name, renames it over the first part, and then deletes the others.
