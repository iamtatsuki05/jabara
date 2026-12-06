# Split an archive into parts and join it back

A `.jbr` archive is a single file by default. You can split it into multiple files by setting either a maximum size per part or an exact number of parts. Split archives fit file-size limits on storage services, transfer tools, and file systems, and they let you copy large checkpoints in smaller pieces. Splitting does not re-encode any tensors, and joining restores the original archive byte for byte. Use `jabara compress --part-size`, `jabara compress --parts`, `jabara split`, `jabara join`, or the Python functions `jabara.files.split_archive` and `jabara.files.join_archive`.

## Before you start

Start in an empty directory. Save [make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) there and run it. Like the {doc}`../getting-started/tutorial`, this script requires the `torch` extra and `safetensors`, and it writes `checkpoint-1000/` for the examples below.

```console
$ python make_checkpoint.py
```

## Cut while compressing

Pass `compress` either a part count or a maximum byte size per part. Every archive created by that call uses the same split setting. With `--parts 2`, each archive is written as two files.

```console
$ jabara compress checkpoint-1000 --parts 2
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
checkpoint-1000/optimizer.pt.jbr: ... -> ... bytes (...% of original)
$ python -c "import os; print(*sorted(f for f in os.listdir('checkpoint-1000') if '.jbr' in f), sep='\n')"
model.safetensors.jbr
model.safetensors.jbr.002
optimizer.pt.jbr
optimizer.pt.jbr.002
```

The first part keeps the base archive name, `model.safetensors.jbr`. Remaining parts sit beside it with `.002`, `.003`, and so on appended. Any command that accepts an archive takes either the first part or the directory and reads all parts as one archive.

```console
$ jabara verify checkpoint-1000
ok checkpoint-1000/model.safetensors.jbr
ok checkpoint-1000/optimizer.pt.jbr
```

`ls`, `verify`, `decompress`, `--base`, and Python's `Archive.open` all read split archives this way. `decompress` deletes every part of an archive unless you pass `--keep`.

## Join and cut an archive that exists

`jabara join` combines parts back into the single archive file they came from and deletes the extra parts. `jabara split` cuts an existing single-file archive into parts without re-encoding it. Both commands accept an archive path or a directory. On a directory, they skip archives that are already in the target state (`skipped, already split` or `skipped, not split`).

```console
$ jabara join checkpoint-1000
checkpoint-1000/model.safetensors.jbr: joined 2 parts
checkpoint-1000/optimizer.pt.jbr: joined 2 parts
$ jabara split checkpoint-1000/model.safetensors.jbr --part-size 300KB
checkpoint-1000/model.safetensors.jbr: 2 parts
$ jabara join checkpoint-1000/model.safetensors.jbr
checkpoint-1000/model.safetensors.jbr: joined 2 parts
```

When you name a single file directly, splitting an already-split archive or joining a single-file archive fails with an error so a typo does not pass silently. To change part sizes, join the archive first and split it again.

Like `compress`, `split` and `join` do not modify linked archives. This includes symbolic links, such as files inside a Hugging Face hub snapshot, and files with more than one hard link. Splitting or joining a linked file would replace the link with a new file while leaving the old data under the other name.

On a directory, `split` and `join` print one `jabara: <path>: ...; left alone` line for each linked archive. For `join`, a split archive with any linked part is treated the same way, and the line names the first linked part. Archives already in the target state still print their `skipped` line. If every archive in the directory is left alone as linked, the command exits with status 1. When you name a linked archive directly, the command exits with an error and changes nothing. Split or join the link target or a copy instead.

## How the size is written

`--part-size` takes a whole number and a unit, following Hugging Face's `max_shard_size` syntax. The unit determines the base.

- `KB`, `MB`, `GB`, and `TB` use powers of 1000. For example, `2GB` is 2,000,000,000 bytes.
- `KiB`, `MiB`, `GiB`, and `TiB` use powers of 1024. For example, `500MiB` is 524,288,000 bytes, and the 16 MiB chunk size uses this unit.
- No unit, or `B`, counts bytes. Units are case-insensitive. `2G`, `1.5GB`, and `0` are rejected as errors.

The limit applies to the full file size of each part, including its 52-byte header. A `--part-size 2GB` part is therefore at most 2,000,000,000 bytes total. `--parts N` creates exactly N parts of roughly equal size, where N is 2 or more.

## Where the cuts are

Cuts always fall between chunks and never inside one. Every chunk stays intact in a single part with its CRC-32 checksum preserved. The archive index and trailer sit in the last part. Two constraints follow from this layout:

- A part cannot be smaller than any chunk or the index it holds. If you request a size below the largest chunk or the index, Jabara refuses with a message naming the size that did not fit, such as `jabara: a chunk (or the index) of 7103 bytes cannot be cut, and it does not fit in a part of 3000 bytes ...`. With the default 16 MiB uncompressed chunk size, a part size of 64 MiB or more always fits.
- `--parts N` requires at least N-1 cut points. Because any tensor smaller than 16 MiB is a single chunk, an archive with only a few small tensors has few cut points, and requesting more parts than available cut points is refused.

If an archive already fits within `--part-size`, it stays a single file. Neither `compress` nor `split` creates a one-part split archive.

## Damaged and missing parts

Opening a split archive checks every part against the others before reading any chunk. If a part is missing, out of place, shorter or longer than its header states, or taken from a different archive, Jabara raises `ArchiveFormatError` and the CLI prints one `jabara:` line naming the file.

```text
jabara: checkpoint-1000/model.safetensors.jbr.002: part 2 of 3 is missing
```

Corruption inside a part is detected the same way as in a single-file archive. The part header, index, and every chunk carry a CRC-32, and `jabara verify` decodes every chunk to check them. While copying, `join` checks each part's data against its header CRC-32 without decoding, so it stops on any altered byte inside a part (including in delta archives) and leaves the files unchanged on error. `join` writes the combined archive to a temporary file, renames it over the first part, and deletes the remaining parts only afterward. A crash therefore leaves either the original parts or the complete joined archive.

## Time, errors, and disk space

`compress` encodes the entire archive before cutting it because cut points are only known after encoding. If `--part-size` is too small or `--parts` exceeds the available cut points, Jabara reports the error after encoding and leaves the source file untouched. At peak usage, `compress` with parts and `split` hold both the full archive and its parts at the same time, and `join` holds both the parts and the joined file. Plan for roughly twice the archive size in free disk space.

`split` and `compress` move new parts into place by renaming them, placing the first part last (a single-file archive counts as a first part). When `compress` replaces an existing split archive, it moves the old parts aside first. If a step fails or you press Ctrl-C, Jabara checks which first part is on disk. If the new first part is in place, the new archive is complete and Jabara deletes the old parts. Otherwise, Jabara restores the old parts and deletes the new ones so you can rerun the command.

If the process is killed, power fails during those renames, or a second error or Ctrl-C interrupts cleanup, cleanup may stop halfway and leave `.tmp` files behind. After an interrupted `split`, the original archive stays intact with some new parts beside it, and the next `split` or `compress` stops at the first leftover until you delete those files. After an interrupted `compress`, old parts may remain beside the archive as `<part>.old.<hex>.tmp`. Run `jabara verify` on the archive to recover. If verification passes, the new archive completed before the kill and you can delete the `.old.` files. If it fails, rename each `.old.` file back to `<part>` to restore the old archive; the original source file also remains in place. On file systems that report an inode number of 0, Jabara cannot tell which first part is on disk, so a failure or Ctrl-C leaves the files in the same state as a killed process.

On Windows, an open file cannot be replaced. While another program or an open `Archive` object in your Python code holds the archive or any part open, `split` and `compress` with parts fail with a permission error such as `jabara: [WinError 5] Access is denied: ...`, leaving the archive unchanged. Close the file and run the command again. Because `join` deletes the remaining parts after moving the joined file into place, any part still open stays behind, and the next `split` stops at it until you delete it. Windows also cannot sync directories to disk, so after a power loss immediately following the command, whether the old or new archive survives depends on the file system.

## Delta archives

A split archive can serve as a base, and a delta archive can be split. Because a delta archive identifies its base by file name and the CRC-32 of the base's index, splitting changes neither, and `--base` accepts the first part or a directory as usual. Base protections apply unchanged. `compress` refuses to replace an archive referenced by a delta archive, and `decompress` refuses to delete one (see {doc}`delta-checkpoints`).

## Use it from Python

`compress_file` and `compress_dir` accept `part_size` (an integer or a string such as `"2GiB"`) and `parts`. `split_archive` and `join_archive` operate on an existing archive.

```{testsetup}
import runpy

runpy.run_path(f"{SNIPPETS}/make_checkpoint.py")
```

```{testcode}
from pathlib import Path

from jabara.files import compress_file, join_archive, split_archive

compress_file("checkpoint-1000/model.safetensors", keep=True)
archive = Path("checkpoint-1000/model.safetensors.jbr")
whole = archive.read_bytes()

made = split_archive(archive, parts=2)
print([p.name for p in made])
print(join_archive(archive) == archive, archive.read_bytes() == whole)
```

```{testoutput}
['model.safetensors.jbr', 'model.safetensors.jbr.002']
True True
```

`split_archive` returns the paths of all parts, starting with the archive itself, or `[archive]` if the archive already fits in one part. Pass either `part_size` or `parts`, not both. Size strings are parsed by `jabara.parts.parse_size`.

## Set it in a config file

`part_size` and `parts` work as keys under the `compress` and `split` options just like any other option (see {doc}`run-from-a-config-file`). Write the size as a string, such as `part_size = "2GiB"`.
