# Command line

The `jabara` command compresses, restores, lists, verifies, splits, joins, and compares checkpoints. `PATH` is a checkpoint file or directory. The command sections below are generated from the argument parser.

## Commands

```{include} ../_generated/cli.md
```

## Files and directories

### Compress a file

On a single file, `compress` accepts these extensions and names:

- safetensors and PyTorch: `*.safetensors`, `*.pt`, `*.pth`, `*.bin`, `*.ckpt`
- NumPy and GGUF: `*.npy`, `*.npz`, `*.gguf`
- HDF5 and Keras: `*.h5`, `*.hdf5`, `*.keras`
- ONNX: `*.onnx`, `*.onnx.data`, `*.onnx_data`
- Other formats: `*.data-?????-of-?????`, `weight.bin`, `*.msgpack`

It writes `<name>.jbr` beside the file. Linked files are refused (see below).

(directory-patterns)=
### Compress a directory

On a directory, `compress` processes regular files matching these names, without recursing, and leaves all other files untouched:

- Safetensors: `*.safetensors`
- PyTorch: `optimizer.pt`, `optimizer.bin`, `pytorch_model*.bin`, `*.ckpt`
- Megatron / DeepSpeed: `mp_rank_*_model_states.pt`, `*_optim_states.pt`, `model_optim_rng.pt`
- TensorFlow: `*.data-?????-of-?????`
- Flax: `flax_model*.msgpack`

See {doc}`formats` for the frameworks that produce these files. When an archive is lossless, `decompress` restores each file byte for byte. Sharded model files such as `model-00001-of-00002.safetensors` each get their own archive, while `model.safetensors.index.json` stays untouched. A directory with none of these files is an error.

### Restore files

On a single file, `decompress` accepts `*.jbr` and writes the file without the `.jbr` suffix. It refuses to overwrite an existing file. On a directory, it restores every non-linked `*.jbr` file.

### Linked files

`compress` and `decompress` leave linked files untouched, meaning symbolic links and files with more than one hard link. Replacing a linked file would leave the data under another name, so it would not free space.

It would also break link-based layouts such as Hugging Face hub snapshots. A symbolic link to another checkpoint file in the same directory also stays untouched. Its target is compressed.

The link then dangles until `decompress` restores the target. `compress` always skips linked files.

Because `decompress --keep` only reads archives and deletes nothing, it restores through a linked archive like any other and copies the archive's permission bits to the restored file.

- In a directory, with `--recursive`, or with `--dry-run`, each linked file prints one line to standard error while other files are processed normally.

  The line is `jabara: <path>: is a symbolic link; left alone` or `jabara: <path>: is one of <n> hard links to its data; left alone`.

- If every checkpoint file in a directory is a link, `compress` prints those lines, then prints `jabara: <dir>: no checkpoint files to compress, only links to them, which compress leaves alone` and exits with status 1.

  With `--recursive`, a parent whose subdirectories hold only linked files prints `jabara: <parent>: no checkpoint directories to compress, only directories of links to checkpoint files, which compress leaves alone`.

  For `decompress`, a directory whose archives are all linked prints `jabara: <dir>: no archives to restore, only links to them, which decompress leaves alone`.

  With `--recursive`, `decompress` omits such checkpoints from both output lines and totals, just as `compress` does.

  A parent with nothing else prints `jabara: <parent>: no checkpoint directories to restore, only directories of linked archives, which decompress leaves alone`.

- Passing a linked file directly to `compress`, or to `decompress` without `--keep`, prints `jabara: <path>: is a symbolic link; compress and decompress leave such a file alone` and exits with status 1.

- A split archive with any linked part, whether the first part or a later one, counts as a linked archive.

  Without `--keep`, `decompress` deletes every part, which would leave the target of a linked part behind.

  Error lines name the first linked part (`jabara: <archive>.002: is a symbolic link; left alone`), and `compress` does not replace such an archive. `verify` and `decompress --keep` read it normally.

- To compress data behind a symbolic link, pass its target path or a copy. For a hard link, only a copy works because every path to the data is a link. `ls`, `verify`, `bench`, `decompress --keep`, and `--base` all read through links.

- A `--base` directory that contains a linked checkpoint file without an archive is refused because `compress` cannot create an archive for it.

  The message is `jabara: <dir>: base directory holds <names> without an archive, and compress leaves a linked file alone; put a copy of its target in its place and compress it first`.

- Because a linked delta archive stays in place, it still needs its base.

  Without `--keep`, `decompress` refuses to delete any archive that a linked delta archive references, in both directory and `--recursive` modes, before restoring anything.

  The message is `jabara: <path>: <archives> are linked delta archives, which decompress leaves alone, written against archives that this would delete; nothing was restored; pass --keep`.

  A symbolic link to that archive is not a copy, since it dangles once the archive is deleted.

### File permissions

On Linux and macOS, an archive inherits the permission bits of the file it replaces, including every part of a split archive. `decompress` copies the archive's permission bits back to the restored file, matching `gzip`.

`export-weights` does the same when restoring a safetensors archive; for any other archive it creates a new file with standard default permissions and refuses an existing `OUT`.

Owner-only checkpoints remain owner-only throughout execution, because temporary files are created with owner-only permissions before receiving the final bits. `split` and `join` preserve the permission bits of the archive they modify.

On filesystems that disallow mode changes, such as FAT or SMB mounts, files silently keep the filesystem's mode.

### A file beside its archive

Before changing any file, `compress`, `decompress`, and directory `bench` refuse a file that sits beside its own archive, such as `model.safetensors` next to `model.safetensors.jbr`.

The message is `jabara: <dir>: holds both <file> and <file>.jbr, which may differ; nothing was changed; to see which to keep, run jabara compress --dry-run --keep <path>, with --base for a delta archive`, where `<path>` is shell-quoted when needed so you can paste the command directly.

If `--base B` was passed, the message ends with `run jabara compress --dry-run --keep --base B <path>` instead. `decompress` applies the same refusal when given a single archive.

Because the file may be a newer save and the archive may be damaged, the message never advises deleting either one.

Run `jabara compress --dry-run --keep <file>` on the file first (adding `--base` for a delta archive). It changes nothing, decodes the archive in memory, and compares it with the file regardless of file type.

If it prints `<file>: skipped, already compressed` and exits 0, the archive reproduces the file exactly and removing the file loses nothing; otherwise the output explains what was found and what to do.

On a directory, the same command checks only the files that `compress` scans in a directory, so it ignores pairs such as `x.npy` beside `x.npy.jbr`.

- Because `compress --keep` leaves each file beside its archive, re-running `compress --keep` refuses only files whose archives do not reproduce them.

  To check, it decodes the archive in memory like `verify` and compares the output size and CRC-32 checksum against the file, never relying on filenames alone.

  The refusal reports which case applies without risking the only valid copy.
  - The archive decodes to different bytes than the file holds.

    This happens when the file changed after compression, such as being truncated or emptied by a crash during a save, while the archive still holds the earlier content.

    The message is `jabara: <dir>: holds both <file> and <file>.jbr, and <file> is not what was compressed: the archive restores <n> bytes with CRC-32 <c>, not the <m> bytes with CRC-32 <d> of the file; the archive still holds what was compressed, so delete neither until you have compared them (copy the archive to an empty directory and run jabara decompress there)`.

    Delete neither until you have compared them.
  - The archive needs a base that is missing or does not match (for example, a non-archive file or a later part of a split archive).

    Pass `--base` for a file or directory, or keep the base checkpoint in the parent directory for `--recursive`.

    The message is `jabara: <dir>: holds both <file> and <file>.jbr, and the archive cannot be checked without its base: <why>; pass --base with the archives it was written against`, or with `--recursive`, `...; compress that checkpoint on its own with --base, or put the checkpoint that holds its base back in the parent`.

    `<why>` is, for example, `base <name> (index crc <c>) is missing or changed`, or `<part> is part <n> of <m> of a split archive, and a split base is given by its first part, the .jbr file`.

    When the first part of that set sits beside it and matches the recorded base, the message names that file instead of `the .jbr file`.
  - A recorded base is an archive, but it is damaged (including a damaged index under `--base` or `--recursive`).

    The message is `jabara: <dir>: holds both <file> and <file>.jbr, and its base is damaged: <why>; the archive cannot be checked until an intact copy of that base is back in its place; delete neither`, where `<why>` is the base's own error such as a checksum mismatch.

    Until the base is intact again, neither copy can be confirmed valid.
  - The archive cannot be restored because it is damaged (`<why>` gives the reader's error), is a link (`the archive is a symbolic link, which decompress leaves alone`), or is lossy.

    Jabara then parses the file as `compress` would and compares it against the archive's index (each chunk's checksum and non-tensor bytes) without decoding the archive.

    `<why>` reports the archive error followed by what was found for the file, across four cases.
    - The file matches what was compressed and is the valid copy. The message is `jabara: <dir>: holds both <file> and <file>.jbr, and the archive does not give that file back: <why>; the file is what was compressed, so remove the archive to compress the file again`.
    - The file does not match what was compressed.

      It either differs from the index (`<file> is not what was compressed: tensor <name> differs` or `it differs outside its tensors`) or cannot be read even though the archive was created from a file of its kind (for example, truncated or emptied by a crash during a save).

      The message is `jabara: <dir>: holds both <file> and <file>.jbr, and neither gives the checkpoint back: <why>; delete neither, and get the checkpoint from another copy`.

      Removing the archive would leave a changed or broken file as the only copy, while the archive may still hold undamaged tensors.
    - The file cannot be compared because the archive index is damaged, the archive is lossy, the file parses into different tensors than the archive records (such as a torch file read without torch), or the archive is not of a matching format (such as an `np.savez_compressed` file that `compress` also refuses, in which case `<why>` quotes the format error).

      The message is `jabara: <dir>: holds both <file> and <file>.jbr, and the archive does not give that file back, nor can the file be compared with what was compressed: <why>; delete neither until you have checked the file another way: removing the archive would leave it as the only copy`.
    - The file cannot be examined because its format requires a package that is not installed, named in `<why>`.

      The message is `jabara: <dir>: holds both <file> and <file>.jbr, and the archive does not give that file back, and the file cannot be examined here: <why>; install that package and run again; delete neither until then`.

- When every file in a directory, or the named file, already has a valid matching archive, `compress --keep` prints `<path>: skipped, already compressed`, changes nothing, and exits with status 0.

  In a directory where only some files have matching archives, only the remaining files are compressed; existing pairs stay untouched even if the run fails.

### Failure recovery

On a directory, `compress` and `decompress` are atomic per directory. They write and verify every output first, then delete the inputs unless `--keep` is passed. If any file fails, they remove the outputs written during the run and leave all inputs intact.

### List and verify

`ls` and `verify` accept an archive or a directory. On a directory they read all `*.jbr` files, and a directory with no archives is an error.

### Base archives

For `compress`, `decompress`, and `verify`, `--base` accepts an archive of an earlier checkpoint or its directory, whether `PATH` is a file or a directory.

When `--base` is a directory, each tensor is coded against the tensor of the same name in any archive in that directory, and the directory must not contain any uncompressed checkpoint file.

Archives created with `compress --base` require a `--base` containing their base archives for `decompress` and `verify`.

Passing a mismatched archive fails with `<archive>: written against base '<name>' (index crc <c>), got '<path>' (index crc <d>)`. For `bench`, `--base` accepts any path type that `bench` can read.

### Split and join

`compress --part-size SIZE` and `compress --parts N` write each archive across multiple part files, while `split` and `join` convert existing archives.

The first part keeps the archive's name (`model.safetensors.jbr`), and subsequent parts sit beside it as `model.safetensors.jbr.002`, `.003`, and so on.

Every command that accepts an archive accepts the first part or its directory and reads all parts as one archive. `decompress` deletes all parts unless `--keep` is passed. See {doc}`../how-to/split-archives` for layout details and examples.

- `SIZE` is a whole number followed by an optional unit.

  `KB`, `MB`, `GB`, and `TB` use powers of 1000; `KiB`, `MiB`, `GiB`, and `TiB` use powers of 1024; `B` or no unit counts bytes. Units are case-insensitive. Each part, including its 52-byte header, is at most `SIZE` bytes.

  `--parts N` creates exactly `N` parts of roughly equal size, where `N` is 2 or more.

- Cuts fall only between chunks, so no chunk is split. Specifying a `SIZE` smaller than the largest chunk or the index, or an `N` greater than the available cut points, fails without changing anything. An archive that already fits within `SIZE` stays a single file.

- `split` and `join` do not re-encode data, and `join` restores the original archive byte for byte.

  Both accept an archive or a directory. On a directory, archives already in the target state print `<path>: skipped, already split` or `<path>: skipped, not split`; passing such a file directly exits with status 1.

  Both commands write all parts to temporary names and rename the first part last, so an archive is never left half-split or half-joined. A failure on a directory leaves earlier archives completed.

- `split` and `join` leave linked archives untouched, just as `compress` skips linked files, because replacing them would break links or leave a duplicate copy of the data.

  On a directory, any linked archive that the command would modify prints one line to standard error naming the archive (for `split`) or its first linked part (for `join`), in the form `jabara: <path>: is a symbolic link; left alone`.

  Other archives are processed normally, and archives already in the target state still print their `skipped` line.

  If every archive is skipped as linked, the command prints `jabara: <dir>: no archives to split, only links to them, which split leaves alone` (or `... to join ..., which join leaves alone`) and exits with status 1.

  Passing a linked archive directly prints `jabara: <path>: is a symbolic link; split and join leave such a file alone`, exits with status 1, and changes nothing. To split or join data behind a link, operate on its target or on a copy.

- Opening a split archive checks every part.

  A missing, misplaced, truncated, oversized, or mismatched part raises `ArchiveFormatError`, printing one `jabara:` line and exiting with status 1 without modifying files. An existing file at a part's path is never overwritten.

- `compress --dry-run` lists the files that would be read. It does not list split parts because part sizes are known only after encoding.

### Export weights

`export-weights` writes tensors with role `weight` to a safetensors file.

- For an archive of a safetensors file, the output matches the original file byte for byte, including tensors kept as raw bytes with role `other` such as FP8.

- For any other archive, the output includes only tensors with role `weight` and omits the rest. Archives created with `save_state` and `WeightsSchema` contain only `weight` tensors.

- Because `compress` assigns optimizer roles to torch files by path, model `state_dict` tensors receive role `other`.

  `export-weights` refuses that archive, prints `jabara: model.pt.jbr: no tensors with role 'weight'`, and exits with status 1. The same applies to `optimizer.pt` archives.

- `OUT` must not already exist.

- `export-weights` does not accept `--base` and cannot read delta archives.

### Compare codecs

`bench` reads an archive, any file that `compress` accepts, or a directory. On a directory it reads all files that `compress` accepts (including linked files) and all `*.jbr` files, prefixing each tensor name with the filename and `/`.

Archives use the name of the file they restore, so compressed and uncompressed directories produce identical tensor names. A directory containing both a file and its archive is an error. `bench` cannot read delta archives.

## A parent directory of checkpoints

`compress`, `decompress`, `verify`, and `ls` accept `--recursive`. `PATH` is then a parent directory, such as the `output_dir` of a Hugging Face `Trainer`, and the command processes its checkpoints in sequence.

### Checkpoint discovery

A checkpoint directory directly contains a regular file that `compress` accepts in a directory, or a `*.jbr` archive.

The command collects immediate subdirectories that qualify, sorted in natural name order (`checkpoint-200` before `checkpoint-1000`), followed by `PATH` itself if it qualifies.

A name such as `best` sorts before `checkpoint-*` and becomes the first checkpoint under `--delta`, so check the order with `--dry-run`. Traversal goes only one level deep and skips hidden directories and symbolic links to directories.

Non-checkpoint files are never touched. `jabara.files.checkpoint_dirs(path)` returns the same list in Python.

Without `--recursive`, passing a `PATH` with no direct checkpoint files is an error. The message lists the checkpoint subdirectories found and suggests `--recursive`.

### Progress and recovery

`compress` and `decompress` process one checkpoint at a time, atomically per checkpoint, and stop at the first failure.

Completed checkpoints stay done so disk space is freed during the run, while the failed checkpoint and all later ones stay unchanged.

The command prints `jabara: <checkpoint>: <error>; stopped there: <k> checkpoints done or skipped before it, this one and <n> after it left as they were` and exits with status 1.

Before modifying anything, the command refuses any checkpoint that holds a file beside its own archive. A checkpoint with nothing to do prints `<dir>: skipped, already compressed` (`already decompressed` for `decompress`) and is not an error.

After a failure, re-run the same command to resume. With `--keep`, a checkpoint counts as already done only if every file has an archive that reproduces it.

Checking this decodes every kept archive and reads every kept original (about the time of `verify`), so re-runs take longer as kept checkpoints accumulate.

### Preview changes

`compress --dry-run` works on any `PATH`, printing the files a real run would process and their sizes on disk without changing anything.

It runs every pre-check that does not require parsing file contents, including filenames, leading bytes for shared extensions, linked files, files beside their own archives, `--base` archive indices, and the first checkpoint's archives under `--delta`.

Because it neither parses formats nor reads tensors, files that fail format checks later are still listed as `would compress` and fail during the actual run (aborting their checkpoint directory).

Examples include truncated files, `np.savez_compressed` files, legacy `torch.save` files, TensorFlow shards missing their index, ONNX data files missing their model, and HDF5 files when h5py is not installed.

The one exception is `--keep`, where `--dry-run` decodes each archive sitting beside its file and reads the file to check whether the pair is already done.

### Delta checkpoints

`compress --recursive --delta first` compresses the first checkpoint in natural order as full archives, or reuses it if it already holds only full archives.

Every other checkpoint, including `PATH` itself, is delta-compressed against that first checkpoint. A first checkpoint containing a delta archive is refused.

`compress --recursive --delta previous` delta-compresses each checkpoint after the first against the immediately preceding checkpoint, forming a chain.

Previously compressed checkpoints stay untouched, so later runs chain new checkpoints onto the last one. Restoring position *k* decodes *k* archives per tensor, and losing any archive in the chain makes every later checkpoint unrestorable.

Use `first` when any checkpoint may be needed at any time, and `previous` when older checkpoints are rarely read and disk space is tight (see the how-to guide for measurements).

`--delta` requires `--recursive` and cannot be combined with `--base`; combining `--recursive` with `--base` is also a usage error.

`decompress --recursive` and `verify --recursive` locate each delta archive's base by its recorded index CRC-32 across the archive's own directory and its subdirectories, sibling directories in the parent, and the parent directory itself.

Hidden directories and symbolic links to directories are excluded. The recorded filename only breaks ties between two archives with the same CRC, so renamed or moved bases are still found.

Between two archives with the same CRC, one whose own bases cannot be found from its location is skipped. A base whose index cannot be opened is reported as `<archive>: base <name> (index crc <c>) is damaged: <reason>`.

`decompress --recursive` restores checkpoints holding delta archives before the checkpoints they depend on, processing chains from last to first. It verifies every base down each chain before restoring anything.

When an archive further back in the chain is missing, the message names both archives as `<archive>: <owner>: base <name> (index crc <c>) is missing or changed`.

Without `--keep`, `decompress` on a checkpoint directory or a single archive refuses to run before modifying anything if any remaining delta archive depends on an archive it would delete.

It searches the same directory and its subdirectories, all sibling directories in the parent (including hidden directories and links), and the parent itself, counting bases whose index cannot be opened.

If a duplicate copy of the base exists elsewhere in that scope, `decompress` allows the deletion only if that copy can be fully restored from the remaining bases, decoding and verifying the entire copy as `verify` does.

A copy that fails verification is appended to the refusal message as `; the copy <copy> does not count, since it does not restore: <reason>`. Decompress dependent checkpoints first, or pass `--keep`.

`decompress --recursive` applies the same check for any delta archive that remains, such as a linked archive or one outside the checkpoints being restored.

A delta archive whose base lies outside the parent stops `decompress --recursive`; restore that checkpoint on its own with `--base`.

### Keep required bases

Do not delete or move a checkpoint in a parent compressed with `--delta` while a later checkpoint remains compressed. `jabara.hf.attach(trainer, delta="first")` writes the `first` layout and preserves the first checkpoint when `Trainer` rotates old ones.

### Comparison limits

`bench` does not accept `--recursive`, because it loads all tensors into memory and a parent directory would multiply memory usage.

## Output

Sizes report tensor bytes rather than file sizes. `<raw>` is the uncompressed tensor byte count, and `<stored>` is the encoded chunk byte count. The percentage is `100 * stored / raw` to one decimal place, or `empty` when `raw` is 0.

`<path>` uses the platform path separator, such as `ckpt/model.safetensors.jbr` on Linux and macOS or `ckpt\model.safetensors.jbr` on Windows. Examples in this documentation use `/`.

- `compress` prints `<path>: <raw> -> <stored> bytes (<p>% of original)` for each archive.

- `decompress` prints the path of each restored file.

- With `--recursive`, `compress` and `decompress` print their normal per-file lines, then `<dir>: <n> archives, <raw> -> <stored> bytes (<p>% of original)` per checkpoint, and finally `total: <k> checkpoints, <s> skipped, <raw> -> <stored> bytes (<p>% of original)`.

  `<k>` is the total number of checkpoints found, and `<s>` is the number skipped. `decompress` reads the sizes from the archives before restoring them.

- `compress --dry-run` prints `<path>: would compress, <n> bytes on disk` per file and ends with `total: <n> files, <size> bytes on disk`.

  With `--recursive`, it also prints `<dir>: <n> files, <size> bytes on disk` per checkpoint (with `, delta against <base>` appended under `--delta`) and ends with `total: <k> checkpoints, <s> skipped, <n> files, <size> bytes on disk`.

- `ls` prints `<path>: <n> tensors, <raw> -> <stored> bytes (<p>% of original)` per archive, followed by one line per tensor showing its name, dtype, shape, role, codec, and sizes.

  `ls --json` prints a JSON array of objects with keys `path` and `tensors`, including under `--recursive`.

- `verify` prints `ok <path>` for each archive.

  `verify --recursive` checks every archive without stopping at the first failure.

  Failed archives print `FAILED <path>: <reason>` (for example, `base <name> (index crc <c>) is missing or changed` or `base <name> (index crc <c>) is damaged: <reason>`), followed by `jabara: <m> of <n> archives failed` and exit status 1.

- `split` prints `<path>: <n> parts` per archive (`1 part` if it fits in one file). `join` prints `<path>: joined <n> parts`.

- `export-weights` prints nothing.

- `codecs` prints one codec ID per line. See {doc}`codecs` for `codecs --long`, `codecs ID`, and `codecs --json`.

- `bench` prints a header line (`<n> threads, best of <repeats>, <w> warm-up, chunk <size> bytes`) followed by one line per candidate and role showing sizes, encode and decode throughput in MB/s (10^6 bytes per second), and `exact` or `NOT EXACT`.
  - Throughput is raw bytes divided by the fastest timed run.

    Each run times only in-memory chunk encoding or decoding, excluding file I/O. `<w>` untimed warm-up rounds run first. In each round, every candidate encodes and decodes once, reversing candidate order on alternating timed rounds.

    Immediately before each timed encode and decode, the thread pool workers and calling thread run an untimed 0.1 s busy loop.
  - Lossy rows that decode successfully append `max_abs_err=<value>`.

    Failed decodes print `decode failed (<message>)` in place of decode throughput. Delta candidates that fall back for some tensors append `, 1 tensor used the fallback` or `, <n> tensors used the fallback`.

    The command still exits 0 even if a row is `NOT EXACT`.
  - Omitted candidates have no table row and print a reason to stderr regardless of Python's warning filters.

    A default codec missing its optional package prints `jabara: skipped <id>: <reason>`.

    A candidate whose codec rejects a tensor's dtype for a role prints `jabara: skipped <candidate> on role <role>: <reason>`, naming the first rejected tensor and appending `(and <n> more tensors)` if more match.

    The command still exits 0 unless no candidate accepts any tensor, in which case it prints `jabara: no candidate takes any tensor: ...` and exits 1.
  - `bench --json` prints the report described in {doc}`schemas`.

## Parsing rules

`jabara` parses and validates the entire argument list before running a command, so a rejected invocation or a help request modifies no files. The first matching rule applies. 1.

   `-h`, `-H`, or `--help`, spelled exactly and placed anywhere, prints help for the first command named, or the overview if the first argument is not a command. `-h` prints short help, while `-H` and `--help` print full help.

   The command exits with status 0 and runs nothing. Any other spelling, such as `-hx`, `-hh`, or `--help=x`, is a usage error.

   No other short flags exist.
2. `--` is a usage error anywhere on the command line.
3.

   Every other argument starting with `-` must be a valid flag of the command and is never treated as a path or value. Write paths starting with `-` as `./-name`.

   Unknown flags, misspelled flags, flag prefixes (`--kee`), and flags from other commands are usage errors. Besides help flags, `jabara` itself accepts only `--version`.

   Running `jabara --version` prints `jabara <version>` (such as `jabara 0.3.2`) and exits with status 0.

   Combining `--version` with any other argument is a usage error, and placing `--version` after a command makes it an unknown flag.
4. Every other argument is treated as a literal string rather than a Python literal, so `run#2`, `123`, `a,b`, and `True` are paths. An empty path, such as from an unset `"$CKPT"`, is a usage error, as are missing or extra positional arguments.
5. `--keep`, `--json`, `--recursive`, and `--dry-run` are switches. `--keep`, `--keep=true`, and `--keep=false` are valid; any other value, such as `--keep=0`, is a usage error. Switches do not take a separate value, so in `--keep false`, `false` is an extra argument.
6.

   `--threads`, `--jobs`, `--repeats`, and `--parts` take a positive integer in ASCII digits, written as `--threads 2` or `--threads=2`. `--part-size` takes digits and a unit, such as `500MiB`.

   `--parts` and `--part-size` cannot be combined, `split` requires one of them, and `--parts` must be 2 or more. `--candidates` takes one or more comma-separated codec IDs. When a flag is repeated, the last value wins.

## Configuration files

`compress`, `decompress`, `ls`, `verify`, `split`, `join`, `export-weights`, `bench`, and `codecs` accept `--config FILE`, a `.json`, `.yaml`, `.yml`, or `.toml` file containing a mapping. See {doc}`../how-to/run-from-a-config-file` for examples of each format.

- Keys match the command's option destinations, using long option names with underscores (`base`, `keep`, `threads`, `candidates`) and positional argument names (`path`, `archive`, `out`), as listed in the generated sections above.

  Options added in later versions automatically become valid keys.

- Precedence is command line, then configuration file, then defaults. Positional arguments on the command line override the corresponding file entries from left to right.

- Value types match the command line, using strings for paths or sizes (`part_size = "2GiB"`), integers for counts, `true` or `false` for switches, and lists of strings for `candidates`.

  Every value runs through its option's validator, so `threads = 0` fails just like `--threads 0`. Unknown keys, wrong value types, `null`, unlisted file extensions, parse errors, and non-mapping top-level values are all usage errors.

  `config` and `show_config` are not valid keys.

- A usage error in a config file prints `jabara: <file>: key '<key>': <reason>` or `jabara: <file>: <reason>` and exits with status 2.

  An unreadable file exits with status 1. Reading a YAML file without PyYAML exits with status 1 and instructs you to install `jabara[yaml]`.

- `--show-config` prints `{"command": ..., "config": ..., "settings": {...}}` as JSON with every key of the command, runs nothing, and exits with status 0.

- YAML is parsed with PyYAML's `safe_load`. TOML is parsed with `tomllib`, or `tomli` on Python 3.10.

## Help and manual pages

`jabara help COMMAND` prints the same text as `jabara COMMAND --help`. Running `jabara` with no arguments prints the short overview to standard error and exits with status 2 as a usage error.

The package installs manual pages for `jabara` and each subcommand (such as `jabara-compress(1)`) under `share/man/man1` in its environment.

`man jabara` finds them when the environment's `bin` directory is on `PATH`, as in an activated virtual environment or after `pipx install`. `uv tool install` does not link them.

`jabara man COMMAND` displays the same page anywhere, printing the roff source when standard output is not a terminal.

## Exit status

| Status | When |
| --- | --- |
| 0 | The command succeeded, or help or the version was printed. |
| 1 | The command raised a `JabaraError`, an `OSError`, or a `ValueError`. `jabara` prints one line, `jabara: <message>`, to standard error. |
| 2 | Usage error. `jabara` prints the usage line and one error line to standard error and runs no command. A bad configuration file prints `jabara: <file>: <message>` with no usage line. |
| 141 | Standard output closed before the command finished, such as when piped into `head`. The command stops immediately and prints nothing more. If the command fails, its own exit status (1 or 2) always overrides 141, so `verify` still exits 1 when it finds damage even if the downstream reader has closed. When started with no standard output (`>&-`), output is discarded and the command's own status is returned. 141 is the standard shell status for SIGPIPE, and `jabara` returns it on all platforms. |

Any other exception is uncaught and terminates the command with a Python traceback.
