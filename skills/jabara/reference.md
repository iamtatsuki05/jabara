# Jabara reference for agents

The full command reference is https://jabara.iamtatsuki05.com/docs/reference/cli.html. This file keeps what an
agent needs to run the command without a terminal and to read its results.

## The command contract

No command prompts or reads standard input, and every command writes to standard output and standard error and returns; only `jabara man` opens `man` as a pager, and only when standard output is a terminal. Start with `jabara help COMMAND`: it prints what the command reads, writes, and prints, with examples. `jabara -h` and `COMMAND -h` print a short form.

| Command | Writes | Deletes | Standard output |
| --- | --- | --- | --- |
| `compress PATH [--keep] [--threads N] [--base BASE] [--recursive] [--dry-run] [--delta MODE] [--part-size SIZE] [--parts N] [--config FILE] [--show-config]` | `<file>.jbr` next to each input, with `<file>.jbr.002`, ... beside it for `--part-size` or `--parts` (nothing with `--dry-run`) | the inputs, after every archive is verified, unless `--keep` | `<archive>: <raw> -> <stored> bytes (<p>% of original)` per archive; `--dry-run`: `<path>: would compress, <n> bytes on disk` per file |
| `decompress PATH [--keep] [--threads N] [--jobs N] [--base BASE] [--recursive] [--config FILE] [--show-config]` | the original file names | the archives, after every file is restored, unless `--keep` | the restored path, one per line |
| `verify PATH [--threads N] [--base BASE] [--recursive] [--config FILE] [--show-config]` | nothing | nothing | `ok <archive>` per archive |
| `ls PATH [--json] [--recursive] [--config FILE] [--show-config]` | nothing | nothing | one summary line per archive, then one line per tensor; `--json`: see below |
| `split PATH [--part-size SIZE] [--parts N] [--config FILE] [--show-config]` | the parts `<archive>.002`, ... beside the archive, and the first part in place of the archive | nothing | `<archive>: <n> parts` per archive |
| `join PATH [--config FILE] [--show-config]` | the whole archive, in place of the first part | the other parts | `<archive>: joined <n> parts` per archive |
| `export-weights ARCHIVE OUT [--config FILE] [--show-config]` | `OUT`, which must not exist | nothing | nothing |
| `bench PATH [--json] [--base BASE] [--repeats N] [--threads N] [--candidates a,b,c] [--config FILE] [--show-config]` | nothing (in memory) | nothing | a header line and one line per codec and role; `--json`: one line |
| `codecs [ID] [--long] [--json] [--config FILE] [--show-config]` | nothing | nothing | one codec id per line; `--long`, `--json`, or an `ID`: what each codec is, its properties, and references |
| `help [COMMAND]` | nothing | nothing | the full help of `jabara` or of `COMMAND` |
| `man [COMMAND]` | nothing | nothing | the manual page as roff source; on a terminal it opens `man` instead, so an agent should use `help` |

- `--config FILE` (every command above except `help` and `man`) reads the options from a `.json`, `.yaml`, `.yml`, or
  `.toml` file whose keys are the long option names with underscores and the positional names (`path`, `archive`, `out`,
  `codec`). The command line wins over the file. `--show-config` prints the settings that would be used, as JSON, and
  runs nothing. A bad file is a usage error: one `jabara: <file>: ...` line and exit status 2. YAML needs PyYAML
  (`pip install 'jabara[yaml]'`).
- `PATH` for `compress` is a checkpoint file of a format that Jabara takes (`*.safetensors`, `*.pt`, `*.pth`, `*.bin`,
  `*.ckpt`, `*.npy`, `*.gguf`, and the others in https://jabara.iamtatsuki05.com/docs/reference/formats.html), or a
  directory (its files named as on that page). For `decompress`, `verify`, and `ls` it is a `.jbr` file or a directory (its `*.jbr` files).
- On a directory, `compress` and `decompress` are all or nothing: when one file fails, the outputs of this call are
  removed and every input stays.
- `compress` and `decompress` refuse a directory where a file sits next to its own archive, except that
  `compress --keep` skips a file whose archive gives it back and refuses any other pair with a line that says what it
  found and what to do (see the recovery steps in `SKILL.md`), and `decompress` and `export-weights` refuse to overwrite a file. A refusal changes nothing.
- `compress` and `decompress` leave a symbolic link or a file with more than one hard link alone, with one
  `jabara: <path>: ...; left alone` line on stderr; a directory of links only exits 1, and a linked file named on its
  own is refused, except by `decompress --keep`. To compress such data, name the file that a symbolic link points to,
  or a copy (for a hard link only a copy works). On Linux and macOS an archive takes the permission bits of the file
  it replaces, and a restored file those of its archive.
- `--recursive` (`compress`, `decompress`, `verify`, `ls`; not `bench`) takes `PATH` as a parent whose immediate
  subdirectories are checkpoint directories, such as a Trainer's `output_dir`; it goes one level down only. Run
  `jabara compress --dry-run --recursive PATH` first: it lists the checkpoints in order and the files that would be
  compressed, and changes nothing. Then run the same command without `--dry-run`. `compress` and `decompress` take one
  checkpoint at a time, each all or nothing, and stop at the first failure; the checkpoints before it stay done, so
  rerun the command (it prints `skipped, already compressed` for them). `verify --recursive` checks every archive and
  prints `FAILED <path>: <reason>` for each one that fails.
- `compress --recursive --delta first` stores the first checkpoint in full and codes the others against it. Do not
  delete or move that first checkpoint afterwards. `--delta previous` codes each checkpoint against the one before it,
  a chain: restoring the checkpoint at position k decodes k archives per tensor, and one lost archive loses every
  checkpoint after it. Do not delete or move any checkpoint of a chain while a later one is compressed.
  `--delta` needs `--recursive` and cannot go with `--base`.
- `decompress` without `--keep` is refused, before it changes anything, when a delta archive that stays (in a sibling
  checkpoint, in the parent, or below) needs an archive it would delete, a damaged one included. Decompress the
  dependants first, or pass `--keep`. A copy of the base lifts the refusal only if the delta archive would read it in
  the base's place, and only once Jabara has decoded all of it.
- A delta archive finds its base by the index CRC-32 it records, in its own directory and the directories around it,
  so a renamed or moved base is still found. `base <name> (index crc <c>) is missing or changed`: no archive there has
  that CRC; put the base back or pass `--base`. `base <name> (index crc <c>) is damaged: <reason>`: the base is there
  but its index does not open. Delete and replace nothing, and ask the user for an intact copy of that base.
- `--base` names an archive of an earlier checkpoint or that checkpoint's directory, for a file and for a directory
  alike. An archive written with `compress --base` needs a `--base` that holds the archives it was written against for
  `decompress` and `verify`.
- Every argument that starts with `-` is a flag. Write a path that starts with `-` as `./-name`. `--` is refused.

Exit status:

| Status | Meaning | Output |
| --- | --- | --- |
| 0 | success, or help printed (`-h` short, `-H` or `--help` full, `jabara help [COMMAND]` full), or the version (`jabara --version`) | results or help on stdout |
| 1 | the command failed or refused: not found, checksum mismatch, missing or wrong base, output exists, file beside its archive, permission denied | one line `jabara: <message>` on stderr, which names the path; stdout is empty, except that `verify` on a directory has printed `ok` for the archives before the one that failed, and `--recursive` has printed the lines of the checkpoints it finished; `compress` and `decompress` with `--recursive` leave the checkpoints before the failed one done |
| 2 | usage error; no command ran | stderr: the usage line and one `jabara: error: ...` line; bare `jabara` prints the short overview and no error line |
| 141 | stdout was closed before the command was done, as by `head`; the command stopped there. A failure exits 1 or 2 instead, never 141 | nothing more, and no message |

Any other exception ends with a Python traceback (for example `ModuleNotFoundError` when torch is missing). An
interrupt (Ctrl-C, SIGINT) removes the temporary files, prints a `KeyboardInterrupt` traceback, and the shell reports
status 130. SIGTERM (a tool timeout, `timeout`, a job scheduler), SIGKILL, and the out-of-memory killer run no
cleanup: they can leave `*.tmp` files and originals beside their archives; see the recovery steps in `SKILL.md`.

`bench` exits 0 even when a row is `NOT EXACT`; read the rows.

## JSON outputs

`jabara ls --json PATH` prints a list with one object per archive:

```json
[{"path": "ckpt/model.safetensors.jbr",
  "tensors": [{"meta": {"name": "0.weight", "dtype": "float32", "shape": [256, 256], "role": "weight"},
               "codec": "bytegroup-zstd/1", "lossless": true, "max_abs_err": null,
               "raw_bytes": 262144, "stored_bytes": 222711}]}]
```

`jabara bench --json PATH` prints one `BenchReport` on one line, `{"bench": 1, "environment": {...}, "rows": [...]}`.
Its schema is https://jabara.iamtatsuki05.com/docs/reference/schemas.html. Each row has `candidate`, `role`,
`raw_bytes`, `stored_bytes`, `lossless`, `bit_exact`, `max_abs_err`, `encode_seconds`, and `decode_seconds`. Without
`--candidates`, the rows cover the lossless codecs that need no base, plus the delta codecs when `--base` is given. A
candidate whose codec does not take the dtype of a tensor has no row for that tensor's role, and stderr has one line
`jabara: skipped <candidate> on role <role>: <reason>`; a default codec whose package is missing has none at all
(`jabara: skipped <id>: <reason>`).

## Codecs

| Codec | Type | Needs a base | Note |
| --- | --- | --- | --- |
| `bytegroup-zstd/1` | lossless | no | default for float tensors |
| `zstd/1` | lossless | no | default for other tensors |
| `raw/1` | lossless | no | stores the bytes as they are |
| `zipnn/1` | lossless | no | needs the `zipnn` package to write and to read |
| `xor-delta/1`, `sub-delta/1` | lossless | yes | difference from the same tensor in an earlier archive |
| `quant8-linear/1`, `quant8-log/1` | lossy | no | only with the user's consent and `allow_lossy=True` |

`jabara codecs` lists every registered id, including `zipnn/1` when its package is missing. Parameters and dtypes:
https://jabara.iamtatsuki05.com/docs/reference/codecs.html.

## What "restored" means

A file restored from a lossless archive is the original, byte for byte, so `cmp` works: a `*.safetensors` file and a
`torch.save` file alike. An archive that Jabara 0.1.0 wrote from a `.pt` file (such as `optimizer.pt`) restores the
same nested state with every tensor bit for bit, but `torch.save` pickles it again, so its bytes differ. For those,
compare tensors, not file hashes:

```python
import torch

a = torch.load("original/optimizer.pt", weights_only=True)
b = torch.load("restored/optimizer.pt", weights_only=True)
torch.testing.assert_close(b, a, rtol=0, atol=0, equal_nan=True)  # nested dicts and lists, dtype and shape included
```

## Split archives

`compress --part-size SIZE` or `--parts N`, and `jabara split`, write an archive as several files: the first keeps
the archive's name (`model.safetensors.jbr`) and the others are beside it (`model.safetensors.jbr.002`, `.003`, ...).
`SIZE` is a whole number and a unit: `KB`, `MB`, `GB`, `TB` count 1000s, `KiB`, `MiB`, `GiB`, `TiB` count 1024s, no unit
counts bytes. Cuts fall between chunks. `ls`, `verify`, `decompress`, `--base`, and `Archive.open` take the first part
(or the directory) and read the set as one archive; `decompress` deletes every part unless `--keep`; `join` gives back
the single file byte for byte. A part that is missing, out of place, truncated, or from another archive makes the
command exit 1 with one line such as `jabara: <dir>/model.safetensors.jbr.002: part 2 of 2 is missing`, and nothing
changes. `split` of a split archive exits 1 with `is already split; join it first`, and `join` of a single file with
`is not split`, when you name the file (on a directory they print `skipped` lines). Like `compress`, `split` and `join` leave a linked archive that they would
change (any linked part, for `join`) alone: one `left alone` line per archive on a directory, exit 1 when every archive
of the directory is such a one, and exit 1 with `split and join leave such a file alone` when named. Copy, move, or delete the set as a whole: the `.jbr` file and every `.jbr.NNN` beside it. A `.jbr.NNN` file
that has no first part beside it is the rest of a set whose first part is gone; keep it and ask the user.

## Delta archives

A delta archive records the file name and the index CRC-32 of each full archive it was written against: one, or
several when `--base` was a directory whose files split the tensors differently (archive format 2, which the v0.1.0 release
cannot read). After `--delta previous` the archive it was written against is a delta archive too. Before you delete or move any `.jbr` file, list which archives depend on which:

```python
from pathlib import Path

from jabara.container import Archive

archives = {}
for p in sorted(Path("runs").rglob("*.jbr")):  # the folder that holds every run that may share bases
    with Archive.open(p) as a:
        archives[p] = (a.index_crc, a.index.base)
by_crc = {crc: p for p, (crc, _) in archives.items()}
for p, (_, base) in archives.items():
    for ref in [] if base is None else base if isinstance(base, list) else [base]:
        print(f"{p} needs {by_crc.get(ref.index_crc, f'a missing base named {ref.name}')}")
```

Keep every archive that this prints after "needs", and every archive those need in turn, down to one that needs
nothing (a chain written with `--delta previous` has one link per checkpoint). `jabara ls --json` also shows a delta archive: its tensors have
the codec `xor-delta/1` or `sub-delta/1`.

## Python API

Import from the modules; `jabara` itself exports only `__version__`.

```python
from jabara.assign import CodecChoice, RoleAssigner
from jabara.files import compress_dir

# zstd level 9 for the Adam moments; every other role keeps the default codec.
assign = RoleAssigner(
    {
        "adam_m": CodecChoice(codec_id="zstd/1", params={"level": 9}),
        "adam_v": CodecChoice(codec_id="zstd/1", params={"level": 9}),
    }
)
# keep=True leaves the originals; delete them after `jabara verify checkpoint-1000` prints ok for every archive.
for info in compress_dir("checkpoint-1000", assign=assign, keep=True):
    print(info.path, info.raw_bytes, info.stored_bytes)
```

Signatures:
`compress_dir(path, *, keep=False, threads=None, assign=None, allow_lossy=False, base=None, part_size=None, parts=None)`
and
`compress_file(path, *, keep=False, threads=None, assign=None, allow_lossy=False, base=None, part_size=None, parts=None)`.

- `jabara.files`: `compress_file`, `compress_dir`, `decompress_file`, `decompress_dir`, `export_weights`. They raise
  instead of printing (`FileNotFoundError`, `FileExistsError`, `ValueError`, or a `jabara.errors.JabaraError`). Unlike
  the command, `compress_file` and `compress_dir` replace an archive that sits next to its original, and
  `export_weights` replaces an existing output, so check for those pairs first.
- `jabara.torch.save_state(state, path)` and `load_state(path)`: a nested PyTorch state in an archive that holds no
  pickle. `load_state` also reads the archive of a torch file, with PyTorch's restricted unpickler,
  `torch.load(weights_only=True)`.
- `jabara.hf.attach(trainer)`: compresses every checkpoint a Hugging Face `Trainer` saves and restores it on resume.
  `jabara.lightning.JabaraCheckpointIO()`: the same for PyTorch Lightning.
- Roles that the built-in schemas produce: `weight`, `adam_m`, `adam_v`, `adam_vmax`, `momentum`, `muon_momentum`,
  `step`, `other`. A role that `RoleAssigner` does not list keeps the default codec.

API reference: https://jabara.iamtatsuki05.com/docs/reference/api.html.
