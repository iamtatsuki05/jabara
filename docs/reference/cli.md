# Command line

The `jabara` command compresses, restores, lists, verifies, and compares checkpoints. `PATH` is a checkpoint file or directory. The command sections below are generated from the argument parser.

## Commands

```{include} ../_generated/cli.md
```

## Files and directories

- `compress` on a file takes `*.safetensors`, `*.pt`, and `*.pth`, and writes `<name>.jbr` next to it. On a directory it takes the regular files named `*.safetensors` or `optimizer.pt`, not recursively, and leaves every other file alone. The files of a sharded model, such as `model-00001-of-00002.safetensors`, get one archive each, and `model.safetensors.index.json` stays. A directory with none of them is an error.
- `decompress` on a file takes `*.jbr` and writes the name without the suffix. It refuses to write over a file that exists. On a directory it restores every `*.jbr` file.
- Before they change anything, `compress` and `decompress` refuse a file that sits next to its own archive (`model.safetensors` beside `model.safetensors.jbr`). Remove one of the two first.
- On a directory, `compress` and `decompress` are all or nothing. They write and verify every output first, then delete the inputs unless you pass `--keep`. If one file fails, they delete the outputs that they wrote, and every input stays in place.
- `ls` and `verify` take an archive or a directory. On a directory they read its `*.jbr` files, and a directory with no archive is an error.
- For `compress`, `decompress`, and `verify`, `--base` names an archive of an earlier checkpoint, or the directory of that checkpoint, for a file and for a directory alike. With a directory, each tensor is coded against the tensor of the same name in any of its archives, and the directory must hold no checkpoint file without its archive. An archive written with `compress --base` needs a `--base` that holds its base archives for `decompress` and `verify`. For `bench`, `--base` is a path of any kind that `bench` reads.
- `export-weights` writes the tensors with the role `weight` to a safetensors file.
  - For an archive of a safetensors file, every tensor has that role, and the output is the original file, byte for byte.
  - For any other archive, the output holds the tensors with the role `weight` and leaves the rest out. An archive made with `save_state` and `WeightsSchema` has only such tensors.
  - `compress` stores a `.pt` or `.pth` file through `save_state` with the optimizer roles, so the tensors of a model `state_dict` get the role `other`. `export-weights` refuses that archive, prints `jabara: model.pt.jbr: no tensors with role 'weight'` and exits with status 1. The same holds for an archive of `optimizer.pt`.
  - `OUT` must not exist.
  - `export-weights` takes no base, so it cannot read a delta archive.
- `bench` reads an archive, a safetensors file, a torch file, or a directory. In a directory it reads the files that `compress` takes and the `*.jbr` files, and prefixes each tensor name with the file name and `/`. An archive counts under the name of the file that it restores, so a compressed and an uncompressed directory give the same tensor names. A directory that holds a file and its archive is an error. `bench` cannot read a delta archive.

## Output

Sizes are tensor bytes, not file sizes: `<raw>` counts the bytes of the tensors, and `<stored>` counts their encoded chunks. The percentage is `100 * stored / raw` with one decimal, or `empty` when `raw` is 0.

- `compress` prints one line per archive: `<path>: <raw> -> <stored> bytes (<p>% of original)`.
- `decompress` prints the path of each restored file.
- `ls` prints one line per archive, `<path>: <n> tensors, <raw> -> <stored> bytes (<p>% of original)`, then one line per tensor with its name, dtype, shape, role, codec, and sizes. `ls --json` prints a JSON list of objects with the keys `path` and `tensors`.
- `verify` prints `ok <path>` for each archive.
- `export-weights` prints nothing.
- `codecs` prints one codec id per line. {doc}`codecs` describes `codecs --long`, `codecs ID`, and `codecs --json`.
- `bench` prints a header line, `<n> threads, best of <repeats>, <w> warm-up, chunk <size> bytes`, then one line per candidate and role: sizes, encode and decode throughput in MB/s (10^6 bytes per second), and `exact` or `NOT EXACT`. Throughput is the raw bytes divided by the smallest of the timed runs. A run times only the codec's encode or decode of the chunks in memory, not file access. `<w>` untimed rounds run first. In every round, each candidate in turn encodes and decodes once, and the candidate order reverses on every other timed round. Right before each timed encode and decode, the pool's threads and the calling thread run a busy loop for 0.1 s, untimed. A lossy row that decoded adds `max_abs_err=<value>`. When a decode failed, the line says `decode failed (<message>)` in place of the decode throughput. When a delta candidate fell back for some tensors, the line ends with `, 1 tensor used the fallback` for one tensor and `, <n> tensors used the fallback` for more. The command exits 0 even with a `NOT EXACT` row. `bench --json` prints the report described in {doc}`schemas`.

## Parsing rules

`jabara` parses and checks the whole argument list before it runs a command, so an argument list that it refuses, or that asks for help, changes no file. The first of these rules that matches decides:

1. `-h`, `-H`, or `--help`, spelled exactly that way and placed anywhere, prints the help of the command named first, or the overview if the first argument is not a command. `-h` prints the short help, and `-H` and `--help` print the full help. It exits 0 and runs nothing. Another spelling, such as `-hx`, `-hh`, or `--help=x`, is a usage error. No other short flag exists.
2. `--` is a usage error wherever it stands.
3. Every other argument that starts with `-` must be a flag of the command. It is never a path or a value. Write a path that starts with `-` as `./-name`. An unknown flag, a misspelled flag, a prefix of a flag (`--kee`), and a flag of another command are usage errors.
4. Every other argument is a string. Nothing is read as a Python literal, so `run#2`, `123`, `a,b`, and `True` are paths. An empty path, such as the one an unset `"$CKPT"` gives, is a usage error. A missing positional argument or a surplus one is a usage error.
5. `--keep` and `--json` are switches. `--keep`, `--keep=true`, and `--keep=false` are accepted, and any other value, such as `--keep=0`, is a usage error. A switch takes no separate value, so in `--keep false` the word `false` is a surplus argument.
6. `--threads` and `--repeats` take a positive integer in ASCII digits, as `--threads 2` or `--threads=2`. `--candidates` takes one codec id, or several separated by commas. A flag given twice takes the last value.

## Help and manual pages

`jabara help COMMAND` prints the same text as `jabara COMMAND --help`. `jabara` with no argument prints the short overview on standard error and exits 2, as a usage error.

The package installs a manual page for `jabara` and for each command, such as `jabara-compress(1)`, under `share/man/man1` of its environment. `man jabara` finds them when the environment's `bin` directory is on `PATH`, as in an activated virtual environment or after `pipx install`. `uv tool install` does not link them. `jabara man COMMAND` shows the same page anywhere. When standard output is not a terminal, it prints the page's roff source.

## Exit status

| Status | When |
| --- | --- |
| 0 | The command succeeded, or help was printed. |
| 1 | The command raised a `JabaraError`, an `OSError`, or a `ValueError`. `jabara` prints one line, `jabara: <message>`, to standard error. |
| 2 | Usage error. `jabara` prints the usage line and one error line to standard error, and runs no command. |

Any other exception is not caught and ends the command with a Python traceback.
