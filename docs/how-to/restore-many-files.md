# Restore many files at once

By default, `jabara decompress` restores archives in a directory one at a time (`--jobs 1`). Passing `--jobs N` restores up to `N` archives concurrently. Parallel restoration speeds up directories with many files, while memory usage grows with `N`. This guide shows how to use `--jobs`, which safety guarantees remain unchanged, how memory and threads scale, and an illustrative timing measurement. It assumes familiarity with `jabara compress` and `jabara decompress` (see {doc}`../getting-started/tutorial`).

## Before you start

Start in an empty directory, save [make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) there, and run it. As in {doc}`../getting-started/tutorial`, this requires the `torch` extra and `safetensors`. Then compress the checkpoint:

```console
$ python make_checkpoint.py
$ jabara compress checkpoint-1000
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
checkpoint-1000/optimizer.pt.jbr: ... -> ... bytes (...% of original)
```

## Restore two archives at once

```console
$ jabara decompress checkpoint-1000 --jobs 2
checkpoint-1000/model.safetensors
checkpoint-1000/optimizer.pt
```

Output lines, restored files, and exit status match `--jobs 1`, and restored paths are still printed in alphabetical order. You can also set `jobs: 2` in a configuration file (see {doc}`run-from-a-config-file`). Passing a value below 1 is a usage error (exit status 2). In Python, use `decompress_dir(path, jobs=2)`, which raises `ValueError` for values below 1. `--jobs` has no effect on a single archive. When combined with `--recursive`, checkpoint directories are still processed one after another, restoring up to `N` archives concurrently inside each directory.

## Guarantees that stay the same

- **Atomic cleanup on failure.** Unless `--keep` is set, Jabara deletes archives only after every file in the directory is restored and verified. If any archive fails, no archives are deleted and all files written during this call are removed. Archives that have not started are skipped, and already-running workers finish before cleanup runs so nothing is written afterward.
- **Deterministic error reporting.** Jabara reports the error from the first failing archive in alphabetical order, matching `--jobs 1`, even if a later archive fails earlier in wall-clock time.
- **Delta archives.** Restoration reads base archives directly rather than restored output files, and archives remain on disk until every file finishes. As a result, archives never wait on each other, and `--delta first` and `--delta previous` work without extra steps. Each part of a split archive counts as one archive toward `N`.

## Memory and thread budget

Each archive being restored concurrently holds only the chunks it is actively decoding (about three 16 MiB chunks per assigned thread), not full tensors. Because `--threads` is divided across the concurrent archives, chunk-buffer memory stays roughly constant as `N` increases. What scales with `N` is the per-archive overhead outside those buffers. In the measurements below, peak memory rose up to three times `--jobs 1` for eight 64 MiB files, while staying flat for two 256 MiB files. Choose `N` based on available memory rather than the file count. Values larger than the number of archives are capped at the archive count.

`--threads` remains the thread budget for the whole command. Each active archive receives `THREADS / N` threads (at least 1), so total decoding threads stay near `THREADS`. If `--jobs` exceeds `--threads`, each archive still receives 1 thread, so `N` threads run concurrently.

## Timing and memory measurement

The following table shows an illustrative measurement on one Linux node using the development version of Jabara 0.3.0 at commit 0568ed4 (this is not Jabara's official benchmark). The environment was Linux x86_64 with an Intel Xeon Gold 6226R, a 16-CPU allocation on a shared node, Python 3.13, and `--threads 8`. Each test directory contained archives created by `jabara compress` from synthetic safetensors files of four equal-sized tensors drawn from a normal distribution with standard deviation 0.02, stored as `float32` or `bfloat16` (the upper 16 bits of the `float32` values). Each cell reports the median of three runs of `jabara decompress DIR --keep --threads 8 --jobs N` in fresh processes, with archives pre-warmed in the OS file cache by an untimed run and restored files deleted between runs. Wall time covers the entire command including Python startup (which imported Jabara over a network file system and was not measured separately). Peak memory is the maximum resident set size reported by `/usr/bin/time -v`.

| Directory | `--jobs` | Time, s | Peak memory, MiB |
| --- | --- | --- | --- |
| 8 files of 64 MiB, `float32` | 1 | 2.32 | 198 |
| | 2 | 1.98 | 362 |
| | 4 | 1.80 | 586 |
| | 8 | 1.79 | 487 |
| 8 files of 64 MiB, `bfloat16` | 1 | 2.44 | 221 |
| | 2 | 1.96 | 417 |
| | 4 | 1.84 | 611 |
| | 8 | 1.72 | 518 |
| 2 files of 256 MiB, `float32` | 1 | 2.01 | 511 |
| | 2 | 1.83 | 493 |
| | 4 | 1.92 | 504 |
| | 8 | 1.87 | 505 |

For eight 64 MiB files, `--jobs 4` saved 0.52 to 0.60 s over `--jobs 1` (about a quarter of total runtime including startup) while using 2.8 to 3.0 times the memory. `--jobs 8` matched or slightly beat `--jobs 4` in speed while using less memory. For two 256 MiB files, `--jobs 2` saved 0.18 s (about 9%) without increasing peak memory, because `--threads` bounded the decoding chunk buffers. With only two files, `--jobs 4` and `--jobs 8` restore two archives at a time just like `--jobs 2`, so the small differences across those three rows are measurement noise. Actual speedups depend on storage speed, codec, and file sizes, so time your own directory with `--jobs 1` and a few higher values before setting `--jobs` in a script.
