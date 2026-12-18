# Compress checkpoints in batches

Use `--recursive` to compress every checkpoint in a run, then verify the archives. This guide also shows how to measure whether delta compression against another run saves space.

A seed sweep or hyperparameter search produces one directory per run, with several checkpoint directories inside. Start with the {doc}`../getting-started/tutorial` if you are new to `jabara compress` or `jabara verify`.

If you want to compress checkpoints while training is running, attach Jabara directly to each training script instead (see {doc}`hugging-face-trainer` and {doc}`pytorch-lightning`).

## Before you start

Start in an empty directory and save [make_runs.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_runs.py) there. As in {doc}`../getting-started/tutorial`, this script requires the `torch` extra and `safetensors`. It runs two small training jobs with seeds 0 and 1, each saving two checkpoints in the Hugging Face `Trainer` layout:

```{literalinclude} ../_snippets/make_runs.py
:language: python
```

```console
$ python make_runs.py
```

This creates four checkpoint directories, `runs/seed-0/checkpoint-2`, `runs/seed-0/checkpoint-4`, `runs/seed-1/checkpoint-2`, and `runs/seed-1/checkpoint-4`.

## Compress one checkpoint directory

```console
$ jabara compress runs/seed-0/checkpoint-2
runs/seed-0/checkpoint-2/model.safetensors.jbr: ... -> ... bytes (...% of original)
runs/seed-0/checkpoint-2/optimizer.pt.jbr: ... -> ... bytes (...% of original)
```

Without `--recursive`, `jabara compress` expects a single checkpoint directory. If you pass a run directory such as `runs/seed-0`, it prints `jabara: runs/seed-0: no checkpoint files to compress (...); it holds 2 checkpoint directories (checkpoint-2, checkpoint-4), pass --recursive to take them all` and exits with status 1.

## Compress every checkpoint of a run

`--recursive` compresses checkpoint directories located one level below `PATH`. Because this layout has two levels (`runs/<run>/<checkpoint>`), run the command once per run directory. `runs` itself has no checkpoint directories directly beneath it, so `jabara compress runs --recursive` finds nothing.

```console
$ jabara compress runs/seed-0 --recursive
runs/seed-0/checkpoint-2: skipped, already compressed
runs/seed-0/checkpoint-4/model.safetensors.jbr: ... -> ... bytes (...% of original)
runs/seed-0/checkpoint-4/optimizer.pt.jbr: ... -> ... bytes (...% of original)
runs/seed-0/checkpoint-4: 2 archives, ... -> ... bytes (...% of original)
total: 2 checkpoints, 1 skipped, ... -> ... bytes (...% of original)
$ jabara compress runs/seed-1 --recursive
runs/seed-1/checkpoint-2/model.safetensors.jbr: ... -> ... bytes (...% of original)
runs/seed-1/checkpoint-2/optimizer.pt.jbr: ... -> ... bytes (...% of original)
runs/seed-1/checkpoint-2: 2 archives, ... -> ... bytes (...% of original)
runs/seed-1/checkpoint-4/model.safetensors.jbr: ... -> ... bytes (...% of original)
runs/seed-1/checkpoint-4/optimizer.pt.jbr: ... -> ... bytes (...% of original)
runs/seed-1/checkpoint-4: 2 archives, ... -> ... bytes (...% of original)
total: 2 checkpoints, 0 skipped, ... -> ... bytes (...% of original)
```

`runs/seed-0/checkpoint-2` was compressed in the previous step, so Jabara skips it. If a batch run stops partway through, run the same command again to skip already-compressed checkpoints. On error, the batch stops at the failing checkpoint. Earlier checkpoints remain compressed. Later checkpoints stay untouched. For each checkpoint, Jabara deletes original files only after writing and verifying every archive in that directory.

To keep original files on disk, for example until you copy the archives to remote storage, pass `--keep`. On a rerun with `--keep`, Jabara skips any checkpoint whose original files all match their existing archives. This check restores each kept archive and compares it with the original file. It takes roughly as long as `jabara verify`. Once the archives are safely stored, delete the original files.

Pass `--dry-run` to list the files that would be compressed without changing anything. `--dry-run` checks file names rather than file contents, so an unreadable file still appears in the list and fails its checkpoint during a real run. When combined with `--keep`, `--dry-run` also restores and compares kept archives against their originals, just like a real run.

## Check the archives

```console
$ jabara verify runs/seed-0 --recursive
ok runs/seed-0/checkpoint-2/model.safetensors.jbr
ok runs/seed-0/checkpoint-2/optimizer.pt.jbr
ok runs/seed-0/checkpoint-4/model.safetensors.jbr
ok runs/seed-0/checkpoint-4/optimizer.pt.jbr
$ jabara verify runs/seed-1 --recursive
ok runs/seed-1/checkpoint-2/model.safetensors.jbr
ok runs/seed-1/checkpoint-2/optimizer.pt.jbr
ok runs/seed-1/checkpoint-4/model.safetensors.jbr
ok runs/seed-1/checkpoint-4/optimizer.pt.jbr
```

`verify --recursive` checks every archive in the run instead of stopping at the first error. It prints `FAILED <path>: <reason>` for each failing archive and exits with status 1 if any archive fails.

## Measure a delta against another run

A delta archive stores a checkpoint as the difference from a base archive (see {doc}`delta-checkpoints`). Jabara has not benchmarked cross-run delta compression. Runs started from different random weights are unlikely to compress smaller against each other. Measure on your own checkpoints before storing cross-run deltas. `jabara bench` reads both compressed and uncompressed directories without writing any files:

```console
$ jabara bench runs/seed-1/checkpoint-4 --base runs/seed-0/checkpoint-4 --candidates bytegroup-zstd/1,xor-delta/1 --repeats 1
... threads, best of 1, 1 warm-up, chunk ... bytes
bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 step: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 adam_m: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 adam_v: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
xor-delta/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
xor-delta/1 step: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
xor-delta/1 adam_m: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
xor-delta/1 adam_v: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

Use delta compression only for tensor roles where the `xor-delta/1` row is smaller than the `bytegroup-zstd/1` row. If multiple runs start from the same pretrained weights, compress those pretrained weights and use them as the base. `jabara compress DIR --base BASE` encodes an entire checkpoint directory against a base archive or compressed base directory, and every resulting delta archive requires that base to be read.

## Resume one of the runs

For a framework that reads uncompressed files, restore the checkpoint before resuming. Use `jabara decompress` for one checkpoint or `jabara decompress runs/seed-0 --recursive` for an entire run. Then resume normally. If you use the Hugging Face `Trainer` adapter, it resumes directly from the archives (see {doc}`hugging-face-trainer`). The adapter automatically reads a delta archive when its base checkpoint is a sibling directory; otherwise restore the archive first with `jabara decompress FILE --base ARCHIVE`.
