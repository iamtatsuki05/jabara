# Compress the checkpoints of many runs

A seed sweep or a hyperparameter search leaves one folder per run, each with several checkpoint directories. This guide compresses all of them, checks the archives, and measures whether a delta against another run would help. It assumes that you know `jabara compress` and `jabara verify` (see the {doc}`../getting-started/tutorial`).

To compress the checkpoints while the runs train, attach Jabara to each run instead (see {doc}`hugging-face-trainer` and {doc}`pytorch-lightning`).

## Before you start

Start in an empty directory. Save [make_runs.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_runs.py) there. Like the {doc}`../getting-started/tutorial`, it needs the `torch` extra and `safetensors`. It trains two small runs with the seeds 0 and 1, and each run keeps two checkpoints in the layout of a Hugging Face `Trainer`:

```{literalinclude} ../_snippets/make_runs.py
:language: python
```

```console
$ python make_runs.py
```

You now have `runs/seed-0/checkpoint-2`, `runs/seed-0/checkpoint-4`, `runs/seed-1/checkpoint-2`, and `runs/seed-1/checkpoint-4`.

## Compress one checkpoint directory

```console
$ jabara compress runs/seed-0/checkpoint-2
runs/seed-0/checkpoint-2/model.safetensors.jbr: ... -> ... bytes (...% of original)
runs/seed-0/checkpoint-2/optimizer.pt.jbr: ... -> ... bytes (...% of original)
```

`jabara compress` takes one checkpoint directory. It does not look into subdirectories, so `jabara compress runs` prints `jabara: runs: no *.safetensors files or optimizer.pt to compress` and exits with status 1. The same happens for a directory that is already compressed.

## Compress every checkpoint directory

Loop over the checkpoint directories in Python and call `compress_dir` on each:

```{testsetup}
import runpy

from jabara.files import compress_dir

runpy.run_path(f"{SNIPPETS}/make_runs.py")
compress_dir("runs/seed-0/checkpoint-2")
```

```{testcode}
from pathlib import Path

from jabara.files import compress_dir

for checkpoint in sorted(Path("runs").glob("*/checkpoint-*")):
    for info in compress_dir(checkpoint):
        print(info.path)
```

```{testoutput}
runs/seed-0/checkpoint-4/model.safetensors.jbr
runs/seed-0/checkpoint-4/optimizer.pt.jbr
runs/seed-1/checkpoint-2/model.safetensors.jbr
runs/seed-1/checkpoint-2/optimizer.pt.jbr
runs/seed-1/checkpoint-4/model.safetensors.jbr
runs/seed-1/checkpoint-4/optimizer.pt.jbr
```

`runs/seed-0/checkpoint-2` is missing from the output. It has nothing left to compress, so `compress_dir` returns an empty list for it. If the loop stops, run it again: it skips the directories that are done and compresses the rest.

Each call deletes the originals of its directory only after it has written and verified every archive in that directory. If one file fails, every original stays in place, and the call removes the archives that it wrote. To keep the originals, for example until you have copied the archives to other storage and checked the copies, pass `keep=True` and delete the originals yourself afterwards.

## Check the archives

Check one directory from the command line:

```console
$ jabara verify runs/seed-0/checkpoint-2
ok runs/seed-0/checkpoint-2/model.safetensors.jbr
ok runs/seed-0/checkpoint-2/optimizer.pt.jbr
```

Check every archive of every run from Python. `verify` raises an error at the first chunk that does not match its checksum:

```{testcode}
from jabara.container import Archive

archives = sorted(Path("runs").glob("*/checkpoint-*/*.jbr"))
for path in archives:
    with Archive.open(path) as archive:
        archive.verify()
print(len(archives), "archives verified")
```

```{testoutput}
8 archives verified
```

## Measure a delta against another run

A delta archive stores a checkpoint as its difference from a base (see {doc}`delta-checkpoints`). Jabara has not measured how well a checkpoint of one run compresses against a checkpoint of another run. For runs that start from different random weights, there is no reason to expect a gain. Measure it on your own checkpoints before you store anything that way. `jabara bench` reads both directories, compressed or not, and writes no file:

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

Store a delta only for the roles where the `xor-delta/1` row is smaller than the `bytegroup-zstd/1` row. For runs that start from the same pretrained weights, use those weights, compressed, as the base. `jabara compress DIR --base BASE` codes a whole checkpoint directory against an archive or a compressed directory, and every archive written against a base needs that base to be read.

## Resume one of the runs

Run `jabara decompress` on the checkpoint directory to write the original files back, then resume with your framework as usual. With the `Trainer` adapter attached, the `Trainer` resumes from the archives directly (see {doc}`hugging-face-trainer`). The adapter cannot read a delta archive, so restore one first with `jabara decompress FILE --base ARCHIVE`.
