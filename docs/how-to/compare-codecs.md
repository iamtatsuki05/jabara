# Compare codecs on your own checkpoint

This guide shows how to run codecs on your own tensors with `jabara bench` and `jabara.bench.compare`, and how to read the report. The examples use a small checkpoint that a script writes.

A comparison runs every candidate codec on the same tensors, with the same chunking and the same thread pool, in memory. It writes no archive and no file. A report has one row for each candidate and role.

## Before you start

This guide works on its own, in an empty directory. Save [make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) there, as in the {doc}`../getting-started/tutorial`, and run it. It writes `checkpoint-1000/`, the checkpoint that the examples use, and needs the `torch` extra and `safetensors`, as in the tutorial.

```console
$ python make_checkpoint.py
```

## Run it from the command line

Name the candidates and set `--repeats`. Without `--candidates`, `bench` runs every lossless codec that needs no base, plus the delta codecs when you pass `--base`. It skips a codec whose optional package is missing and prints one `jabara: skipped ...` line on stderr that names it. The report on stdout is unchanged.

```console
$ jabara bench checkpoint-1000/model.safetensors --candidates raw/1,zstd/1,bytegroup-zstd/1 --repeats 3
... threads, best of 3, 1 warm-up, chunk ... bytes
raw/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

Add `--base` to include delta codecs (see {doc}`delta-checkpoints`), and `--json` to print the report as JSON. `PATH` can be an archive, a safetensors file, a torch file, or a directory.

## Run it from Python

`load_records` reads the same inputs as the command. `candidates_for` builds one candidate for each codec id, and `compare` runs them:

```{testsetup}
import runpy

runpy.run_path(f"{SNIPPETS}/make_checkpoint.py")
runpy.run_path(f"{SNIPPETS}/make_next_checkpoint.py")
```

```{testcode}
from jabara.bench import BenchReport, candidates_for, compare
from jabara.files import load_records

new = load_records("checkpoint-1100/model.safetensors")
old = load_records("checkpoint-1000/model.safetensors")
candidates = candidates_for(["bytegroup-zstd/1", "xor-delta/1"])
report = compare(new, candidates, base=old, repeats=3, threads=1)

for row in report.rows:
    print(row.candidate, row.role, row.needs_base, row.check_decode, row.bit_exact, row.fallback_tensors)
print(report.environment.threads, report.environment.repeats, report.environment.warmup_passes)
print(BenchReport.model_validate_json(report.model_dump_json()) == report)
```

```{testoutput}
bytegroup-zstd/1 weight False False True 0
xor-delta/1 weight True False True 0
1 3 1
True
```

`report.model_dump_json()` is the JSON that `jabara bench --json` prints. The schema is in {doc}`../reference/schemas`.

## What the seconds include and exclude

`encode_seconds` and `decode_seconds` time the codec's own work: `Codec.encode`, or `Codec.decode` plus the length and CRC-32 check of each decoded chunk, over every chunk of every tensor of the role, on the thread pool, starting from bytes in memory. Throughput is the raw bytes divided by those seconds.

They leave out the thread pool's creation, building the codecs, joining the chunks, comparing the output, and any file access. They are the codec's share of a save or a load, not the cost of the whole save or load. A real save and load add work that no row times. Two flags tell you which rows are affected:

- `needs_base` is true when a tensor of the row uses a delta codec. A save and a load decode the whole base tensor first.
- `check_decode` is true when a tensor of the row uses a lossy codec. A save decodes it once more to check it and to compute `max_abs_err`.

A save also computes the CRC-32 of the input and writes the file, and a load reads it. To time a whole save or load, time `compress_file` and `decompress_file` on your files.

## Warm-up, round order, and repeats

Before the first row, each distinct codec with its parameters codes a slice of at most 64 KiB of the first tensor it codes, so that no row pays for starting the pool's threads or for a codec's lazy imports. Then each role runs `warmup_passes` untimed rounds (one) and `repeats` timed rounds. In a round, every candidate in turn encodes and then decodes the payloads that it just encoded. The order of the candidates reverses on every other timed round, so a steady drift in the machine's speed does not favour one candidate in every round.

Right before each timed encode and each timed decode, the pool's threads and the calling thread run a busy loop for 0.1 s, untimed. The report records the length in `spin_seconds`. On the machine where it was measured, this made the times of some candidates vary less from process to process, and not those of others. The seconds stay the codec's share of a save or load, as above, and are not a prediction of how long a save or load takes.

`encode_seconds` and `decode_seconds` are the smallest of the timed runs, and `encode_seconds_all` and `decode_seconds_all` hold every run in order. Use them as follows:

- With `repeats=1` there is one timed round, in the order that you gave, so a candidate's position affects its time. With an odd `repeats`, one more round runs forward than in reverse.
- The warm-up and the reversal of the order are meant to limit position effects. Their effect has not been measured, so a comparison that rests on a small difference should run each order, or repeat the run.
- A difference between two candidates that is smaller than the spread of their `_all` lists is not a ranking.
- `jabara bench` defaults to `--repeats 3`. `compare` defaults to `repeats=1`.

## Rows that need a second look

- **`fallback_tensors`.** The number of tensors for which the candidate chose a delta codec, found no reference in the base, and used its fallback. The row then measures the fallback codec for them. A delta candidate with no reference for any tensor raises `MissingBaseError` instead of producing a row.
- **`decode_error`.** When any decode pass raises `ChecksumError`, the row keeps the reader's message, `decode_seconds` is `None`, `bit_exact` is false, and `max_abs_err` is `None`. The command prints `decode failed (<message>)` in place of the decode throughput. A broken codec gets no time, so it cannot rank as fast.
- **`bit_exact` and `lossless`.** `lossless` is the codec's own flag, and `bit_exact` is recomputed from the decoded bytes. A row that is `NOT EXACT` still exits with status 0, so read the lines.
- **`stored_bytes`.** The sum of the chunk payload lengths. It leaves out the index and the magic bytes of an archive, so it is not a file size.
- **`threads`.** `threads` sets the size of the thread pool that codes the chunks. A row's scaling with it is the codec's own behaviour, so compare rows only from reports made with the same `threads`.

The report has no memory number.

## Measure each candidate in its own process for numbers you publish

Candidates in one call can change each other's times. One cause, found before the busy loop existed, is the memory allocator: the memory that one candidate frees decides how many new pages the next one must fault in. The busy loop before each timed pass changes how much candidates affect each other, toward no effect for some candidates and away from it for others, so it does not make one call fair. [DESIGN.md, "Comparison"](https://github.com/iamtatsuki05/jabara/blob/main/DESIGN.md#comparison-jabarabench) gives the sizes of these effects measured on one machine, with and without the busy loop. A process cannot reset its allocator. For numbers that you publish, run each candidate in a process of its own. Each `jabara bench` command is one process, so name one candidate per command:

```console
$ jabara bench checkpoint-1000/model.safetensors --candidates zstd/1 --repeats 3
... threads, best of 3, 1 warm-up, chunk ... bytes
zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
$ jabara bench checkpoint-1000/model.safetensors --candidates bytegroup-zstd/1 --repeats 3
... threads, best of 3, 1 warm-up, chunk ... bytes
bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

Add `--json` to keep each report. Sizes, `bit_exact`, and `decode_error` are the same as in one call with all the candidates. A time still varies from process to process, so run each command more than once and compare the spread before you rank two candidates.

## Timings are not comparable across machines or settings

A time depends on the processor, the load on the machine, `threads`, `repeats`, the chunk size, and the library versions. The `environment` of a report records them: `cpu_model`, `cpu_count`, `load_average_1m`, `threads`, `repeats`, `warmup_passes`, `spin_seconds`, `chunk_size`, and the versions of Python, numpy, zstandard, and the optional packages. Compare two reports only when their environments agree on those fields. Sizes do not depend on the machine's speed or load. They can change with another `zstandard` version, which the `environment` also records.
