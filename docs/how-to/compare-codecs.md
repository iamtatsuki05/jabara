# Compare codecs on your own checkpoint

`jabara bench` and `jabara.bench.compare` benchmark candidate codecs on your own tensors. Every candidate runs in memory on the same tensors with the same chunking and thread pool. Nothing is written to disk. The report includes one row per candidate and tensor role.

## Before you start

Start in an empty directory. Save [make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) there and run it. Like the {doc}`../getting-started/tutorial`, this script requires the `torch` extra and `safetensors`, and it writes `checkpoint-1000/` for the examples below.

```console
$ python make_checkpoint.py
```

## Run it from the command line

Specify candidate codecs with `--candidates` and set `--repeats`. If you omit `--candidates`, `bench` runs every lossless codec that needs no base, plus delta codecs when you pass `--base`. Any codec missing an optional package is skipped with a `jabara: skipped <id>: <reason>` line on stderr.

If a candidate codec does not support a tensor's dtype, such as `zipnn/1` on a float64 tensor, that candidate produces no row for that role. Instead, stderr prints `jabara: skipped <candidate> on role <role>: <reason>`, naming the first rejected tensor and ending with `(and <n> more tensors)` when others were also rejected. In a safetensors file, all tensors receive role `weight` except raw-byte tensors such as FP8 (which receive role `other`), so one float64 tensor skips `zipnn/1` for every `weight` tensor in the file. Check stderr before treating a missing row as a missing measurement. If no candidate accepts any tensor, `bench` exits with status 1. Stdout holds only the report.

```console
$ jabara bench checkpoint-1000/model.safetensors --candidates raw/1,zstd/1,bytegroup-zstd/1 --repeats 3
... threads, best of 3, 1 warm-up, chunk ... bytes
raw/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

Pass `--base` to include delta codecs (see {doc}`delta-checkpoints`), and pass `--json` to print the report as JSON. `PATH` can be an archive, a safetensors file, a torch file, or a directory.

## Run it from Python

`load_records` reads the same inputs as the CLI, `candidates_for` builds one candidate per codec id, and `compare` runs the benchmark.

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

`report.model_dump_json()` produces the same JSON that `jabara bench --json` prints. See {doc}`../reference/schemas` for its JSON schema.

## What the seconds include and exclude

`encode_seconds` and `decode_seconds` measure only the codec's in-memory work on chunks. Specifically, they time `Codec.encode`, or `Codec.decode` plus the length and CRC-32 check of each decoded chunk. Throughput equals the raw byte count divided by those seconds. These timings exclude thread pool creation, codec construction, chunk joining, output comparison, and file I/O. They represent the codec's share of a save or load rather than end-to-end wall time. Two flags indicate rows where a real save or load performs extra untimed work:

- `needs_base` is true when any tensor in the row uses a delta codec. A real save or load also decodes each referenced chunk of the base tensor.
- `check_decode` is true when any tensor in the row uses a lossy codec. A real save decodes it an extra time to verify it and compute `max_abs_err`.

Every real save also computes the input CRC-32 and writes the file, and every load reads the file. In addition, `jabara compress` and `compress_file` verify each written archive by decoding it, rebuilding the file into a CRC-32, and comparing that checksum with the original. None of that work is included in benchmark timings. To measure end-to-end save and load time, time `compress_file` and `decompress_file` on your files.

## Warm-up, round order, and repeats

Before timing starts, each distinct codec and parameter set encodes a slice of at most 64 KiB so that thread pool startup and lazy imports do not inflate any row. Each role then runs `warmup_passes` untimed rounds (1 by default) followed by `repeats` timed rounds. Within each round, every candidate encodes and decodes once. Candidate order reverses on every other timed round so steady machine-speed drift does not favor one candidate in every round. Just before each timed encode and decode, both the thread pool threads and the calling thread run an untimed busy loop for 0.1 s, recorded in `spin_seconds`. See {doc}`../reference/cli` for the output line format.

`encode_seconds` and `decode_seconds` report the minimum across timed runs, while `encode_seconds_all` and `decode_seconds_all` list every timed run in order. Keep these limits in mind:

- With `repeats=1`, the single timed round runs in the order you specified, so candidate position affects the timing. With an odd `repeats`, one more round runs forward than in reverse.
- Warm-up and order reversal are intended to reduce position effects, though their exact impact has not been measured. If a decision depends on a small margin, run both orders or repeat the benchmark.
- A gap between two candidates smaller than the spread in their `_all` lists does not reliably rank them.
- `jabara bench` defaults to `--repeats 3`, whereas `compare` defaults to `repeats=1`.

## Rows that need a second look

- **`fallback_tensors`.** The count of tensors where a delta candidate found no reference in the base and fell back to its fallback codec. For those tensors, the row measures the fallback codec. If a delta candidate finds no reference for any tensor, it raises `MissingBaseError` instead of producing a row.
- **`decode_error`.** A decode pass raised `ChecksumError`. The row records the reader's message, sets `decode_seconds` and `max_abs_err` to `None`, and sets `bit_exact` to false so a broken codec cannot rank as fast. The CLI prints `decode failed (<message>)` in place of decode throughput.
- **`bit_exact` and `lossless`.** `lossless` is the codec's declared flag, while `bit_exact` is verified from the decoded bytes. The CLI exits with status 0 even when a row is marked `NOT EXACT`, so inspect the output lines.
- **`stored_bytes`.** The sum of chunk payload lengths. Because it excludes the archive index and magic bytes, it is smaller than the final file size.
- **`threads`.** The size of the thread pool used to code chunks. Scaling depends on each codec, so compare rows only across reports run with the same `threads`.

The benchmark report does not measure memory usage.

## Measure each candidate in its own process for numbers you publish

Candidates run in the same process can affect each other's timings. One reason is the memory allocator. Memory freed by one candidate changes how many new pages the next candidate must fault in. The busy loop reduces this effect for some candidates and increases it for others, so a single call is still not isolated. See [DESIGN.md, "Comparison"](https://github.com/iamtatsuki05/jabara/blob/main/DESIGN.md#comparison-jabarabench) for measurements of these effects on one machine with and without the busy loop. Because a process cannot reset its allocator, run each candidate in its own process for numbers you publish. Each `jabara bench` invocation runs in one process, so pass one candidate per command.

```console
$ jabara bench checkpoint-1000/model.safetensors --candidates zstd/1 --repeats 3
... threads, best of 3, 1 warm-up, chunk ... bytes
zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
$ jabara bench checkpoint-1000/model.safetensors --candidates bytegroup-zstd/1 --repeats 3
... threads, best of 3, 1 warm-up, chunk ... bytes
bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

Add `--json` to save each report. Encoded sizes, `bit_exact`, and `decode_error` match those from a combined run. Timings still vary across processes, so run each command multiple times and compare the spread before ranking candidates.

## Timings are not comparable across machines or settings

Timings depend on the CPU, system load, `threads`, `repeats`, chunk size, and library versions. A report's `environment` records `cpu_model`, `cpu_count`, `load_average_1m`, `threads`, `repeats`, `warmup_passes`, `spin_seconds`, `chunk_size`, and the versions of Python, `numpy`, `zstandard`, and optional packages. Compare timings between two reports only when those `environment` fields match. Encoded sizes do not depend on CPU speed or load, though they can change with a different `zstandard` version, which `environment` also records.
