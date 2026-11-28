# LLM experiments

English / [日本語](README_JA.md)

Two stages, run in order: `train/run_train.py` fine-tunes a causal LM and saves checkpoints, and
`compare/run_compare.py` runs every codec on those checkpoints. Each script reads one JSON config, writes one JSON
result file, and does nothing when that file already records the same run key. Run them from the repository root.

Configs, under `config/llm/<stage>/<script>/`:

| variant | device | what it is |
|---|---|---|
| `smoke_cpu` | CPU | a randomly initialised two-layer model with SmolLM2's tokenizer, 6 steps, 3 checkpoints; both stages take about a minute |
| `smollm2_135m_adamw`, `smollm2_135m_muon` | CUDA | the paper's runs, on one GPU of the lab cluster (RTX 3090) |

```bash
uv run python scripts/llm/train/run_train.py config/llm/train/run_train/smoke_cpu.json
uv run python scripts/llm/compare/run_compare.py config/llm/compare/run_compare/smoke_cpu.json
```

## train/run_train.py

```bash
uv run python scripts/llm/train/run_train.py config/llm/train/run_train/smollm2_135m_adamw.json
uv run python scripts/llm/train/run_train.py config/llm/train/run_train/smollm2_135m_muon.json
```

It fine-tunes the model in FP32 for `steps` steps with a constant learning rate and no warm-up. With `random_init`
set, the model starts from random weights drawn with `seed`, with the listed fields of the model's config replaced.

- `adamw`: `torch.optim.AdamW` on every parameter.
- `muon`: `torch.optim.Muon` (torch defaults, `adjust_lr_fn="match_rms_adamw"`) on the 2-D hidden matrices, and
  AdamW on the input embedding, the output head, and the 1-D parameters.

The training text is Tiny Shakespeare, downloaded to `dataset_path` on first use and checked against
`dataset_sha256` on every run. Each step draws `batch_size` windows of `seq_len` tokens from a generator seeded by
`(seed, step)`. At `saves` evenly spaced steps it writes `<out_dir>/step-NNNNNN/model.safetensors` and
`<out_dir>/step-NNNNNN/optimizer.pt`, then `<out_dir>/train.json` at the end.

Reproducibility depends on the device, and `train.json` records which case applies in `expected_bit_reproducible`:

- CPU: two runs of one config write identical losses and identical checkpoint files. The tests check this.
- CUDA: the run first sets the switches PyTorch's reproducibility notes name (`torch.use_deterministic_algorithms`,
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.benchmark = False`, `cudnn.deterministic = True`, FP32 matmul
  precision `highest`), and `environment` records each of them with the GPU name and driver version.
  `expected_bit_reproducible` is true only when all of them were on. Identical files are then expected on the same
  GPU model, driver, and library versions. This has not been verified yet; check it on the cluster before the
  paper's numbers rest on it.
- MPS (`--device=mps`): two runs diverge within a few steps, so the checkpoints and every number computed from them
  change from run to run. Use it only to try things out.

`train.json` holds:

- `config`, `expected_bit_reproducible`, `environment`, and `run_key`. `environment` records the versions of the
  packages that compute a number (and of the `nvidia-*` CUDA libraries), the CPU, the device, the GPU name and
  driver, torch's thread count, the determinism switches, `code_sha256` (the Python sources under `src/` and the package versions),
  the seed, and, as a record only, the start time, the load average, the git commit, and whether the source
  differed from it. `run_key` is a SHA-256 over the config, every field of `environment` except those four, and the
  model files: the Hub `revision`, or the SHA-256 of every file of a local model directory.
- `loss`: one entry per step, the mean cross-entropy over the batch's predicted tokens in nats, before that step's
  update.
- `dataset`: the text's URL, SHA-256, size in bytes, and length in tokens.
- `parameters`: unique parameter elements (a tied embedding counted once). `unsaved_names`: `state_dict` names absent
  from `model.safetensors`, because safetensors keeps one name of tensors that share storage.
  `optimizer_parameters`: the parameter tensors of each optimizer.
- `checkpoints`: per saved step, each file's size in bytes and SHA-256.

The run is skipped when `train.json` records the same `run_key` and every checkpoint file it lists has its recorded
SHA-256. Otherwise it deletes `train.json` before training starts, so an interrupted run leaves no result that a
later stage could read as current.

## compare/run_compare.py

```bash
uv run python scripts/llm/compare/run_compare.py config/llm/compare/run_compare/smollm2_135m_adamw.json
uv run python scripts/llm/compare/run_compare.py config/llm/compare/run_compare/smollm2_135m_muon.json
```

It reads the `train.json` named by `train_result`, checks every checkpoint file against the SHA-256 recorded
there, and writes `<out_dir>/compare.json`. The `zstd` command line tool must be on `PATH` (or named by `zstd`).
Without a system zstd: `nix shell nixpkgs#zstd --command uv run python scripts/llm/compare/run_compare.py ...`.

For every checkpoint it runs these sections, each one `jabara.bench.compare` call whose `BenchReport` is embedded
unchanged:

| section | tensors | candidates |
|---|---|---|
| `lossless` | every tensor of both files | every registered lossless codec that needs no base |
| `quant8` | every tensor of both files | `quant8-linear/1`, `quant8-log/1` |
| `delta_prev` | every tensor of both files | `xor-delta/1`, `sub-delta/1` against the previous checkpoint |
| `delta_first` | every tensor of both files | `xor-delta/1`, `sub-delta/1` against the first checkpoint |

The first checkpoint has no delta section. The second has only `delta_prev`, because its previous checkpoint is the
first. Apart from the sections, each checkpoint also gets:

- `archive_checks`: the checkpoint written through `write_archive` with each lossless candidate, and with each delta
  candidate against the previous checkpoint, then every tensor read back with `Archive.read`. `tensors` and
  `identical` count tensors; `errors` names each tensor that read back different or raised.
- `bf16_cast`: the weights cast to bfloat16, then coded by each lossless codec. This is a lossy transformation, not
  a file the training run wrote: each entry says `lossless: false`, carries the cast's `max_abs_err` against the
  FP32 weights, has a `label` that says what it is, and counts `raw_bytes` as the FP32 weight bytes, as the
  `quant8` rows do. It is never part of a section or of a section's totals.
- `tar_zstd`: `tar` of the two files as saved, through `zstd -3` and `zstd -19` with `-T<threads>`.
- `dtypes`: the dtypes of each role's tensors as stored in the files.

The run is skipped when `compare.json` records the same `run_key` and its covered files (`train.json` and every
checkpoint file) still have their recorded SHA-256. `run_key` is a SHA-256 over the config, the environment as for
training (with `device` `cpu`), the SHA-256 of `train.json` (which records every checkpoint file's SHA-256), the
output of `zstd --version`, and the SHA-256 of the zstd executable. Otherwise it deletes `compare.json` and
`compare.failed.json` before the run. The checkpoint files are checked against `train.json` before and after the
measurement. When a lossless row is not bit-exact, a decode fails, a delta tensor fell back to a non-delta codec,
the coding after the bfloat16 cast changed the cast bytes, a `tar | zstd` round trip changes the bytes, or a
tensor does not read back identical from its archive, it writes `compare.failed.json` instead of `compare.json` and
exits with an error. Reading `compare.json` (`read_result`) checks the covered files again and refuses a result
whose inputs changed.

## Reading compare.json

Each section's `report.rows` has one row per candidate and role. Roles: `weight` (the tensors of
`model.safetensors`), `adam_m` and `adam_v` (AdamW's `exp_avg` and `exp_avg_sq`; in the Muon run they cover only
the embedding and the 1-D parameters), `muon_momentum` (Muon's `momentum_buffer`), and `step` (AdamW's step counter,
one 4-byte tensor per parameter).

- `raw_bytes`, `stored_bytes`: bytes. stored/raw is `stored_bytes / raw_bytes`, the share of the original size that
  remains (lower is smaller). `stored_bytes` is the sum of chunk payloads, without an archive index. A `step` tensor
  holds 4 bytes, less than a codec's framing, so the `step` role's ratio is above 1 for every codec but `raw/1`.
- `encode_seconds_all`, `decode_seconds_all`: seconds, one entry per timed pass (`repeats` of them), each the wall
  time of the codec over every chunk of every tensor of the role on a pool of `threads` threads. Chunks are 16 MiB,
  so a tensor smaller than that runs on one thread. `encode_seconds` and `decode_seconds` are the smallest entry.
  `DESIGN.md`, "Comparison", says what these seconds leave out.
- `bit_exact`: the decoded bytes equal the input. `max_abs_err`: the largest absolute error, in the tensor's own
  units, of a lossy row (`null` for a failed decode).
- `fallback_tensors`: tensors a delta candidate coded without a base. It is 0 in every written `compare.json`.

Decode seconds depend on the allocator's state as well as on the codec: the first timed decode after an encode can
be markedly slower than a later one. Quote a decode throughput with the run's `repeats` (each report's
`environment.repeats`) and the code it ran (`environment.git_commit`, `git_dirty`, and `code_sha256`).

`totals` has one entry per candidate, over the section's roles:

- `raw_bytes`, `stored_bytes`: sums over the rows.
- `encode_seconds`, `decode_seconds`: the sum of the rows' `encode_seconds` (or `decode_seconds`), each the best of
  `repeats` passes. `decode_seconds` is `null` when a row's decode failed.
- `encode_mb_per_s`, `decode_mb_per_s`: `raw_bytes / seconds / 1e6`, MB being 10^6 bytes, as the paper defines MB/s
  and the `jabara` CLI prints it. Over several checkpoints, divide the sum of `raw_bytes` by the sum of the
  seconds, not the mean of the MB/s values.
- `lossless`, `bit_exact`: true when every row is. `max_abs_err`: the largest over the rows.

`tar_zstd` has one entry per level:

- `files_bytes`: the two files on disk. `tar_bytes`: the tar stream. `stored_bytes`: the zstd output. Its stored/raw
  is `stored_bytes / tar_bytes`, so it counts the safetensors header and the pickle framing that the codec rows
  leave out.
- `encode_process_seconds_all`, `decode_process_seconds_all`: seconds, wall time of each zstd process from start to
  exit, as `tar | zstd` runs it: the tar is a temporary file given to zstd on stdin, and zstd writes to a temporary
  file on stdout, both in the page cache. Unlike the codec seconds, these include starting the process and reading
  and writing the files. `threads` is the `-T` of the compression; decompression uses one thread. Level 3 runs
  `repeats` times; level 19 runs once, because its size is the point and one run takes minutes on a 1.6 GB
  checkpoint.
- `bit_exact`: decompressing gives back the tar stream.

The timings come from a machine that may be shared; `environment.load_average_1m` and each report's own
`load_average_1m` record how busy it was when the run started.
