# LLM experiments

English / [日本語](README_JA.md)

Two stages, run in order: `train/run_train.py` fine-tunes a causal LM and saves checkpoints, and
`compare/run_compare.py` runs every codec on those checkpoints. Each script reads one JSON config, writes one JSON
result file, and does nothing when that file already records the same config and inputs. Run them from the
repository root.

## train/run_train.py

```bash
uv run python scripts/llm/train/run_train.py config/llm/train/run_train/smollm2_135m_adamw.json
uv run python scripts/llm/train/run_train.py config/llm/train/run_train/smollm2_135m_muon.json
```

It fine-tunes the model in FP32 for `steps` steps with a constant learning rate and no warm-up.

- `adamw`: `torch.optim.AdamW` on every parameter.
- `muon`: `torch.optim.Muon` (torch defaults, `adjust_lr_fn="match_rms_adamw"`) on the 2-D hidden matrices, and
  AdamW on the input embedding, the output head, and the 1-D parameters.

The training text is Tiny Shakespeare, downloaded to `dataset_path` on first use and checked against
`dataset_sha256` on every run. Each step draws `batch_size` windows of `seq_len` tokens from a generator seeded by
`(seed, step)`. At `saves` evenly spaced steps it writes `<out_dir>/step-NNNNNN/model.safetensors` and
`<out_dir>/step-NNNNNN/optimizer.pt`, then `<out_dir>/train.json` at the end.

`train.json` holds:

- `config`, `environment` (versions, CPU, device, git commit and whether the source differed from it, seed, load
  average, `code_sha256`), and `run_key`, a SHA-256 over the config and `code_sha256`. `code_sha256` covers the
  Python sources under `src/` and the versions of the packages listed in `environment.packages`.
- `loss`: one entry per step, the mean cross-entropy over the batch's predicted tokens in nats, before that step's
  update.
- `dataset`: the text's URL, SHA-256, size in bytes, and length in tokens.
- `parameters`: unique parameter elements (a tied embedding counted once). `unsaved_names`: `state_dict` names absent
  from `model.safetensors`, because safetensors keeps one name of tensors that share storage.
- `checkpoints`: per saved step, each file's size in bytes and SHA-256.

The run is skipped when `train.json` records the same `run_key` and every checkpoint file it lists has its recorded
SHA-256. On CPU two runs of one config produce identical files; on MPS and CUDA they can differ.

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
| `quant8` | the tensors of `optimizer.pt` | `quant8-linear/1`, `quant8-log/1` |
| `delta_prev` | every tensor of both files | `xor-delta/1`, `sub-delta/1` against the previous checkpoint |
| `delta_first` | every tensor of both files | `xor-delta/1`, `sub-delta/1` against the first checkpoint |
| `bf16_cast` | the weights cast to bfloat16, role `weight_bf16_cast` | as `lossless` |

The first checkpoint has no delta section. The second has only `delta_prev`, because its previous checkpoint is the
first. `bf16_cast` is a cast of the saved weights, not a file the training run wrote; its `raw_bytes` are the
bfloat16 bytes, half of the `weight` row's. It also runs
`tar` of the two files as saved, piped through `zstd -3` and `zstd -19` with `-T<threads>`.

The run is skipped when `compare.json` records the same `run_key`, a SHA-256 over the config, `code_sha256`, and the
checkpoint files' SHA-256 values. A code change or a new training run therefore makes it run again. The checkpoint
files are checked against `train.json` before and after the measurement. When a lossless row is not bit-exact, a
decode fails, a delta tensor fell back to a non-delta codec, or a `tar | zstd` round trip changes the bytes, it
deletes `compare.json`, writes `compare.failed.json` instead, and exits with an error.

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
  Throughput is `raw_bytes / seconds`. `DESIGN.md`, "Comparison", says what these seconds leave out.
- `bit_exact`: the decoded bytes equal the input. `max_abs_err`: the largest absolute error, in the tensor's own
  units, of a lossy row (`null` for a failed decode).
- `fallback_tensors`: tensors a delta candidate coded without a base. It is 0 in every written `compare.json`.

`totals` has one entry per candidate: `raw_bytes` and `stored_bytes` summed over the section's roles, and
`encode_seconds_all` and `decode_seconds_all` whose entry *i* is the sum over the roles of pass *i*. For `lossless`,
the delta sections, and `quant8` this is the whole checkpoint, or the whole optimizer state for `quant8`.

`tar_zstd` has one entry per level:

- `files_bytes`: the two files on disk. `tar_bytes`: the tar stream. `stored_bytes`: the zstd output. Its stored/raw
  is `stored_bytes / tar_bytes`, so it counts the safetensors header and the pickle framing that the codec rows
  leave out.
- `encode_seconds_all`, `decode_seconds_all`: seconds, wall time of the zstd process on the in-memory tar stream,
  process start and pipes included. `threads` is the `-T` of the compression; decompression uses one thread. Level 3
  runs `repeats` times; level 19 runs once, because its size is the point
  and one run takes minutes on a 1.6 GB checkpoint.
- `bit_exact`: decompressing gives back the tar stream.

The timings come from a machine that may be shared; `environment.load_average_1m` and each report's own
`load_average_1m` record how busy it was when the run started.
