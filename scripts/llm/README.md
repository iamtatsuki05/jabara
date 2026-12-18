# LLM experiments

English / [日本語](README_JA.md)

Choose a starting point for your task.

- To check the pipeline, use [the CPU smoke commands](#run-the-pipeline).
- To reproduce the paper, read [The paper's runs](#the-papers-runs).
- To interpret measurements, read [Reading compare.json](#reading-comparejson).
- To update the paper or site, read [Copying the outputs](#copying-the-outputs).

## Run the pipeline

This pipeline has five stages, all run from the repository root. `train/run_train.py` fine-tunes a causal LM and saves checkpoints. Three downstream stages read its `train.json`:

- `compare/run_compare.py` runs every codec on the saved checkpoints.
- `resume/run_resume.py` resumes training from Jabara archives and from the original checkpoint.
- `overhead/run_overhead.py` times `Trainer` checkpoint saves and loads with and without Jabara.

`report/run_report.py` reads the result files from these runs, plus the vision run from [`vision/`](../vision/README.md) when configured, and writes every number reported in the paper. See [the scripts README](../README.md) for configs, overrides, result files, and `run_key`.

Configs live under `config/llm/<stage>/<script>/`:

| Variant | Device | Description |
|---|---|---|
| `smoke_cpu`, `smoke_cpu_muon` | CPU | Randomly initialized two-layer model with SmolLM2's tokenizer, AdamW or Muon, 6 steps, 3 checkpoints. All four stages take about a minute per optimizer. |
| `smollm2_135m_adamw`, `smollm2_135m_muon` | CUDA | The paper's SmolLM2-135M runs across all four stages on one lab cluster GPU (RTX 3090). |
| `smollm2_360m_adamw`, `qwen2_5_0_5b_adamw` | CUDA | The paper's two larger models, `train` and `compare` only (no `resume` or `overhead` config), on the same GPU. |

Choose the report config by the runs you want to aggregate:

- `smoke_cpu`: both smoke runs and the vision smoke run.
- `smollm2_135m`: both SmolLM2-135M runs, without a vision run or `vision-*` keys.
- `paper`: all four paper runs plus the vision run `resnet18_cifar10_sgd`.

```bash
for v in smoke_cpu smoke_cpu_muon; do
  uv run python scripts/llm/train/run_train.py config/llm/train/run_train/$v.json
  uv run python scripts/llm/compare/run_compare.py config/llm/compare/run_compare/$v.json
  uv run python scripts/llm/resume/run_resume.py config/llm/resume/run_resume/$v.json
  uv run python scripts/llm/overhead/run_overhead.py config/llm/overhead/run_overhead/$v.json
done
uv run python scripts/vision/train/run_vision_train.py config/vision/train/run_vision_train/smoke_cpu.json
uv run python scripts/llm/compare/run_compare.py config/vision/compare/run_compare/smoke_cpu.json
uv run python scripts/llm/report/run_report.py config/llm/report/run_report/smoke_cpu.json
```

The git commit is not part of `run_key`. If a stage already has a valid result file, it skips re-running at a newer commit and keeps the older commit in its result. Because the report stage rejects results from mixed commits, run a full paper chain at one commit, on a clean tree, into empty output directories. To rerun at a different commit, delete the output directories or write to new ones.

## The paper's runs

| model | parameters | Hub revision | license | optimizer | stages |
|---|---|---|---|---|---|
| `HuggingFaceTB/SmolLM2-135M` | 134.5 M | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | Apache-2.0 | AdamW, Muon | train, compare, resume, overhead |
| `HuggingFaceTB/SmolLM2-360M` | 361.8 M | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` | Apache-2.0 | AdamW | train, compare |
| `Qwen/Qwen2.5-0.5B` | 494.0 M | `060db6499f32faf8b98477b0a26969ef7d8b9987` | Apache-2.0 | AdamW | train, compare |
| torchvision `resnet18` (vision run `resnet18_cifar10_sgd`, [`scripts/vision/`](../vision/README.md)) | 11.2 M (11,181,642) | none: trained from random initialization, no weights downloaded | none | SGD with momentum | train, compare |

The 135M count is `parameters` of a trial run's `train.json`; the other two are `model.safetensors` bytes / 4 of the
same trial run (the report prints the exact `parameters`). Licenses are from the model cards. The three configs share
one recipe (150 steps, 3 evenly spaced saves, sequence length 256, batch size 8, learning rate 1e-4, weight decay 0.01,
clip norm 1.0, seed 0, FP32, CUDA) and differ only in `model`, `revision`, and `out_dir` (and `optimizer` for Muon).

Set `JABARA_LOCAL_SCRATCH` first (see [Choosing work_dir](#choosing-work_dir)), then run in this order:

```bash
for v in smollm2_135m_adamw smollm2_135m_muon smollm2_360m_adamw qwen2_5_0_5b_adamw; do
  uv run python scripts/llm/train/run_train.py config/llm/train/run_train/$v.json
  uv run python scripts/llm/compare/run_compare.py config/llm/compare/run_compare/$v.json
done
for v in smollm2_135m_adamw smollm2_135m_muon; do
  uv run python scripts/llm/resume/run_resume.py config/llm/resume/run_resume/$v.json
  uv run python scripts/llm/overhead/run_overhead.py config/llm/overhead/run_overhead/$v.json
done
uv run python scripts/vision/train/run_vision_train.py config/vision/train/run_vision_train/resnet18_cifar10_sgd.json
uv run python scripts/llm/compare/run_compare.py config/vision/compare/run_compare/resnet18_cifar10_sgd.json
uv run python scripts/llm/report/run_report.py config/llm/report/run_report/paper.json
```

The vision run must use the same commit as the language-model runs, and its `compare` stage must use the same `threads` and `repeats` on the same machine. Do not pass command-line overrides for paper runs because the report rejects any result whose config does not match a committed config file.

A machine for the paper runs needs:

- A git checkout at one commit with no uncommitted changes under `src`, `scripts`, `config`, `pyproject.toml`, or `uv.lock`. Every stage stops at startup unless `git rev-parse --show-toplevel` contains both `src/jabara_experiments` and `src/jabara` tracked at that commit. Copies created by `git archive`, a tarball, or a nested checkout inside another git repository fail; a git worktree works. For a machine without network access to the repository, create a bundle, copy it over, clone it, and check out the commit:

  ```bash
  git branch paper-runs <commit> && git bundle create jabara.bundle paper-runs   # where the repository is
  git clone jabara.bundle jabara && cd jabara && git checkout -B main <commit>   # on the machine
  ```

  `git clone` prints "warning: remote HEAD refers to nonexistent ref, unable to checkout". The `git checkout -B` command that follows succeeds.

- `JABARA_LOCAL_SCRATCH` pointing to the compute node's local disk. See [Choosing work_dir](#choosing-work_dir).
- GPU memory for the configured batch size and sequence length, measured in a trial run on a 24 GiB GPU: 6.1 GiB for SmolLM2-135M, 11.1 GiB for SmolLM2-360M, and 14.9 GiB for Qwen2.5-0.5B.
- Disk space: one FP32 checkpoint takes about 1.6 GB for SmolLM2-135M with AdamW (1.2 GB with Muon), 4.3 GB for SmolLM2-360M, and 5.9 GB for Qwen2.5-0.5B. Three saves from `train` therefore use about 4.8, 3.6, 13, and 18 GB per run, and `compare` and `overhead` write additional files.
- For `compare`, an otherwise idle machine with the same physical core count across every run. The published 0.3.1 reports were not measured under full isolation: each `compare` job ran on eight dedicated cores of one CPU package on a two-package machine, usually alongside another `compare` job on the other package and sometimes alongside another user's two-CPU job. Each report records the resulting load average (1.6 to 8.5 on 32 logical CPUs, shown per report in the results viewer). Compared to an earlier isolated measurement, throughputs in the paper's lossless-codec table (which omits `raw/1` and measures delta codecs against the preceding checkpoint) shifted by at most 7.2% (`xor-delta/1` decode); other rows in the published reports, such as `raw/1`, shifted more. The configs set `threads` to 8, and the report refuses runs with differing thread counts. At `repeats=1` on 8 cores, a trial run took about seven minutes per SmolLM2-135M AdamW checkpoint. The paper configs use `repeats=3`, and runtime scales with checkpoint size: the 360M and 0.5B checkpoints are 2.7 and 3.7 times the size of the 135M AdamW checkpoint.

## train/run_train.py

```bash
uv run python scripts/llm/train/run_train.py config/llm/train/run_train/smollm2_135m_adamw.json
uv run python scripts/llm/train/run_train.py config/llm/train/run_train/smollm2_135m_muon.json
```

The stage fine-tunes the model in FP32 for `steps` steps at a constant learning rate, no warm-up. With `random_init`
set, the model starts from random weights drawn with `seed`, with the listed fields of the model's config replaced.

- `adamw`: `torch.optim.AdamW` on every parameter.
- `muon`: `torch.optim.Muon` (torch defaults, `adjust_lr_fn="match_rms_adamw"`) on the 2-D hidden matrices, and
  AdamW on the input embedding, the output head, and the 1-D parameters.

The training text is Tiny Shakespeare, downloaded to `dataset_path` on first use and checked against `dataset_sha256`
on every run. Each step draws `batch_size` windows of `seq_len` tokens from a generator seeded by `(seed, step)`. At
`saves` evenly spaced steps the stage writes `<out_dir>/step-NNNNNN/model.safetensors` and
`<out_dir>/step-NNNNNN/optimizer.pt`, and at the end `<out_dir>/train.json`.

Reproducibility depends on the device; `expected_bit_reproducible` in `train.json` records the case:

- CPU: two runs of one config write identical losses and checkpoint files.
- CUDA: the run first sets the switches of PyTorch's reproducibility notes (`torch.use_deterministic_algorithms`,
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.benchmark = False`, `cudnn.deterministic = True`, FP32 matmul
  precision `highest`) and records each in `environment`. `expected_bit_reproducible` is true only when all were on;
  identical files are then expected on the same GPU model, driver, and library versions. On the lab cluster's GPU,
  30-step runs of SmolLM2-135M, twice each with AdamW and with Muon, gave identical losses and checkpoint SHA-256 at every
  save.
- MPS (`--device=mps`): two runs diverge within a few steps, and so does every number computed from them. Use it only
  to try things out.

### Training results

`train.json` holds:

- `config`, `expected_bit_reproducible`, `environment`, and `run_key`. Besides what
  [the scripts README](../README.md) lists, `environment` records the `nvidia-*` CUDA library versions, the GPU name and
  driver, torch's thread count, and the determinism switches; `code_sha256` covers the Python sources under `src/` and
  the package versions. `run_key` covers the config, `environment` except the start time, the load average, the git
  commit, and the dirty flag, and the model files: the Hub `revision`, or the SHA-256 of every file of a local model
  directory.
- `loss`: per step, the mean cross-entropy in nats over the batch's predicted tokens, before that step's update.
- `dataset`: the text's URL, SHA-256, size in bytes, and length in tokens.
- `parameters`: unique parameter elements (a tied embedding counted once). `unsaved_names`: `state_dict` names absent
  from `model.safetensors`, because safetensors keeps one name of tensors that share storage.
  `optimizer_parameters`: the number of parameter tensors of each optimizer.
- `checkpoints`: per saved step, each file's size in bytes and SHA-256.

The run is skipped when `train.json` records the same `run_key` and every checkpoint file it lists still has its
recorded SHA-256.

## compare/run_compare.py

```bash
uv run python scripts/llm/compare/run_compare.py config/llm/compare/run_compare/smollm2_135m_adamw.json
uv run python scripts/llm/compare/run_compare.py config/llm/compare/run_compare/smollm2_135m_muon.json
```

The stage reads the `train.json` named by `train_result` and writes `<out_dir>/compare.json`. The `zstd` command-line
tool must be on `PATH` or named by the config's `zstd`. Without a system `zstd`:
`nix shell nixpkgs#zstd --command uv run python scripts/llm/compare/run_compare.py ...`.

Every checkpoint gets these sections, each measured with `jabara.bench.compare` and stored as one `BenchReport`:

| section | tensors | candidates |
|---|---|---|
| `lossless` | every tensor of both files | every registered lossless codec that needs no base |
| `quant8` | every tensor of both files | `quant8-linear/1`, `quant8-log/1` |
| `delta_prev` | every tensor of both files | `xor-delta/1`, `sub-delta/1` against the previous checkpoint |
| `delta_first` | every tensor of both files | `xor-delta/1`, `sub-delta/1` against the first checkpoint |

The first checkpoint has no delta section; the second has only `delta_prev`.

### One candidate per process

Candidates that share a `compare` call change each other's times through the memory allocator, which no process can
reset ([Compare codecs](https://jabara.iamtatsuki05.com/docs/how-to/compare-codecs.html)). The stage therefore measures candidates in two steps:

1. Write the checkpoint's tensors to a file in a temporary directory under `out_dir`. For a delta section, include the base's tensors.
2. Run `repeats` rounds of `python -m jabara_experiments.llm.isolation` processes. Each process receives one candidate and uses `repeats=1`.

A round runs each candidate once, in the section's order in even rounds and reversed in odd rounds. The
stage merges the processes' reports into the section's `BenchReport`, and refuses processes that disagree on sizes,
`bit_exact`, `max_abs_err`, `decode_error`, or `fallback_tensors`, which equal those of one call for all candidates.

Each timed pass costs one process start, one read of
the tensors, one untimed encode, and one untimed round.

A process reads its input into its own memory, not through a memory map, so its timed passes take no page fault of
the input.

The allocator keeps its default settings, as in a user's save and load. From the stage's environment a process gets
only `PATH`, `TMPDIR`, `PYTHONPATH`, `LD_LIBRARY_PATH`, the thread settings `OMP_*`, `KMP_*`, `MKL_*`, `OPENBLAS_*`,
`VECLIB_MAXIMUM_THREADS`, and `NUMEXPR_*`, and `PYTHONUTF8=1`: no token, no allocator variable (`MALLOC_*`,
`GLIBC_TUNABLES`, macOS `Malloc*`), and no preload variable (`LD_PRELOAD`, `DYLD_INSERT_LIBRARIES`). The stage refuses
to run when `/etc/ld.so.preload` lists a library. The result records no variable's value. `compare.json` records the
isolation in `isolation`: `candidates_per_process` (1), `allocator` as every process reported it (`glibc` with the
version `platform.libc_ver()` gives on Linux, `macOS` with the macOS version for the macOS system allocator, `unknown`
elsewhere), and `removed_variables`, the allocator and preload variables that were set where the stage ran.

A process that runs longer than 600 s plus 2 s per MB of the tensors it reads is killed, and the stage stops with an
error naming the candidate, the round, and the limit. On `SIGINT` or `SIGTERM` the stage kills the running process
and removes the temporary directory.

### Other fields of a checkpoint

- `archive_checks`: the checkpoint written through `write_archive` with each lossless candidate, and with each delta
  candidate against the previous checkpoint, then every tensor read back with `Archive.read`. `tensors` and
  `identical` count tensors; `errors` names each tensor that read back different or raised.
- `bf16_cast`: the weights cast to bfloat16, then coded by each lossless codec. The cast is lossy, so each entry says
  `lossless: false`, carries the cast's `max_abs_err` against the FP32 weights, and has a `label` that says so.
  `raw_bytes` counts the FP32 weight bytes, as in the `quant8` rows. It is in no section and no section's totals.
- `tar_zstd`: the baseline. A tar of the two files as saved, `model.safetensors` then `optimizer.pt`, with
  modification time, owner, and group zeroed, compressed by the `zstd` command at levels 3 and 19 with `-T<threads>`.
- `dtypes`: the dtypes of each role's tensors as stored in the files.

### Skips and failures

The run is skipped when `compare.json` records the same `run_key` and `train.json` and every checkpoint file still have
their recorded SHA-256. Besides the config and the environment as for training (with `device` `cpu`), `run_key` covers the SHA-256 of
`train.json`, the output of `zstd --version`, and the SHA-256 of the `zstd` executable. Otherwise the stage first deletes
`compare.json` and `compare.failed.json`. It checks the checkpoint files against the SHA-256 in `train.json` before
and after the measurement. It writes `compare.failed.json` instead of `compare.json` and exits with an error when a
lossless row is not bit-exact, a decode fails, a delta tensor fell back to a non-delta codec, the coding after the
bfloat16 cast changed the cast bytes, a `tar | zstd` round trip changes the bytes, or a tensor does not read back
identical from its archive. `read_result` refuses a `compare.json` whose covered files changed.

## Reading compare.json

Each section's `report.rows` has one row per candidate and role. Roles: `weight` (the tensors of
`model.safetensors`), `adam_m` and `adam_v` (AdamW's `exp_avg` and `exp_avg_sq`; in the Muon run only for the
embedding and the 1-D parameters), `muon_momentum` (Muon's `momentum_buffer`), and `step` (AdamW's step counter, one
4-byte tensor per parameter). [Compare codecs](https://jabara.iamtatsuki05.com/docs/how-to/compare-codecs.html)
explains the row fields; here they mean:

- `raw_bytes`, `stored_bytes`: bytes. stored/raw is `stored_bytes / raw_bytes`, the stored size as a share of the raw
  size. A `step` tensor holds 4 bytes, less than a codec's framing, so the `step` role's stored/raw is above 1 for every
  codec but `raw/1`.
- `encode_seconds_all`, `decode_seconds_all`: seconds, one per timed pass, in run order; `encode_seconds` and
  `decode_seconds` are the smallest. Each is the wall time of the codec over every chunk of every tensor of the role on
  a pool of `threads` threads, started right after those threads spun for `environment.spin_seconds`. Chunks are
  16 MiB, so a smaller tensor runs on one thread.
- `max_abs_err`: a lossy row's largest absolute error, in the tensor's own units (`null` for a failed decode).
- `fallback_tensors`: tensors a delta candidate coded without a base; 0 in every written `compare.json`.

One process measures one candidate on one checkpoint in one section, with one timed encode and one timed decode per
role. Before them, it has spun every pool thread as the pool started, run the warm-up (each of the candidate's codecs
on a 64 KiB slice), and run one untimed encode and one untimed encode and decode round of the role. The seconds
therefore describe a codec in a process that has just done one untimed pass of the same work, not the first save of a
fresh process. The section's `report.environment` is that of the processes: `repeats` is the number of processes per
candidate, so a row's `repeats` seconds come from separate processes, not later passes of one process;
`load_average_1m` is the first process's; `optional_packages` lists every package loaded in any of them. Quote a
throughput with `environment.repeats` and the code it ran (`environment.git_commit`, `git_dirty`, and `code_sha256`).

`totals` has one entry per candidate, over the section's roles:

- `raw_bytes`, `stored_bytes`: sums over the rows.
- `encode_seconds`, `decode_seconds`: sums of the rows' best-of-`repeats` seconds; `decode_seconds` is `null` when a
  row's decode failed.
- `encode_mb_per_s`, `decode_mb_per_s`: `raw_bytes / seconds / 1e6` (MB is 10^6 bytes). Over several checkpoints,
  divide the sum of `raw_bytes` by the sum of the seconds; do not average the MB/s values.
- `lossless`, `bit_exact`: true when every row is. `max_abs_err`: the largest over the rows.

`tar_zstd` has one entry per level:

- `files_bytes`: the two files on disk. `tar_bytes`: the tar stream. `stored_bytes`: the `zstd` output. Its stored/raw
  is `stored_bytes / tar_bytes`, so it counts the safetensors header and the pickle framing that the codec rows leave
  out.
- `encode_process_seconds_all`, `decode_process_seconds_all`: wall seconds of each `zstd` process, start to exit, as
  `tar | zstd` runs it, reading and writing temporary files in the page cache. Unlike the codec seconds, these include
  the process start and the file reads and writes. `threads` is the `-T` of the compression; decompression uses one
  thread. Level 3 runs `repeats` times, level 19 once (one run takes minutes on a 1.6 GB checkpoint).
- `bit_exact`: decompressing gives back the tar stream.

The machine may be shared: `environment.load_average_1m` and each report's own `load_average_1m` record its load when
the run started.

## The run inside a framework

`resume` and `overhead` train the run of `train.json` inside the Hugging Face `Trainer`, and `resume` also inside
PyTorch Lightning (`src/jabara_experiments/llm/frameworks.py`), with the same model, initial weights, gradient
clipping, optimizers, and batch for each step. One `torch.optim.Optimizer` steps both of Muon's, so `optimizer.pt`
keeps the training stage's `{name: state_dict}` layout. The `Trainer` reads the batches in step order with its
`sequential` sampler and, on resume, skips those of the steps it has trained; the Lightning module draws the batch of
step `global_step + 1` itself. Each run records the SHA-256 of every step's `input_ids`, and the stage fails unless they
equal the training stage's batches of the same steps. On the CPU the logged losses equal `train.json`'s bit for bit;
`resume.json` records the difference.

## resume/run_resume.py

```bash
uv run python scripts/llm/resume/run_resume.py config/llm/resume/run_resume/smollm2_135m_adamw.json
uv run python scripts/llm/resume/run_resume.py config/llm/resume/run_resume/smollm2_135m_muon.json
```

Each framework trains to `from_step` and saves that in-memory state once per arm:

| framework | arm | how it is saved |
|---|---|---|
| `Trainer` | `original` | the `Trainer`'s own save (`Trainer._save_checkpoint`, the method `attach` wraps) |
| `Trainer` | `jabara` | the same save with `jabara.hf.attach(trainer, threads=...)`, lossless |
| `Trainer` | each of `lossy_codecs` | `attach(..., allow_lossy=True, assign=...)`: that codec on the roles in `lossy_roles`, the default lossless choice on every other tensor, weights included |
| Lightning | `original` | `Trainer.save_checkpoint` with the default checkpoint IO |
| Lightning | `jabara` | the same call with `JabaraCheckpointIO(threads=...)`, which takes no lossy codec |

`lossy_roles` names roles as `jabara.files` names the tensors of `optimizer.pt`: `adam_m`, `adam_v`, and `momentum`
for Muon's `momentum_buffer` (`muon_momentum` in the compare stage). The paper's configs list every optimizer moment
(`adam_m` and `adam_v`, and for Muon also `momentum`), so every moment gets the same codec; the weights and `step`
stay lossless.

Then a fresh trainer per run resumes to `from_step + resume_steps`: `original_a` and `original_b` from `original`
without Jabara, and every other arm from its own checkpoint with Jabara. `original_a` and `original_b` load the same
files, so their difference is the device's run-to-run floor. `resume.json` holds, per framework (`hf`, `lightning`):

- `loss_before`, `batch_sha256_before`: steps 1 to `from_step` of the run that saved the checkpoints.
  `saved_state_sha256`: a SHA-256 over every tensor of the saved model and optimizer state.
- `checkpoints`: per arm, the path, every file with its size and SHA-256, and, for an archive, per role the codecs,
  sizes, and the largest error the archive recorded.
- `runs`: per resumed run, `loss` (each logged loss from step `from_step + 1`, as `train.json` defines it, with a
  NaN or infinite loss written as the JSON constant `NaN`, `Infinity`, or `-Infinity`, which Python's `json` reads
  back), `batch_sha256`, `read_archives` (every archive the Jabara loaders read during the resume; empty for a
  resume from the original files), `loaded_state_sha256` (the state when training began, after the load),
  `restored_state` (that state compared tensor by tensor with the saved one, which `original_a` loads: `tensors`
  compared, the names of the `differing` ones, and `identical`), and `optimizer_max_abs_err` (per role, the largest
  absolute difference between the optimizer state it loaded and the one `original_a` loaded).
- `diffs`: every run against `original_a` (`max_abs`, the largest absolute loss difference over the resumed steps;
  `final_abs`, the difference at the last step; `identical_steps`, the steps whose losses are equal), then `original_a`'s losses, with `loss_before`,
  against `train.json`'s (`against: train_stage`). A run diverged when either loss is NaN or infinite at some step:
  `diverged_at_step` is the first such step, `max_abs` and `final_abs` are `null`, and `max_abs_before_divergence` is
  the largest difference before it (`null` when it diverged at its first step). Otherwise both `diverged_at_step` and
  `max_abs_before_divergence` are `null`. After a non-finite step the `Trainer` logs NaN for every later step.

`expected_bit_reproducible` says whether this run should repeat its numbers bit for bit, from the resume stage's own
device and determinism switches; `train.expected_bit_reproducible` is the training run's.

[Keys and cells](#keys-and-cells) defines the paper's `resume-*` and `quant-resume-*` keys. Cite
`resume-maxdiff-hf` and `resume-maxdiff-lightning` with that run's `restored_state.identical`: on a small model a
changed tensor can leave every loss equal.

The stage writes `resume.failed.json` instead of `resume.json` and fails when:

- a loss is NaN or infinite in `train.json`, before the checkpoint, or in `original_a`, `original_b`, or `jabara` (a
  lossy run may diverge; its `diffs` entry says where);
- a step trained on another batch, or a run has the wrong number of steps;
- a lossless run loaded a state other than the one saved, or a lossy run loaded exactly the saved state;
- a Jabara checkpoint holds an original `model.safetensors` or `optimizer.pt`, or another codec than its arm says;
- a role in `lossy_roles` has no tensor, or a lossy run's `optimizer_max_abs_err` differs from the error its archive
  recorded for a role in `lossy_roles`;
- a checkpoint file changed after its save;
- a run's name does not match what it read: `original_a` and `original_b` must read no archive, every other run
  exactly the archives of the checkpoint of its name.

The checkpoints stay under `<out_dir>/hf/checkpoints` and `<out_dir>/lightning/checkpoints`. The run is skipped when
`resume.json` records the same `run_key` (config, environment, and the SHA-256 of `train.json`); otherwise the stage
first deletes `resume.json`, `resume.failed.json`, and both directories. On the CPU every lossless difference is 0.0.

## overhead/run_overhead.py

```bash
export JABARA_LOCAL_SCRATCH=/path/to/node-local/dir  # see "Choosing work_dir" below
uv run python scripts/llm/overhead/run_overhead.py config/llm/overhead/run_overhead/smollm2_135m_adamw.json
uv run python scripts/llm/overhead/run_overhead.py config/llm/overhead/run_overhead/smollm2_135m_muon.json
```

A `Trainer` trains `train_steps` steps, then saves the same in-memory state `saves` times per arm into
`<work_dir>/hf`, in alternating order (plain, jabara, jabara, plain, ...). `plain` is the `Trainer`'s own save;
`jabara` adds `attach(trainer, threads=threads)`.

- Save: `blocking_seconds` is the wall time of one `Trainer._save_checkpoint` call, the time training waits. It covers
  the whole `Trainer` save and, for `jabara`, also compressing `model.safetensors` and `optimizer.pt`, fsyncing and verifying
  every archive, and deleting the originals. `durable_seconds` runs from the same start to the end of an fsync of every
  file of the checkpoint and its directory. The plain `Trainer` returns with its files in the page cache while `attach`
  has fsynced its archives, so `durable_seconds` compares saves that are on storage. Each save writes a new checkpoint
  directory after `os.sync()`, so no sample pays for another's writeback. On CUDA each timed call ends with
  `torch.cuda.synchronize()`.
- Load: a fresh `Trainer` resumes from the arm's last checkpoint (`jabara` with `attach`), and the stage times the two
  loaders `attach` wraps, `_load_from_checkpoint` (`model_seconds`) and `_load_optimizer_and_scheduler`
  (`optimizer_seconds`). With Jabara they include restoring the originals from the archives (written and fsynced next
  to them) and deleting them afterwards. `loads` samples per arm and per `page_cache` state, order alternated.
- One untimed save and one untimed load per arm run first, so no arm's first sample pays for a process's first call.
- Page cache: `warm` reads every file of the checkpoint once before the load. `cold` runs `os.sync()` and drops the
  files' pages with `posix_fadvise(POSIX_FADV_DONTNEED)` (Linux only). `resident_fraction` is the share of the files'
  pages that `mincore(2)` reports cached just before the load; the stage fails on a `warm` sample below 1.0 and on a
  `cold` sample above 0.0. `mincore` sees only this node's page cache, and the server of a network file system (NFS,
  Lustre, GPFS, BeeGFS, CIFS, Ceph, FUSE, and the like) can still serve the pages, so there the stage refuses `cold`
  before it runs.

### Timing results

`overhead.json` holds every sample (`saves`, `loads`, each with its `order` and `arm`), the summaries
(`save_blocking_seconds[arm]`, `save_durable_seconds[arm]`, `load_seconds[page_cache][arm]`: `samples`, `mean`, sample
`stdev`, `min`, `max`), the file sizes of every saved checkpoint before and after compression (`saves[i].files`),
`raw_tensor_bytes` (the tensors of `model.safetensors` and `optimizer.pt`), `storage` (the resolved `work_dir` and its
mount point, file system type, and device), and `config.threads`. The `save-*` and `load-*` keys under
[Keys and cells](#keys-and-cells) read these summaries. Quote `save-seconds-plain` and `save-seconds-jabara`, the time
the `Trainer` blocks, with `save_durable_seconds[arm].mean` beside them.

The stage writes `overhead.failed.json` and fails when a plain save wrote an archive or lacks an original, a jabara
save left an original or lacks an archive, a load restored a state other than the one saved, or a load's page cache
was not in its sample's state. Skips and reruns follow the `resume` rule.

Run the paper's configs on the cluster node, not on a laptop, and quote `environment` (CPU, GPU, load average) and
`storage` with the timings.

### Choosing work_dir

`overhead.json` goes to `out_dir`, while timed checkpoints go to `work_dir` (described by `storage`).

Environment variables written as `$NAME` or `${NAME}` inside `work_dir` are expanded, and any unset or empty variable is refused. The paper configs set `work_dir` to `${JABARA_LOCAL_SCRATCH}/jabara/overhead/<config>` with no default, so they refuse to run until you set `JABARA_LOCAL_SCRATCH`.

On a cluster, point `JABARA_LOCAL_SCRATCH` to the job's local scratch directory on the compute node's own disk, as documented by your site. Home and project directories are usually on NFS or Lustre, and `$TMPDIR` may also sit on a network file system. Verify the mount type on the compute node with `df -T <dir>` or `findmnt -T <dir>`. Use a local file system such as `ext4` or `xfs`, never `nfs`, `lustre`, `tmpfs` (such as `/dev/shm`), or `fuse.*`.

The stage refuses `cold` measurements on network file systems, and its residency check rejects `tmpfs` because pages cannot be dropped there.

The smoke config writes under `data/outputs/` and measures `warm` only.

## report/run_report.py

```bash
uv run python scripts/llm/report/run_report.py config/llm/report/run_report/paper.json
```

Run this stage after all the runs and stages listed in its config finish. It validates their result files and writes the paper's numbers. Each number includes its source result fields.

### Report configuration

The config has these fields.

- `runs`: per training run, the directories of its `train.json` and `compare.json`, and of `resume.json` and
  `overhead.json` if it has those stages; a listed stage must have its result.

  The first run's model is the primary
  model and needs one AdamW and one Muon run, each with all four stages. Another model has at most one run per
  optimizer, and its runs may list `train` and `compare` only.

  The keys of `resume` and `overhead` (`resume-*`,
  `quant-resume-*`, `save-*`, `load-*`, `overhead-*`) come from the runs with those stages; the tables and the pooled
  keys (`setup-*`, `ratio-*`, ...) cover every listed run.
- `vision`: optional; the directories of the vision run's `train.json` and `compare.json`. They are checked like every
  other run's but feed only the four `vision-*` keys, no table and no pooled key.
- `quant_resume_codec`: the quantizer of `quant-resume-codec` and `quant-resume-loss-diff`, extra keys the paper no
  longer cites.
- `page_cache`: the page cache states each `overhead.json` must hold load samples of, exactly. It must list `warm`:
  `["warm", "cold"]` for the paper, `["warm"]` for the smoke runs, which cannot drop pages off Linux.
- `out_dir`: where the files go.

It writes, under `out_dir`:

| file | what it holds |
|---|---|
| `generated/numbers.tex` | `\jbrset{<key>}{<value>}` for each key the paper cites (`in_paper`), the 35 keys of the paper's `NUMBERS-NEEDED.md` |
| `generated/numbers-ja.tex` | Japanese values, same key names, same data, for the paper keys whose value is an English phrase (`setup-models`, `setup-optimizers`, `setup-dtypes`, `setup-cpu`) and for `setup-allocator`, `train-cpu`, and `overhead-cpu`, which `numbers-extra.tex` sets in English; model, optimizer, dtype, CPU, C library, and variable names stay as they are |
| `generated/numbers-extra.tex` | the same as `numbers.tex` for every other key |
| `generated/table-lossless.tex`, `generated/table-lossy.tex` | the body rows of Tables 2 and 3: no rules, one row per line ending in `\\` |
| `numbers.json` | every key and table cell with its printed value, unrounded `number`, unit, format, definition, `formula`, and `fields` (each result file and field it reads); the config, with run directories relative to the output directory; every result file read, with its SHA-256, commit, device, start time, and the committed config file its config equals (`config_file`) |
| `summary.md` | the runs, the vision run, the keys, the tables, and the sources as Markdown tables, after a `Warnings` section when a key's value is a divergence marker |
| `site/data/` | every `BenchReport` of every language-model `compare.json`, unchanged, one file per run, checkpoint, and section, and a `manifest.json` that lists each with `synthetic: false` and a note on how it was measured; no path (see below) |

Every value is computed exactly, from the integers of the result files and the exact fractions of their floats, and
rounded once, by `format_value`:

- percentages, GB, and seconds: one decimal place, half up;
- MB/s: a whole number with thousands separators;
- errors and loss differences (`sci2` and `loss` formats): two significant digits, half up on the decimal value; as
  `$3.1{\times}10^{-4}$` below 1, `0` for exactly zero, and positional from 1 up (59.0388 prints as `59`, 2.236 as
  `2.2`, 12345.6 as `12,000`, 9.95 as `10`, 0.999 as `1.0`);
- counts: exact, with thousands separators, which the paper's checker accepts.

A non-zero value never prints as zero. Where one decimal place or a whole number would give `0.0` or `0`, it prints
with two significant digits, half up (0.0432 s as `0.043`, 0.4 MB/s as `0.40`), and its `numbers.json` entry has
`two_significant_digits: true`. Table cells follow the same rule, and every column of Tables 2 and 3 is a plain
right-aligned `r` column, so a cell such as `0.043` typesets as written.

NaN or infinity stops the report. A diverged lossy resume prints `diverged at step N, after differing by at most X`,
never a bare number, with `number` `null` and `diverged` `true` in `numbers.json`. The paper's sentence for
`quant-resume-maxdiff-log` or `quant-resume-maxdiff-linear` then reads "differed by at most diverged at step 3", so
reword it yourself; the report still exits 0. It names each such key, and whether the paper cites it, in a `Warnings`
section at the top of `summary.md` and a `WARNING` log line, and wraps a cited marker in
`\textcolor{red}{\textbf{...}}` in `numbers.tex`, so the PDF shows it in red, like a missing key; `numbers.json` keeps
the plain text.

The report owns `out_dir`: it writes every file into a new directory beside `out_dir` and then puts that directory in
its place, so `out_dir` holds exactly this report's files. It refuses to touch an `out_dir` that is a symbolic link, or
that exists and is neither empty nor a report's output (a report's `numbers.json` and nothing but `numbers.json`,
`summary.md`, `generated/`, and `site/`).

In the cases below the report keeps the result files, removes `out_dir` (so the copy steps under "Copying the outputs"
cannot pick up an earlier report's numbers), and exits with an error naming each file and the reason:

- a result file is missing or does not validate, its stage left `<stage>.failed.json`, or a file it covers
  (`train.json`, a checkpoint file) changed since it was written;
- the stage's own `failures()` finds anything, such as a NaN loss of a lossless resume;
- a result was measured on a dirty tree (`environment.git_dirty`);
- the results do not all record one commit (`environment.git_commit` of every stage of every run, the vision run's
  included), or the repository lacks that commit. `setup-commit` is that commit, and the `loc-*` keys come from
  `examples/extend/README.md` at that commit (`git show <commit>:<path>`), not from the working tree;
- a result's config, compared as a validated config, not as bytes, equals no config file committed at that commit
  under `config/llm/<stage>/run_<stage>/` (for the vision run, `config/vision/train/run_vision_train/` and
  `config/vision/compare/run_compare/`). The message names the run, the closest committed file, and each field that
  differs. Because the report validates the committed configs as the stages do, the paper's overhead configs need
  `JABARA_LOCAL_SCRATCH` set as it was for the overhead stage;
- a stage read another `train.json` than the run's, or the resume stage ran other codecs than `quant8-linear/1` and
  `quant8-log/1` on other roles than `adam_m` and `adam_v` (and `momentum` for Muon);
- the primary model lacks its AdamW or Muon run or lists a run without `resume` or `overhead`, a model has two runs of
  one optimizer, two runs share a directory name, or two models share a name;
- an `overhead.json` holds load samples of other page cache states than `page_cache`;
- the comparisons, the vision run's included, differ in thread count (`attach`'s in the overhead stage included),
  repeats, spin, CPU model or count, allocator, or candidates per process;
- the overhead results differ in CPU model or count, device, or file system. They need not match the comparisons:
  the overhead stage runs on the machine of the training device, a GPU node for the paper;
- the delta intervals differ, the candidates of a section disagree on a role's raw bytes, a row a cell needs is
  missing, a delta row coded a tensor without a base, a decode failed, a lossless resume diverged, or two codecs tie
  for `ratio-whole-best-codec`.

No option skips a check.

### Keys and cells

`src/jabara_experiments/llm/report_spec.json` is the specification: the paper's `NUMBERS-NEEDED.md` (outside this
repository) as data. Each key has a scope, unit, format, and definition; a definition that changes the meaning
`NUMBERS-NEEDED.md` gives says so with "Amended:". The report refuses to start when a key of the spec has no function
in `report_keys.py` or a function has no key. It also writes copies of keys:

- A `run` key is from the AdamW run of the primary model; `<key>-muon` is the same from its Muon run.
- Each `vision-*` key is the pooled key of the same name without the prefix, computed by the same function over the
  vision run alone. Its provenance in `numbers.json` names the vision `compare.json`, which no other key and no table
  reads.
- When the runs cover several models, every `pooled` and `run` key gets `<key>-<model>` (and `<key>-muon-<model>`) per
  model, from that model's runs only; the model is the last part of its id, in lower case. The tables pool every
  checkpoint of every run.
- `load-seconds-*-cold` exist when `page_cache` lists `cold`.

Two machines measure the numbers: the comparison machine, which `setup-cpu` describes, and the overhead machine, which
`overhead-cpu`, `overhead-device`, and `overhead-filesystem` describe. `machine` in `numbers.json` names the one that
measured a key (`comparison` or `overhead`), or is `null` for a key no machine's speed changes. Every throughput cell
is `comparison`.

The table below is generated from the spec; a test fails when they differ.

<details>
<summary>Show all generated key and cell definitions</summary>

<!-- report-keys -->
| key | file | scope | unit | format | definition |
|---|---|---|---|---|---|
| `setup-models` | `numbers.tex` | pooled | text | `text` | The models of the runs, in the order the report config lists them: the last path component of TrainConfig.model and TrainResult.parameters in millions, with 'random init' for a run that started from random weights (TrainConfig.random_init set). |
| `setup-optimizers` | `numbers.tex` | pooled | text | `text` | The optimizers of the runs (TrainConfig.optimizer: AdamW, Muon), in the order the report config lists them. |
| `setup-num-runs` | `numbers.tex` | pooled | count | `count` | Language-model training runs the report config lists under runs; the vision run is not counted. |
| `setup-num-checkpoints` | `numbers.tex` | pooled | count | `count` | Checkpoints measured: the entries of CompareResult.checkpoints, summed over the runs. |
| `setup-dtypes` | `numbers.tex` | pooled | text | `text` | Dtypes of the tensors as stored in the checkpoint files, per role, from CheckpointComparison.dtypes of every checkpoint, e.g. 'FP32 weights, FP32 Adam moments and FP32 step counters'. |
| `setup-raw-gb` | `numbers.tex` | pooled | GB | `decimal1` | Raw size of every tensor of every checkpoint: the sum of raw_bytes of the zstd/1 rows of the lossless sections, / 1e9. The report refuses when the candidates of a section disagree on a role's raw_bytes. |
| `setup-train-steps` | `numbers-extra.tex` | pooled | steps | `count` | Added: optimizer steps of every language-model training run (TrainConfig.steps of every train.json). The report refuses when the runs differ. |
| `setup-dataset` | `numbers-extra.tex` | pooled | text | `text` | Added: the training text of every language-model run, named by the directory that holds TrainConfig.dataset_path (data/raw/<name>/...), the name as the config records it; the result files record no other name. The report refuses when the runs differ in that name, dataset_url or dataset_sha256. |
| `setup-threads` | `numbers.tex` | global | threads | `count` | Thread count of every jabara bench comparison (BenchReport.environment.threads of every section of every compare.json) and of attach in the save and load measurement (OverheadConfig.threads). The report refuses when they differ. The vision run's comparison is included when the report config names one. |
| `setup-repeats` | `numbers.tex` | global | count | `count` | Timed passes per row of every jabara bench comparison (BenchReport.environment.repeats of every section), each from a process of its own (see setup-candidates-per-process). The report refuses when they differ. The vision run's comparison is included when the report config names one. |
| `setup-cpu` | `numbers.tex` | global, comparison machine | text | `text` | CPU model and logical CPU count of the machine that ran the comparisons (RunEnvironment.cpu_model and cpu_count of every compare.json, and BenchEnvironment.cpu_model and cpu_count of every section). The report refuses when they differ or the model is unknown. Amended: os.cpu_count() counts logical CPUs, so the value says logical CPUs, not cores. The vision run's comparison is included when the report config names one. |
| `setup-spin-ms` | `numbers-extra.tex` | global | ms | `integer` | Added: how long the threads that code each timed pass of every jabara bench comparison were kept busy, untimed, right before it (BenchReport.environment.spin_seconds of every section, * 1000). The report refuses when they differ. The vision run's comparison is included when the report config names one. |
| `setup-candidates-per-process` | `numbers-extra.tex` | global | candidates | `count` | Added: candidates per process of every jabara bench comparison (CompareResult.isolation.candidates_per_process): each timed pass of a section ran in a fresh process of its own with one candidate, in rounds that reverse the candidate order every other round. A process runs one candidate on one checkpoint in one section, with one timed encode and one timed decode per role; before them it spins its pool threads as the pool starts, runs the warm-up on a 64 KiB slice, and runs one untimed encode and one untimed encode and decode round of the role, and each timed pass starts right after its threads spun. The seconds therefore describe a codec in a process that has just done one untimed pass of the same work, not the first save of a fresh process. The report refuses when they differ. The vision run's comparison is included when the report config names one. |
| `setup-allocator` | `numbers-extra.tex` | global | text | `text` | Added: the memory allocator of the comparison processes, as every process reported it (CompareResult.isolation.allocator): glibc malloc with the glibc version on Linux, the macOS system allocator with the macOS version, said to run with its default settings because the processes get no MALLOC_*, GLIBC_TUNABLES or Malloc* variable and no LD_PRELOAD or DYLD_INSERT_LIBRARIES; any of these that was set where the stage ran is named as removed (isolation.removed_variables). On another system it names no allocator and claims no setting. The compare stage refuses to run when ld.so.preload, the loader's system-wide preload list lists a library. numbers-ja.tex holds the same in Japanese. The report refuses when they differ. The vision run's comparison is included when the report config names one. |
| `setup-commit` | `numbers-extra.tex` | global | text | `text` | Git commit of the code that produced every result the report reads (RunEnvironment.git_commit of every stage that every run lists, each from a clean tree: train.json, compare.json, resume.json and overhead.json, and a run that lists train and compare only contributes those two; the vision run, when the config names one, contributes its train.json and compare.json). The report refuses when they disagree or the repository lacks the commit. |
| `setup-os` | `numbers-extra.tex` | global | text | `text` | Added: the operating system of every machine that produced a result (RunEnvironment.platform and machine of every result file the report reads, and BenchEnvironment.platform and machine of every section), as 'Linux 6.8.0 (x86_64, glibc 2.39)': the system, its release up to the first '-', the machine, and the C library when the platform names one. The release stops at the first '-' because a Linux distribution's kernel build number after it differs between machines of one cluster. The report refuses when they differ. |
| `setup-python` | `numbers-extra.tex` | global | text | `text` | Added: the Python version of every result file the report reads (RunEnvironment.python) and of every section (BenchEnvironment.python). The report refuses when they differ. |
| `setup-torch` | `numbers-extra.tex` | global | text | `text` | Added: the PyTorch release of every result file the report reads (RunEnvironment.packages.torch) and of every section that records one (BenchEnvironment.optional_packages.torch), without the local label after '+', which names the build (+cu132, +cpu) and differs between the GPU and CPU machines. The report refuses when the releases differ. |
| `train-cpu` | `numbers-extra.tex` | global, training machine | text | `text` | Added: CPU model and logical CPU count of the machine that ran the train and resume stages (RunEnvironment.cpu_model and cpu_count of every train.json and resume.json, the vision run's train.json included). numbers-ja.tex holds the same in Japanese. The report refuses when they differ or the model is unknown. It need not equal setup-cpu or overhead-cpu. |
| `train-gpu` | `numbers-extra.tex` | global, training machine | text | `text` | Added: the GPU model the train and resume stages ran on (RunEnvironment.device_name of every train.json and resume.json, the vision run's train.json included), or 'none' for the cpu and mps devices (mps is the GPU of the CPU train-cpu names). The report refuses when the devices or GPU names differ. |
| `overhead-cpu` | `numbers-extra.tex` | global, overhead machine | text | `text` | CPU model and logical CPU count of the machine that ran the save and load measurement (RunEnvironment.cpu_model and cpu_count of every overhead.json). numbers-ja.tex holds the same in Japanese. The report refuses when the overhead results differ or the model is unknown. It need not equal setup-cpu: the overhead stage runs on a machine with the training device, which need not be the machine of train-cpu. |
| `overhead-gpu` | `numbers-extra.tex` | global, overhead machine | text | `text` | Added: the GPU model alone of overhead-device (RunEnvironment.device_name of every overhead.json), or 'none' for the cpu and mps devices, to be cited in a sentence. The report refuses when the overhead results differ. |
| `overhead-device` | `numbers-extra.tex` | global, overhead machine | text | `text` | Device the overhead stage trained and restored on, with the GPU name for cuda (RunEnvironment.device and device_name of every overhead.json). The report refuses when the overhead results differ. |
| `overhead-filesystem` | `numbers-extra.tex` | global, overhead machine | text | `text` | File system type of the storage the overhead stage saved to and loaded from (Storage.filesystem of every overhead.json). The report refuses when the overhead results differ. |
| `ratio-whole-best-codec` | `numbers.tex` | pooled | text | `text` | Codec id, among the lossless candidates without a base, with the lowest sum(stored_bytes) / sum(raw_bytes) over every role of every lossless section. The report refuses a tie. |
| `ratio-whole-best` | `numbers.tex` | pooled | % of raw | `decimal1` | Size of ratio-whole-best-codec over every role of every lossless section. |
| `ratio-whole-zstd` | `numbers.tex` | pooled | % of raw | `decimal1` | Size of zstd/1 (level 3) over every role of every lossless section. |
| `ratio-whole-tarzstd` | `numbers-extra.tex` | pooled | % of files | `decimal1` | Added: size of the tar | zstd baseline at level 3, the level of zstd/1 and the level the compare stage times: 100 * sum(stored_bytes) / sum(files_bytes) of the level-3 entry of CheckpointComparison.tar_zstd of every checkpoint. Its denominator is the bytes of the two checkpoint files as saved (model.safetensors and optimizer.pt, headers and pickling included), not the raw tensor bytes of ratio-whole-zstd. The report refuses when a checkpoint has no level-3 entry. |
| `delta-interval` | `numbers.tex` | pooled | steps | `count` | Training steps between a checkpoint and its base: step - base_step of every delta_prev section. The report refuses when they differ. |
| `ratio-weight-delta` | `numbers.tex` | pooled | % of raw | `decimal1` | Size of xor-delta/1 over the weight rows of every delta_prev section (base: the previous checkpoint of the same run, delta-interval steps earlier). |
| `vision-num-checkpoints` | `numbers.tex` | vision | count | `count` | As setup-num-checkpoints for the vision run alone (ResNet-18, SGD with momentum, CIFAR-10): the entries of CompareResult.checkpoints of the report config's vision run. Emitted when the config names a vision run. |
| `vision-ratio-whole-best-codec` | `numbers.tex` | vision | text | `text` | As ratio-whole-best-codec over the vision run's lossless sections alone: the codec id, among the lossless candidates without a base, with the lowest sum(stored_bytes) / sum(raw_bytes) over every role of every lossless section of its compare.json. The report refuses a tie. It may differ from ratio-whole-best-codec. Emitted when the config names a vision run. |
| `vision-ratio-whole-best` | `numbers.tex` | vision | % of raw | `decimal1` | Size of vision-ratio-whole-best-codec over every role of every lossless section of the vision run's compare.json. Emitted when the config names a vision run. |
| `vision-ratio-whole-zstd` | `numbers.tex` | vision | % of raw | `decimal1` | Size of zstd/1 (level 3) over every role of every lossless section of the vision run's compare.json. Emitted when the config names a vision run. |
| `exact-tensors` | `numbers.tex` | pooled | count | `count` | (tensor, lossless codec) pairs whose bytes read back with Archive.read equal the original: the sum of ArchiveCheck.identical over every archive check (each lossless candidate without a base, and each delta candidate against the previous checkpoint) of every checkpoint. |
| `total-tensors` | `numbers.tex` | pooled | count | `count` | (tensor, lossless codec) pairs checked for exact-tensors: the sum of ArchiveCheck.tensors. |
| `resume-steps` | `numbers.tex` | run | steps | `count` | Training steps compared after each resume: ResumeConfig.resume_steps. |
| `resume-maxdiff-hf` | `numbers.tex` | run | loss units | `sci2` | Largest absolute difference of the per-step training loss over the resumed steps between the Hugging Face Trainer run resumed from lossless Jabara archives (attach, default assigner) and the run resumed from the original checkpoint: max_abs of run jabara in hf.diffs. The report refuses a run that diverged. |
| `resume-maxdiff-lightning` | `numbers.tex` | run | loss units | `sci2` | As resume-maxdiff-hf, with JabaraCheckpointIO and PyTorch Lightning: max_abs of run jabara in lightning.diffs. |
| `resume-maxdiff-baseline` | `numbers.tex` | run | loss units | `sci2` | Run-to-run floor: the larger of resume-maxdiff-baseline-hf and resume-maxdiff-baseline-lightning. Amended: the floor is measured per framework and this key is the larger of the two. |
| `resume-maxdiff-baseline-hf` | `numbers-extra.tex` | run | loss units | `sci2` | Largest absolute per-step loss difference over the resumed steps between two Trainer runs resumed from the same original checkpoint: max_abs of run original_b in hf.diffs. |
| `resume-maxdiff-baseline-lightning` | `numbers-extra.tex` | run | loss units | `sci2` | As resume-maxdiff-baseline-hf for Lightning: max_abs of run original_b in lightning.diffs. |
| `resume-finaldiff-hf` | `numbers-extra.tex` | run | loss units | `sci2` | Absolute loss difference at the last resumed step for the run of resume-maxdiff-hf: final_abs of run jabara in hf.diffs. |
| `resume-finaldiff-lightning` | `numbers-extra.tex` | run | loss units | `sci2` | final_abs of run jabara in lightning.diffs. |
| `resume-finaldiff-baseline` | `numbers-extra.tex` | run | loss units | `sci2` | The larger of final_abs of run original_b in hf.diffs and in lightning.diffs. |
| `resume-restored-identical-hf` | `numbers-extra.tex` | run | yes/no | `yesno` | Whether every model and optimizer tensor the Trainer run jabara restored from the lossless archives equals the saved one in dtype, shape and bytes: restored_state.identical of run jabara in hf.runs. |
| `resume-restored-identical-lightning` | `numbers-extra.tex` | run | yes/no | `yesno` | restored_state.identical of run jabara in lightning.runs. |
| `resume-restored-tensors-hf` | `numbers.tex` | run | count | `count` | Model and optimizer tensors compared for resume-restored-identical-hf: restored_state.tensors of run jabara in hf.runs. The report refuses a resume.json whose lossless run jabara restored a tensor that differs from the saved one (restored_state.identical false is a failure of the resume stage's checks), so when this key is emitted all of its tensors are identical to the saved ones and the paper's phrase 'all N restored tensors ... were identical' holds. The tensors are those of the AdamW run of the primary model; the Muon run's count is resume-restored-tensors-hf-muon. |
| `resume-restored-tensors-lightning` | `numbers-extra.tex` | run | count | `count` | restored_state.tensors of run jabara in lightning.runs. |
| `quant-resume-codec` | `numbers-extra.tex` | global | text | `text` | The lossy codec that quant-resume-loss-diff and quant-resume-loss-finaldiff report (an extra key: the paper cites both quantizers, not one): quant_resume_codec of the report config, one of the resume stage's lossy_codecs, coding every role of lossy_roles (adam_m and adam_v; for Muon also momentum). Both quantizers are reported under quant-resume-maxdiff-linear and quant-resume-maxdiff-log. |
| `quant-resume-loss-diff` | `numbers-extra.tex` | run | loss units | `loss` | For the Trainer run resumed from the archive of quant-resume-codec: max_abs of that run in hf.diffs, the largest absolute loss difference over the resumed steps against the run resumed from the original checkpoint; for a run that diverged, 'diverged at step N' with the largest difference before it. Amended: the largest difference over the resumed steps, not the difference at the last step (that is quant-resume-loss-finaldiff). |
| `quant-resume-loss-finaldiff` | `numbers-extra.tex` | run | loss units | `loss` | final_abs of the run of quant-resume-codec in hf.diffs, or the divergence as for quant-resume-loss-diff. |
| `quant-resume-maxdiff-linear` | `numbers.tex` | run | loss units | `loss` | max_abs of run quant8-linear/1 in hf.diffs, or 'diverged at step N' with the largest difference before it. The weights are coded losslessly: the resume stage's lossy arm applies the codec to lossy_roles only. When the value is a divergence marker the paper's sentence, which expects a number, must be reworded: the report keeps the marker (it never prints a number that hides a divergence) and says so in summary.md and in its log. |
| `quant-resume-maxdiff-log` | `numbers.tex` | run | loss units | `loss` | max_abs of run quant8-log/1 in hf.diffs, or 'diverged at step N' with the largest difference before it. The weights are coded losslessly: the resume stage's lossy arm applies the codec to lossy_roles only. When the value is a divergence marker the paper's sentence, which expects a number, must be reworded: the report keeps the marker (it never prints a number that hides a divergence) and says so in summary.md and in its log. |
| `quant-resume-finaldiff-linear` | `numbers-extra.tex` | run | loss units | `loss` | final_abs of run quant8-linear/1 in hf.diffs, or the divergence. |
| `quant-resume-finaldiff-log` | `numbers-extra.tex` | run | loss units | `loss` | final_abs of run quant8-log/1 in hf.diffs, or the divergence. |
| `quant-resume-err-adam-m-linear` | `numbers-extra.tex` | run | tensor units | `sci2` | Largest absolute error the quant8-linear/1 Trainer checkpoint's archives recorded for role adam_m: max_abs_err of role adam_m in the archives of hf.checkpoints arm quant8-linear/1. |
| `quant-resume-err-adam-v-linear` | `numbers-extra.tex` | run | tensor units | `sci2` | As quant-resume-err-adam-m-linear for role adam_v. |
| `quant-resume-err-momentum-linear` | `numbers-extra.tex` | run (muon only) | tensor units | `sci2` | As quant-resume-err-adam-m-linear for role momentum (Muon's momentum_buffer). |
| `quant-resume-err-adam-m-log` | `numbers-extra.tex` | run | tensor units | `sci2` | As quant-resume-err-adam-m-linear for the quant8-log/1 checkpoint. |
| `quant-resume-err-adam-v-log` | `numbers-extra.tex` | run | tensor units | `sci2` | As quant-resume-err-adam-v-linear for the quant8-log/1 checkpoint. |
| `quant-resume-err-momentum-log` | `numbers-extra.tex` | run (muon only) | tensor units | `sci2` | As quant-resume-err-momentum-linear for the quant8-log/1 checkpoint. |
| `save-checkpoint-gb` | `numbers.tex` | run | GB | `decimal1` | Raw size of the tensors of one checkpoint in the save and load measurement: OverheadResult.raw_tensor_bytes / 1e9. |
| `save-stored-percent` | `numbers-extra.tex` | run | % of original | `decimal1` | Added: bytes of the archives a save with attach wrote over the bytes of the files they replace: 100 * (model.safetensors.jbr + optimizer.pt.jbr of a jabara save) / (model.safetensors + optimizer.pt of a plain save), from SaveSample.files of overhead.json. Whole files, archive index included; the other files of the checkpoint are left out because both arms write them alike. The report refuses when the saves of one arm differ in these sizes. |
| `save-seconds-plain` | `numbers.tex` | run, overhead machine | s | `decimal1` | Mean time a Trainer checkpoint save without attach blocks training: save_blocking_seconds.plain.mean. Amended: the time Trainer._save_checkpoint blocks, with the files possibly still in the page cache; save-seconds-plain-durable includes the fsync. |
| `save-seconds-jabara` | `numbers.tex` | run, overhead machine | s | `decimal1` | Mean time the same save with attach blocks training, compression, fsync and verification of the archives included: save_blocking_seconds.jabara.mean. Amended: blocking time, as for save-seconds-plain. |
| `save-seconds-plain-durable` | `numbers-extra.tex` | run, overhead machine | s | `decimal1` | Mean time from the start of a save without attach to the end of an fsync of every file of the checkpoint and of its directory: save_durable_seconds.plain.mean. |
| `save-seconds-jabara-durable` | `numbers-extra.tex` | run, overhead machine | s | `decimal1` | As save-seconds-plain-durable with attach: save_durable_seconds.jabara.mean. |
| `load-seconds-plain` | `numbers.tex` | run, overhead machine | s | `decimal1` | Mean time a resumed Trainer without Jabara spends in its two checkpoint loaders with the checkpoint's files in the page cache: load_seconds.warm.plain.mean. Amended: the warm page cache; load-seconds-plain-cold is the cold one. |
| `load-seconds-jabara` | `numbers.tex` | run, overhead machine | s | `decimal1` | As load-seconds-plain with attach, the restore from the archives included: load_seconds.warm.jabara.mean. Amended: the warm page cache, as for load-seconds-plain. |
| `load-seconds-plain-cold` | `numbers-extra.tex` | run, cold page cache, overhead machine | s | `decimal1` | As load-seconds-plain with the checkpoint's pages dropped from the page cache before each load: load_seconds.cold.plain.mean. Emitted when the report config's page_cache lists cold. |
| `load-seconds-jabara-cold` | `numbers-extra.tex` | run, cold page cache, overhead machine | s | `decimal1` | As load-seconds-jabara with a cold page cache: load_seconds.cold.jabara.mean. Emitted when the report config's page_cache lists cold. |
| `loc-codec` | `numbers.tex` | global | lines | `count` | Non-blank lines of ZlibCodec: the codec_with_params.py row of the checked table in examples/extend/README.md at setup-commit. |
| `loc-schema` | `numbers.tex` | global | lines | `count` | Non-blank lines of ROLES and AdafactorSchema: the custom_schema.py row of the checked table in examples/extend/README.md at setup-commit. |
| `loc-assigner` | `numbers.tex` | global | lines | `count` | Non-blank lines of MomentsLossy: the custom_assigner.py row of the checked table in examples/extend/README.md at setup-commit. |

`table-lossless.tex`: Table 2: lossless codecs over every checkpoint of every run. Rows without a base come from the lossless sections; the delta rows from the delta_prev sections (base: the previous checkpoint of the same run; the first checkpoint of a run has none). The report refuses a delta row with a fallback tensor.

| column | rows | measure | role | unit | format |
|---|---|---|---|---|---|
| weight % | `zstd/1` (lossless), `bytegroup-zstd/1` (lossless), `zipnn/1` (lossless), `xor-delta/1` (delta_prev), `sub-delta/1` (delta_prev) | `size` | weight | % of raw | `decimal1` |
| adam_m % | `zstd/1` (lossless), `bytegroup-zstd/1` (lossless), `zipnn/1` (lossless), `xor-delta/1` (delta_prev), `sub-delta/1` (delta_prev) | `size` | adam_m | % of raw | `decimal1` |
| adam_v % | `zstd/1` (lossless), `bytegroup-zstd/1` (lossless), `zipnn/1` (lossless), `xor-delta/1` (delta_prev), `sub-delta/1` (delta_prev) | `size` | adam_v | % of raw | `decimal1` |
| all % | `zstd/1` (lossless), `bytegroup-zstd/1` (lossless), `zipnn/1` (lossless), `xor-delta/1` (delta_prev), `sub-delta/1` (delta_prev) | `size` | every role | % of raw | `decimal1` |
| encode MB/s | `zstd/1` (lossless), `bytegroup-zstd/1` (lossless), `zipnn/1` (lossless), `xor-delta/1` (delta_prev), `sub-delta/1` (delta_prev) | `encode_mb_per_s` | every role | MB/s | `integer` |
| decode MB/s | `zstd/1` (lossless), `bytegroup-zstd/1` (lossless), `zipnn/1` (lossless), `xor-delta/1` (delta_prev), `sub-delta/1` (delta_prev) | `decode_mb_per_s` | every role | MB/s | `integer` |

`table-lossy.tex`: Table 3: the 8-bit quantizers over every checkpoint of every run (quant8 sections). max err is the largest max_abs_err of the role's rows, in the tensors' own units.

| column | rows | measure | role | unit | format |
|---|---|---|---|---|---|
| weight % | `quant8-linear/1` (quant8), `quant8-log/1` (quant8) | `size` | weight | % of raw | `decimal1` |
| weight max err | `quant8-linear/1` (quant8), `quant8-log/1` (quant8) | `max_abs_err` | weight | tensor units | `sci2` |
| adam_m % | `quant8-linear/1` (quant8), `quant8-log/1` (quant8) | `size` | adam_m | % of raw | `decimal1` |
| adam_m max err | `quant8-linear/1` (quant8), `quant8-log/1` (quant8) | `max_abs_err` | adam_m | tensor units | `sci2` |
| adam_v % | `quant8-linear/1` (quant8), `quant8-log/1` (quant8) | `size` | adam_v | % of raw | `decimal1` |
| adam_v max err | `quant8-linear/1` (quant8), `quant8-log/1` (quant8) | `max_abs_err` | adam_v | tensor units | `sci2` |
<!-- /report-keys -->

</details>

### Copying the outputs

#### Paper

For the paper, copy the `.tex` files into the paper's `generated/` directory and run its checker:

```bash
cp data/outputs/llm/report/paper/generated/*.tex <paper>/generated/
python3 <paper>/scripts/check_numbers.py
```

The checker reads only `numbers.tex` and requires it to define the exact set of keys cited in `main.tex`. To cite another key, set `in_paper` in the spec and add the key to both `NUMBERS-NEEDED.md` and `main.tex` in the paper. The paper does not read `numbers-extra.tex`.

The Japanese paper (`main_ja.tex`) loads `numbers-ja.tex` via `\InputIfFileExists{generated/numbers-ja.tex}{}{}` immediately after loading `numbers.tex`, overriding the four English-phrase paper keys with Japanese values. A paper that also loads `numbers-extra.tex` loads `numbers-ja.tex` after it so `train-cpu` and `overhead-cpu` appear in Japanese as well. Every other key stays identical to the English paper, including divergence markers and the codec IDs in `ratio-whole-best-codec` and `vision-ratio-whole-best-codec`.

#### Site

For the site, `web/scripts/publish_report.py` copies the files under `site/data/` into `web/public/data/` unchanged and deletes measured files from previous publications. It writes `web/public/data/manifest.json` with measured entries first (each tagged with its `compare.json` commit from `numbers.json`) and the synthetic report last. It then fails if any published file contains unexpected fields, absolute paths, host names, job IDs, or email addresses. `tests/web/test_site_data.py` enforces the same check in CI.

```bash
uv run python web/scripts/publish_report.py data/outputs/llm/report/paper
uv run pytest tests/web
```

Only the following site data becomes public:

- Each `BenchReport` file, unchanged: every field of `environment` (jabara, Python, NumPy, and zstandard versions, `optional_packages`, OS and kernel `platform`, CPU architecture `machine`, `cpu_model`, logical CPU count `cpu_count`, `load_average_1m`, `threads`, `repeats`, `warmup_passes`, `chunk_size`) and every row (candidate, role, codec IDs and parameters, byte counts, seconds, errors, flags). Because the results page validates and renders every field, omitting one requires updating `web/`.
- `manifest.json`: per file, its name, title (model name, optimizer, step, section), a note (run directory name, model Hub ID or local directory name only, random init, optimizer, steps, seed, training device, CPU model, threads, repeats, commit, and `compare.json` SHA-256), and a top-level `commit` field holding the same commit.

No site file contains paths, user names, or host names. `numbers.json` and `summary.md`, which belong in the paper repository, store every path relative to the output directory. The report rejects any result directory whose relative path from the output directory contains your user or home directory (for example, results under `/scratch/<user>/` with output inside the repository). Keep both results and report output under one root directory such as `data/outputs/`.
