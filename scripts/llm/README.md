# LLM experiments

English / [日本語](README_JA.md)

Five stages. `train/run_train.py` fine-tunes a causal LM and saves checkpoints. Three read its `train.json`:
`compare/run_compare.py` runs every codec on those checkpoints, `resume/run_resume.py` resumes the run from Jabara
archives and from the original checkpoint, and `overhead/run_overhead.py` times a `Trainer`'s checkpoint save and load
with and without Jabara. Each of these four reads one JSON config, writes one JSON result file, and does nothing when
that file already records the same run key. `report/run_report.py` reads the result files of several runs, and of the
vision run of [`vision/`](../vision/README.md) when its config names one, and writes every number the paper prints.
Run them from the repository root.

Configs, under `config/llm/<stage>/<script>/`:

| variant | device | what it is |
|---|---|---|
| `smoke_cpu`, `smoke_cpu_muon` | CPU | a randomly initialised two-layer model with SmolLM2's tokenizer, AdamW or Muon, 6 steps, 3 checkpoints; the four stages take about a minute per optimizer |
| `smollm2_135m_adamw`, `smollm2_135m_muon` | CUDA | the paper's runs of SmolLM2-135M, through all four stages, on one GPU of the lab cluster (RTX 3090) |
| `smollm2_360m_adamw`, `qwen2_5_0_5b_adamw` | CUDA | the paper's runs of the two larger models, through `train` and `compare` only (no `resume` or `overhead` config), on the same GPU |

The report has one config per run list: `smoke_cpu` (both smoke runs and the vision smoke run), `smollm2_135m` (the two
SmolLM2-135M runs, no vision run, so it emits no `vision-*` key), and `paper` (all four paper runs and the vision run
`resnet18_cifar10_sgd`).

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

A chain whose numbers go into the paper runs at one commit, on a clean tree, into empty output directories. The
report refuses results of different commits, and the commit is not part of a stage's run key: a stage whose result
file exists does not run again at a newer commit, so its result keeps the old commit. Delete the output directories
(or choose new ones) before you run a paper chain again at another commit.

### The paper's runs

| model | parameters | Hub revision | license | optimizer | stages |
|---|---|---|---|---|---|
| `HuggingFaceTB/SmolLM2-135M` | 134.5 M | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | Apache-2.0 | AdamW, Muon | train, compare, resume, overhead |
| `HuggingFaceTB/SmolLM2-360M` | 361.8 M | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` | Apache-2.0 | AdamW | train, compare |
| `Qwen/Qwen2.5-0.5B` | 494.0 M | `060db6499f32faf8b98477b0a26969ef7d8b9987` | Apache-2.0 | AdamW | train, compare |
| torchvision `resnet18` (vision run `resnet18_cifar10_sgd`, [`scripts/vision/`](../vision/README.md)) | 11.2 M (11,181,642) | none: trained from random initialisation, no weights downloaded | none | SGD with momentum | train, compare |

The 135M count is `parameters` of a trial run's `train.json`; the other two are `model.safetensors` bytes / 4 of the
same trial run (the report prints the exact `parameters` of each `train.json`). The licenses are those of the model
cards. All three configs train with one recipe: 150 steps, 3 evenly spaced saves, sequence length 256, batch size 8,
learning rate 1e-4, weight decay 0.01, clip norm 1.0, seed 0, FP32, CUDA. A test pins that they differ only in
`model`, `revision`, and `out_dir` (and, for Muon, `optimizer`). The two larger models run through `train` and
`compare` only, to bound GPU hours and disk.

The commands, in the order they run, from the repository root (set `JABARA_LOCAL_SCRATCH` first, see
[Choosing work_dir](#choosing-work_dir)):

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

The vision run (CIFAR-10, 300 steps, 3 saves) runs at the same commit as the language-model runs and its `compare`
with the same `threads` and `repeats`, on the same machine (see [report/run_report.py](#reportrun_reportpy)); the
report reads it for the four `vision-*` keys and for nothing else.

Paper runs use no command-line overrides: the report refuses a result whose config is not a committed config file.
Overrides (`--field=value`, any field of the stage's config) are for exploration and smoke runs.

What a machine must satisfy:

- The working tree is a git checkout, at one commit, with no uncommitted change under `src`, `scripts`, `config`,
  `pyproject.toml`, or `uv.lock`. Each stage records `git rev-parse HEAD` and whether the tree is dirty, and the
  report refuses a dirty tree and results of different commits. A copy of the files (`git archive`, a tarball) has
  no commit, and a copy placed inside another git repository would record that repository's commit; at start every
  stage stops with an error unless the repository's top level (`git rev-parse --show-toplevel`) is the root that holds
  `src/jabara_experiments` and `src/jabara`, and both are tracked at the recorded commit. A git worktree of the
  repository is fine. To bring a commit to a machine that cannot reach the
  repository, make a bundle of a branch at that commit, copy it over, then clone and check out the commit:

  ```bash
  git branch paper-runs <commit> && git bundle create jabara.bundle paper-runs   # where the repository is
  git clone jabara.bundle jabara && cd jabara && git checkout -B main <commit>   # on the machine
  ```

  The clone prints "warning: remote HEAD refers to nonexistent ref, unable to checkout"; that is expected, and
  the `git checkout -B` that follows succeeds.

- `JABARA_LOCAL_SCRATCH` names a directory on the compute node's own disk (`df -T` shows `ext4` or `xfs`), not a
  network file system and not a memory file system (`tmpfs`, `/dev/shm`). The overhead stage refuses the cold page
  cache on a network file system and refuses `tmpfs`; see [Choosing work_dir](#choosing-work_dir). Never assume
  that `$TMPDIR` is such a directory: on a cluster it may be a network file system, so check it with `df -T`.
- GPU memory at the configured batch size and sequence length, as measured in a trial run on a 24 GiB GPU:
  6.1 GiB for SmolLM2-135M, 11.1 GiB for SmolLM2-360M, 14.9 GiB for Qwen2.5-0.5B.
- Disk for the `train` outputs (3 saves per run): one FP32 checkpoint is about 1.6 GB for SmolLM2-135M with AdamW
  (1.2 GB with Muon), 4.3 GB for SmolLM2-360M, and 5.9 GB for Qwen2.5-0.5B, so about 4.8, 3.6, 13, and 18 GB per
  run. `compare` and `overhead` write more on top.
- `compare` times the codecs, so run it on an otherwise idle machine and with the same number of physical cores for
  every run (`threads` is 8 in the configs, and the report refuses runs that differ in it). At `repeats=1` and
  8 cores a trial run took about seven minutes per SmolLM2-135M AdamW checkpoint; the paper's configs use
  `repeats=3`, and the time grows with the checkpoint size (the 360M and 0.5B checkpoints are 2.7 and 3.7 times
  the 135M AdamW one).
- CUDA training is bit-reproducible on the lab cluster's GPU: a trial run did 30 steps of SmolLM2-135M twice, with
  AdamW and with Muon, and got identical losses and identical checkpoint SHA-256 at every save.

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
  GPU model, driver, and library versions. A trial run on the lab cluster's GPU confirmed it for 30-step runs of
  SmolLM2-135M with AdamW and Muon.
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

For every checkpoint it runs these sections. Each section measures its candidates with `jabara.bench.compare`, one
candidate and one timed pass per fresh process, and embeds the processes' reports merged into one `BenchReport`:

| section | tensors | candidates |
|---|---|---|
| `lossless` | every tensor of both files | every registered lossless codec that needs no base |
| `quant8` | every tensor of both files | `quant8-linear/1`, `quant8-log/1` |
| `delta_prev` | every tensor of both files | `xor-delta/1`, `sub-delta/1` against the previous checkpoint |
| `delta_first` | every tensor of both files | `xor-delta/1`, `sub-delta/1` against the first checkpoint |

The first checkpoint has no delta section. The second has only `delta_prev`, because its previous checkpoint is the
first.

Why one candidate per process: candidates that share a `compare` call change each other's times through the memory
allocator, which no process can reset (`DESIGN.md`, "Comparison"). The stage writes the checkpoint's tensors (and
the base checkpoint's, for a delta section) to a file in a temporary directory under `out_dir`, then runs `repeats`
rounds of processes, `python -m jabara_experiments.llm.isolation`. A round runs each candidate once, in the section's
order in even rounds and reversed in odd rounds, as `compare` orders its own rounds, so a drift in the machine's
speed spreads over the candidates. Each process reads the tensors into memory of its own and runs `compare` with
one candidate and `repeats=1`. The processes' allocator keeps its default settings, because a user's save and load
run with them: the processes get none of the variables glibc's allocator (`MALLOC_*`, `GLIBC_TUNABLES`) or the macOS
allocator (`Malloc*`) reads, nor a preload variable (`LD_PRELOAD`, `DYLD_INSERT_LIBRARIES`), whose library could replace
the allocator. The stage refuses to run when `/etc/ld.so.preload` lists a library, which the loader would preload into
every process. `compare.json` records this in
`isolation`: `candidates_per_process` (1), `allocator` as every process reported it (`glibc` with the version
`platform.libc_ver()` gives on Linux, `macOS` with the macOS version for the macOS system allocator, `unknown` on any
other system), and `removed_variables`, the allocator and preload variables that were set where the stage ran. Sizes, `bit_exact`, `max_abs_err`, `decode_error`, and `fallback_tensors` are the same as with one
call for all candidates; the merge refuses processes that disagree on them. The cost is one process start, one read
of the tensors, one untimed encode, and one untimed round per timed pass. A process reads the checkpoint (and, in a
delta section, the base) into memory of its own with plain reads, not a memory map, so its timed passes read resident
memory and take no page fault of the input. While a process runs, the stage holds no tensor: it frees the checkpoint
once the file is written and reads the file back for the archive checks, the bfloat16 cast, and the parameter
errors.

A process gets only these variables of the stage's environment: `PATH` (`jabara.bench` runs `sysctl` to name the CPU
on macOS), `TMPDIR`, `PYTHONPATH` and `LD_LIBRARY_PATH` (so it imports the same code and shared libraries), and the
thread settings `OMP_*`, `KMP_*`, `MKL_*`, `OPENBLAS_*`, `VECLIB_MAXIMUM_THREADS`, and `NUMEXPR_*`, plus
`PYTHONUTF8=1`. No token, allocator or preload variable, or other variable reaches it, and the result records no variable's value. A process that
runs longer than 600 s plus 2 s per MB of the tensors it reads is killed, and the stage stops with an error that names
the candidate, the round, and the limit. On `SIGINT` or `SIGTERM` the stage kills the running process and removes the
temporary directory with the records files before it exits.

Apart from the sections, each checkpoint also gets:

- `archive_checks`: the checkpoint written through `write_archive` with each lossless candidate, and with each delta
  candidate against the previous checkpoint, then every tensor read back with `Archive.read`. `tensors` and
  `identical` count tensors; `errors` names each tensor that read back different or raised.
- `bf16_cast`: the weights cast to bfloat16, then coded by each lossless codec. This is a lossy transformation, not
  a file the training run wrote: each entry says `lossless: false`, carries the cast's `max_abs_err` against the
  FP32 weights, has a `label` that says what it is, and counts `raw_bytes` as the FP32 weight bytes, as the
  `quant8` rows do. It is never part of a section or of a section's totals.
- `tar_zstd`: the baseline. A tar of the two files as saved, `model.safetensors` then `optimizer.pt`, with modification time, owner, and group zeroed, so its bytes depend only on the names and contents of the files. The `zstd` command compresses it at level 3 and at level 19, with `-T<threads>`.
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
- `encode_seconds_all`, `decode_seconds_all`: seconds, one entry per timed pass (`repeats` of them, each from its own
  process, in run order), each the wall time of the codec over every chunk of every tensor of the role on a pool of
  `threads` threads, started right after those threads spun for `environment.spin_seconds`. Chunks are 16 MiB,
  so a tensor smaller than that runs on one thread. `encode_seconds` and `decode_seconds` are the smallest entry.
  `DESIGN.md`, "Comparison", says what these seconds leave out.
- `bit_exact`: the decoded bytes equal the input. `max_abs_err`: the largest absolute error, in the tensor's own
  units, of a lossy row (`null` for a failed decode).
- `fallback_tensors`: tensors a delta candidate coded without a base. It is 0 in every written `compare.json`.

What one process measures: one candidate on one checkpoint in one section, with one timed encode and one timed
decode per role. Before them, the process has spun every pool thread as the pool started, run the warm-up (each of
the candidate's codecs on a 64 KiB slice), and, for the role, one untimed encode and one untimed encode and decode
round; each timed encode and decode then starts right after its threads spun for `environment.spin_seconds`. The
table therefore describes a codec in a process that has just done one untimed pass of the same work, not the first
save of a fresh process. The section's `report.environment` is that of the processes: `repeats` is the number of
processes per candidate, so a row's `repeats` seconds are samples of that one state, one per process, not later passes
of one process; `load_average_1m` is that of the first process, and `optional_packages` lists every package loaded in
any of them. Quote a throughput with the run's `repeats` (each report's `environment.repeats`) and the code it ran
(`environment.git_commit`, `git_dirty`, and `code_sha256`).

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

## The run inside a framework

`resume` and `overhead` train the run of `train.json` inside the Hugging Face `Trainer` and, for `resume`, inside
PyTorch Lightning (`src/jabara_experiments/llm/frameworks.py`): the same model and initial weights, the same
optimizers (one `torch.optim.Optimizer` that steps both of Muon's, so each framework sees one optimizer and
`optimizer.pt` keeps the training stage's `{name: state_dict}` layout), the same gradient clipping, and the same
batch for each step. The batches are pinned to the step number, as in training: the `Trainer` reads them in step
order with its `sequential` sampler and, on resume, skips the batches of the steps it has trained; the Lightning
module draws the batch of step `global_step + 1` itself. Each run records the SHA-256 of every step's `input_ids`,
and the stage fails unless they equal the training stage's batches of the same steps. On the CPU the logged losses
equal `train.json`'s losses bit for bit; `resume.json` records the difference.

## resume/run_resume.py

```bash
uv run python scripts/llm/resume/run_resume.py config/llm/resume/run_resume/smollm2_135m_adamw.json
uv run python scripts/llm/resume/run_resume.py config/llm/resume/run_resume/smollm2_135m_muon.json
```

Each framework trains to `from_step` and saves the state it reached several times, once per arm, each from the same
in-memory state:

| framework | arm | how it is saved |
|---|---|---|
| `Trainer` | `original` | the `Trainer`'s own save (`Trainer._save_checkpoint`, the method `attach` wraps) |
| `Trainer` | `jabara` | the same save with `jabara.hf.attach(trainer, threads=...)`, lossless |
| `Trainer` | each of `lossy_codecs` | `attach(..., allow_lossy=True, assign=...)`: that codec on the roles in `lossy_roles`, the default lossless choice on every other tensor, weights included |
| Lightning | `original` | `Trainer.save_checkpoint` with the default checkpoint IO |
| Lightning | `jabara` | the same call with `JabaraCheckpointIO(threads=...)`, which takes no lossy codec |

`lossy_roles` are named as `jabara.files` names the tensors of `optimizer.pt`: `adam_m`, `adam_v`, and `momentum`
for Muon's `momentum_buffer` (the compare stage reads the same buffers as `muon_momentum`). The paper's configs list
`adam_m` and `adam_v`, and for Muon also `momentum`: every moment the optimizer keeps gets the same codec, and the
weights and `step` stay lossless.

Then a fresh trainer per run resumes to `from_step + resume_steps`: `original_a` and `original_b` from `original`
without Jabara, and every other arm from its own checkpoint with Jabara. `original_a` and `original_b` load the same
files, so their difference is the device's run-to-run floor. `resume.json` holds, per framework (`hf`,
`lightning`):

- `loss_before`, `batch_sha256_before`: steps 1 to `from_step` of the run that saved the checkpoints.
  `saved_state_sha256`: a SHA-256 over every tensor of the model and optimizer state it saved.
- `checkpoints`: per arm, the path, every file with its size and SHA-256, and for an archive per role the codecs,
  sizes, and the largest error the archive recorded.
- `runs`: per resumed run, `loss` (the loss each resumed step logged, steps `from_step + 1` onwards, as `train.json`
  defines it; a NaN or infinite loss is kept and written as the JSON constant `NaN`, `Infinity`, or `-Infinity`,
  which Python's `json` reads back), `batch_sha256`, `read_archives` (every archive the Jabara loaders read during the
  resume, recorded by the stage; empty for a resume from the original files), `loaded_state_sha256` (the state when
  training began, after the load), `restored_state` (that state compared tensor by tensor with the saved one,
  which `original_a` loads: `tensors` compared, the names of the `differing` ones, and `identical`), and
  `optimizer_max_abs_err` (per role, the largest absolute difference between the optimizer state it loaded and the
  one `original_a` loaded).
- `diffs`: every run against `original_a` (`max_abs`, the largest absolute loss difference over the resumed steps;
  `final_abs`, the difference at the last step; `identical_steps`), then `original_a`'s losses, with `loss_before`,
  against `train.json`'s (`against: train_stage`). When either loss is NaN or infinite at some step, the run
  diverged: `diverged_at_step` is the first such step, `max_abs` and `final_abs` are `null`, and
  `max_abs_before_divergence` is the largest difference over the steps before it (`null` when it diverged at its
  first step). After a non-finite step, the `Trainer` logs NaN for every later step: its running loss sum stays NaN.
  Otherwise `diverged_at_step` and
  `max_abs_before_divergence` are `null`.

`expected_bit_reproducible` says whether this run is expected to repeat its numbers bit for bit, from the resume
stage's own device and determinism switches (`train.expected_bit_reproducible` is the training run's).

The paper's numbers come from these fields. Single-valued keys come from the AdamW config, with the Muon config's
value beside them.

- `resume-steps` is `config.resume_steps`.
- `resume-maxdiff-hf` and `resume-maxdiff-lightning` are `max_abs` of `jabara` in `hf.diffs` and `lightning.diffs`,
  cited together with that run's `restored_state.identical`: on a small model a changed tensor can leave every loss
  equal.
- `resume-maxdiff-baseline` is `max_abs` of `original_b`, recorded per framework; the paper quotes the larger.
- `quant-resume-maxdiff-log` and `quant-resume-maxdiff-linear`: both `lossy_codecs` run, and the paper states what
  the data shows for each. The loss difference quoted is `max_abs` of the lossy run in `hf.diffs`, the largest over
  the resumed steps (weights lossless, the codec on `lossy_roles` only); `final_abs` is recorded beside it. A run
  with `diverged_at_step` set has no difference to quote: the key then holds the divergence marker, and the paper's
  sentence must be reworded.
- `resume-restored-tensors-hf` is `restored_state.tensors` of `jabara` in `hf.runs`. The stage's checks refuse a
  `resume.json` in which that run's `restored_state.identical` is false, so the paper's "all N restored tensors were
  identical" holds whenever the key is emitted.

The stage fails, writing `resume.failed.json` instead of `resume.json`, when a loss is NaN or infinite in
`train.json`, before the checkpoint, or in `original_a`, `original_b`, or `jabara` (a lossy run may diverge, and
its `diffs` entry says where), when a step trained on another batch, a run
has the wrong number of steps, a lossless run loaded a state other than the one saved, a lossy run loaded exactly
the saved state, a Jabara checkpoint holds an original `model.safetensors` or `optimizer.pt` or another codec than
its arm says, a role in `lossy_roles` has no tensor, a lossy run's optimizer error after the load (`optimizer_max_abs_err`)
differs from the error its archive recorded for a role in `lossy_roles`, a checkpoint file changed after its save, or a run's name does not match what
it read (`original_a` and `original_b` must read no archive, every other run exactly the archives of the checkpoint
of its name). The checkpoints
stay under `<out_dir>/hf/checkpoints` and `<out_dir>/lightning/checkpoints`. The run is skipped when `resume.json`
records the same `run_key` (config, environment, and the SHA-256 of `train.json`); otherwise `resume.json`,
`resume.failed.json`, and both directories are deleted first. On the CPU every lossless difference is 0.0, and the
tests check it.

## overhead/run_overhead.py

```bash
export JABARA_LOCAL_SCRATCH=/path/to/node-local/dir  # see "Choosing work_dir" below
uv run python scripts/llm/overhead/run_overhead.py config/llm/overhead/run_overhead/smollm2_135m_adamw.json
uv run python scripts/llm/overhead/run_overhead.py config/llm/overhead/run_overhead/smollm2_135m_muon.json
```

A `Trainer` trains `train_steps` steps, then saves the same in-memory state `saves` times per arm into
`<work_dir>/hf`, alternating the order (plain, jabara, jabara, plain, ...). `plain` is the `Trainer`'s own save;
`jabara` is the same save with `attach(trainer, threads=threads)`.

- Save seconds, two per sample. `blocking_seconds` is the wall time of one `Trainer._save_checkpoint` call, the
  method a `Trainer` calls for a checkpoint: the time training waits for the save. Both arms include the `Trainer`'s
  serialisation of the model, optimizer, scheduler, RNG, and trainer state; `jabara` also includes compressing
  `model.safetensors` and `optimizer.pt`, fsyncing and verifying every archive, and deleting the originals.
  `durable_seconds` runs from the same start to the end of an fsync of every file of the checkpoint and of its
  directory, in both arms: the plain `Trainer` returns with its files still in the page cache, while `attach` has
  fsynced its archives, so `durable_seconds` compares saves that are on storage. Each save writes a new checkpoint
  directory (the previous save's was moved aside), and `os.sync()` runs before it, so no sample pays for another's
  writeback. On CUDA each timed call ends with `torch.cuda.synchronize()`.
- Load seconds: a fresh `Trainer` resumes from the last checkpoint of the arm (`jabara` with `attach`) and the two
  loaders `attach` wraps are timed: `_load_from_checkpoint` (`model_seconds`) and `_load_optimizer_and_scheduler`
  (`optimizer_seconds`). With Jabara they include restoring the originals from the archives (written and fsynced
  next to them) and deleting them afterwards. `loads` samples per arm and per `page_cache` state, order alternated.
- Before the samples, one untimed save and one untimed load run per arm, so neither arm's first sample pays for what
  the first call in a process costs.
- Page cache: `warm` reads every file of the checkpoint once before the load; `cold` runs `os.sync()` and drops the
  files' pages with `posix_fadvise(POSIX_FADV_DONTNEED)` (Linux only). `resident_fraction` is the share of the
  files' pages that `mincore(2)` reports cached just before the load. The stage fails on a `warm` sample below 1.0
  and on a `cold` sample above 0.0: a page still cached after the drop means the sample is not cold. `mincore` sees
  only this node's page cache, so on a network file system (NFS, Lustre, GPFS, BeeGFS, CIFS, Ceph, FUSE, and the
  like) a server can still serve the pages from its own cache. There the stage refuses `cold` before it runs. The
  paper's configs measure both states.

`overhead.json` holds every sample (`saves`, `loads`, each with its `order` and `arm`), the summaries
(`save_blocking_seconds[arm]`, `save_durable_seconds[arm]`, `load_seconds[page_cache][arm]`: `samples`, `mean`, sample `stdev`, `min`, `max`), the file
sizes of every saved checkpoint (`saves[i].files`, before and after compression), `raw_tensor_bytes` (the tensors of
`model.safetensors` and `optimizer.pt`), `storage` (the resolved `work_dir` and its mount point, file system type,
and device), and `config.threads`. The paper's `save-checkpoint-gb` is `raw_tensor_bytes / 1e9`,
`save-seconds-plain` and `save-seconds-jabara` are `save_blocking_seconds[arm].mean`, the time the `Trainer`
blocks, quoted with `save_durable_seconds[arm].mean` beside them, `load-seconds-plain` and
`load-seconds-jabara` are `load_seconds[state][arm].mean`, recorded `warm` and `cold` on a node-local `work_dir`, and the `attach` part of `setup-threads` is
`config.threads`. The stage fails, writing `overhead.failed.json`, when a plain save wrote an archive or lacks an
original, a jabara save left an original or lacks an archive, a load restored a state other than the one saved, or
a load's page cache was not in the state its sample names. It is skipped and rerun under the same rule as `resume`.

The timings are only as good as the machine: run the paper's configs on the cluster node, not on a laptop, and quote
`environment` (CPU, GPU, load average) and `storage` with them.

### Choosing work_dir

`overhead.json` goes to `out_dir`; the checkpoints the stage times go to `work_dir`, and `storage` describes that
directory. `$NAME` and `${NAME}` in `work_dir` are replaced by environment variables, and an unset or empty variable
is refused. The paper's configs set `work_dir` to `${JABARA_LOCAL_SCRATCH}/jabara/overhead/<config>`, so they do not
run until you set `JABARA_LOCAL_SCRATCH`; there is no default. On a cluster, choose a directory on a disk of the
compute node itself: the job's local scratch, whose location the site's documentation names. `$TMPDIR` is
not necessarily that directory: on a cluster it may be a network file system, so use it only after `df -T` shows a
local type. Home and project directories are usually NFS or Lustre. Check with `df -T <dir>` (or
`findmnt -T <dir>`) on the compute node: the type should be a local file system such as `ext4` or `xfs` on a local
device, not `nfs`, `lustre`, `tmpfs`, or `fuse.*`. A `tmpfs` directory is refused by the residency check, since its
pages cannot be dropped. The smoke config writes under `data/outputs/` and measures `warm` only.

## report/run_report.py

```bash
uv run python scripts/llm/report/run_report.py config/llm/report/run_report/paper.json
```

Run it after every stage of every run its config lists. It measures nothing: it validates the result files,
computes every number the paper prints from them, and writes them with the result fields each one comes from. The
config:

- `runs`: per training run, the directories of its `train.json` and `compare.json`, and of its `resume.json` and
  `overhead.json` when it has those stages (a run that omits a directory declares that it has no such stage; a
  listed stage must have its result). The first run's model is the primary model: it needs one AdamW run and one
  Muon run, each with all four stages. Another model needs at most one run per optimizer, and its runs may list
  `train` and `compare` only. The keys that come from `resume` and `overhead` (`resume-*`, `quant-resume-*`,
  `save-*`, `load-*`, `overhead-*`) are computed from the runs that have those stages; the tables and the pooled
  keys (`setup-*`, `ratio-*`, ...) cover every listed run.
- `vision`: optional; the directories of the vision run's `train.json` and `compare.json` (the two stages the vision
  pipeline has). Its results are read and checked like every other run's, but they enter no table and no pooled key:
  only the four `vision-*` keys read them. The paper cites those four, so the `paper` config names the run; a config
  that omits `vision` emits no `vision-*` key.
- `quant_resume_codec`: the quantizer of `quant-resume-codec` and `quant-resume-loss-diff`, extra keys the paper no
  longer cites. Both quantizers are reported, under `quant-resume-maxdiff-log` and `quant-resume-maxdiff-linear`,
  which the paper cites.
- `page_cache`: the page cache states every `overhead.json` must hold load samples of, no more and no fewer.
  It must list `warm`. `["warm", "cold"]` for the paper; `["warm"]` for the smoke runs, which cannot drop pages off
  Linux.
- `out_dir`: where the files go.

It writes, under `out_dir`:

| file | what it holds |
|---|---|
| `generated/numbers.tex` | `\jbrset{<key>}{<value>}` for each key the paper cites (`in_paper`), the 35 keys of the paper's `NUMBERS-NEEDED.md` |
| `generated/numbers-ja.tex` | the paper keys whose value is an English phrase (`setup-models`, `setup-optimizers`, `setup-dtypes`, `setup-cpu`) and `setup-allocator`, `train-cpu` and `overhead-cpu`, which `numbers-extra.tex` sets in English, with the same key names and Japanese values computed from the same data: phrases in Japanese, model, optimizer, dtype, CPU, C library, and variable names as they are |
| `generated/numbers-extra.tex` | the same as `numbers.tex` for every other key |
| `generated/table-lossless.tex`, `generated/table-lossy.tex` | the body rows of Tables 2 and 3: no rules, one row per line ending in `\\` |
| `numbers.json` | every key and every table cell with its printed value, its unrounded `number`, unit, format, definition, `formula`, and `fields` (each result file and field it reads); the config, with the run directories relative to the output directory; every result file read, with its SHA-256, commit, device, start time, and the committed config file its config equals (`config_file`) |
| `summary.md` | the runs, the vision run, the keys, the tables, and the sources, as Markdown tables for a reader; a `Warnings` section first when a key's value is a divergence marker |
| `site/data/` | every `BenchReport` of every language-model `compare.json`, unchanged, one file per run, checkpoint, and section, and a `manifest.json` that lists each with `synthetic: false` and a note that says it was measured, on which CPU, with how many threads and repeats, from which run and commit; no path (see below) |

Every value is computed exactly, from the integers of the result files and the exact fractions of their floats, and
rounded once, by `format_value`: one decimal place half up for percentages, GB, and seconds; a whole number with
thousands separators for MB/s; errors and loss differences (`sci2` and `loss` formats) to two significant digits, half up
on the decimal value, as `$3.1{\times}10^{-4}$` below 1, `0` for exactly zero, and in positional notation from 1 up
(59.0388 prints as `59`, 2.236 as `2.2`, 12345.6 as `12,000`, 9.95 as `10`, 0.999 as `1.0`); counts exactly, with thousands separators, which the paper's checker accepts (it reads only the key
names, the `&`, and the `\\`). A diverged lossy resume prints `diverged at step N, after differing by at most X`,
never a bare number, and its `number` in `numbers.json` is `null` and `diverged` is `true`. NaN or infinity stops the
report.

A diverged quantizer run makes the paper's sentence for `quant-resume-maxdiff-log` or `quant-resume-maxdiff-linear`
ungrammatical ("differed by at most diverged at step 3"). The report still writes the marker and then says so: a
`Warnings` section at the top of `summary.md` and a `WARNING` log line name each such key (stating whether the paper
cites it), so that the sentence is reworded. In `numbers.tex` a cited marker is wrapped in `\textcolor{red}{\textbf{...}}`, so the PDF shows it in red, as it shows a missing key; `numbers.json` keeps the plain text. The report still exits 0. The report does not try to word the sentence for either case.

A value that is not zero is never printed as zero. When one decimal place or a whole number would print it as `0.0`
or `0`, it is printed with two significant digits, half up, instead: 0.0432 s prints as `0.043`, and 0.4 MB/s as
`0.40`. Its entry in `numbers.json` then has `two_significant_digits: true`. Exactly zero still prints as `0.0` or
`0`. Table cells follow the same rule: every column of Tables 2 and 3 is a plain right-aligned `r` column, so a cell
such as `0.043` typesets as written. Losses and errors (`sci2`, `loss`) never round a non-zero value to zero, so they need no
such rule.

The report owns `out_dir`. It writes every file into a new directory beside `out_dir` and, once all are written,
puts that directory in the place of `out_dir`, so `out_dir` holds exactly the files of this report. When it refuses,
it removes `out_dir` (the result files stay), so the copy steps below cannot pick up the numbers of an earlier report.
It refuses to touch an `out_dir` that is a symbolic link, or that exists and is neither empty nor a report's output: a
report's `numbers.json` and nothing but `numbers.json`, `summary.md`, `generated/`, and `site/`.

The report writes nothing, removes `out_dir`, and exits with an error that names each file and the reason when:

- a result file is missing, or its stage left `<stage>.failed.json`;
- a result file does not validate, or a file it covers (`train.json`, a checkpoint file) changed since it was written;
- the stage's own `failures()` finds anything in it, such as a NaN loss of a lossless resume;
- it was measured on a dirty tree (`environment.git_dirty`);
- the results do not all record one commit (`environment.git_commit` of every stage of every run, the vision run's
  `train.json` and `compare.json` included), or the repository does not have that commit. The message names each commit and its files, and says how to proceed: run
  every stage of every run at one commit into empty output directories. `setup-commit` is that commit, and the
  `loc-*` keys come from `examples/extend/README.md` as that commit holds it (`git show <commit>:<path>`), not from
  the working tree;
- a result's config, as it records it, equals no config file committed at that commit under
  `config/llm/<stage>/run_<stage>/` (for the vision run, `config/vision/train/run_vision_train/` and
  `config/vision/compare/run_compare/`), compared as validated configs, not as file bytes. A run made with command-line
  overrides or with an uncommitted config file is such a run. The message names the run, the closest committed file,
  and each field that differs. The report validates the committed configs as the stages do, so for the paper's
  overhead configs it needs `JABARA_LOCAL_SCRATCH` set to the value the overhead stage had;
- a stage read another `train.json` than the run's (the vision run's `compare` included), or the resume stage ran other codecs than `quant8-linear/1` and
  `quant8-log/1` on other roles than `adam_m` and `adam_v` (and `momentum` for Muon);
- the primary model lacks its AdamW or Muon run or lists a run without `resume` or `overhead`, a model has two runs
  of one optimizer, two runs share a directory name, or two models share a name;
- an `overhead.json` holds load samples of other page cache states than `page_cache`;
- the comparisons differ in thread count (`attach`'s in the overhead stage included), repeats, spin, CPU model or
  count, allocator, or candidates per process, so their seconds cannot be summed into one table. The vision run's
  comparison is one of these: the paper states one set of measurement conditions (`setup-threads`, `setup-repeats`,
  `setup-cpu`), so a vision `compare.json` measured with other threads or repeats, or on another machine, is refused
  instead of being reported beside the others under conditions the paper does not state;
- the overhead results differ in CPU model or count, device, or file system. They need not match the comparisons:
  the overhead stage runs on the machine of the training device, a GPU node for the paper;
- the delta intervals differ, the candidates of a section disagree on a role's raw bytes, a row a cell needs is
  missing, a delta row coded a tensor without a base, a decode failed, a lossless resume diverged, or two codecs tie
  for `ratio-whole-best-codec`.

No option skips a check. The smoke config, `config/llm/report/run_report/smoke_cpu.json`, lists the smoke runs of
both optimizers. The tests run it on the output of the four smoke stages, which they run with a local model and text
in place of the Hub model and the download. The tests therefore count the configs they ran with as committed, and a
test of the script itself checks that it refuses those runs.

### Keys and cells

`src/jabara_experiments/llm/report_spec.json` is the specification: the paper's `NUMBERS-NEEDED.md`, which lives
outside this repository, as data, with the lead's amendments. Each key has a scope, unit, format, and definition, and
a definition that changes the meaning `NUMBERS-NEEDED.md` gives says so with "Amended:". The report refuses to start
when a key of the spec has no function in `report_keys.py` or a function has no key. It also writes copies of keys:

- A `run` key is from the AdamW run of the primary model; `<key>-muon` is the same from its Muon run.
- The four `vision-*` keys (`vision-num-checkpoints`, `vision-ratio-whole-best-codec`, `vision-ratio-whole-best`,
  `vision-ratio-whole-zstd`) are the pooled keys `setup-num-checkpoints`, `ratio-whole-best-codec`, `ratio-whole-best`,
  and `ratio-whole-zstd` computed by the same functions over the vision run alone. Their provenance in `numbers.json`
  names the vision `compare.json`. The pooled keys and the tables never read it.
- When the runs cover several models, every `pooled` and `run` key gets `<key>-<model>` (and `<key>-muon-<model>`) for
  each model, from that model's runs only, the model being the last part of its id in lower case. The tables pool
  every checkpoint of every run.
- `load-seconds-*-cold` exist when `page_cache` lists `cold`.

Two machines measure the numbers: the one that ran the comparisons, which `setup-cpu` describes, and the one that ran
the overhead stage, which `overhead-cpu`, `overhead-device`, and `overhead-filesystem` describe. In `numbers.json`,
`machine` says which of the two measured a key (`comparison` or `overhead`), and `null` for a key that no machine's
speed changes. Every throughput cell is `comparison`.

The table below is generated from the spec; a test fails when they differ.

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

### Copying the outputs

Into the paper: copy the `.tex` files into the paper's `generated/` directory and run its checker there.

```bash
cp data/outputs/llm/report/paper/generated/*.tex <paper>/generated/
python3 <paper>/scripts/check_numbers.py
```

The checker requires `numbers.tex` to set exactly the keys `main.tex` cites. To cite another key, set `in_paper` in
the spec and add the key to the paper's `NUMBERS-NEEDED.md` and `main.tex` together; `numbers-extra.tex` is not read
by the paper.

The Japanese paper, `main_ja.tex`, reads `numbers-ja.tex` right after `numbers.tex`, so its `\jbrset` replaces the
English text of the four paper keys (the paper cites no `setup-allocator`; a paper that also reads `numbers-extra.tex`
reads `numbers-ja.tex` after it, so that `train-cpu` and `overhead-cpu` are in Japanese too), with `\InputIfFileExists{generated/numbers-ja.tex}{}{}` after the line that reads
`numbers.tex`. Every other key is the same in both papers. That includes the English marker `diverged at step N, ...`
that `quant-resume-maxdiff-log` and `quant-resume-maxdiff-linear` print when the lossy resume diverged, and the codec
ids `ratio-whole-best-codec` and `vision-ratio-whole-best-codec`, which stay as they are. The checker reads only `numbers.tex`.

Into the site: `web/scripts/publish_report.py` copies the report files of `site/data/` into `web/public/data/`
unchanged and removes the measured files of an earlier publication. It writes `web/public/data/manifest.json` with
the measured entries first, each with the commit of its run's `compare.json` from `numbers.json`, and the synthetic
report last. The results page labels each report measured or synthetic. The script then checks every published file
for fields beyond the ones listed below, absolute paths, host names, job ids, and e-mail addresses, and fails on any;
`tests/web/test_site_data.py` runs the same check in CI.

```bash
uv run python web/scripts/publish_report.py data/outputs/llm/report/paper
uv run pytest tests/web
```

What the site data make public, and nothing else:

- Each `BenchReport` file, unchanged: every field of `environment` (the jabara, Python, NumPy, and zstandard
  versions and `optional_packages`; `platform`, the OS and kernel string; `machine`, the CPU architecture;
  `cpu_model`; `cpu_count`, logical CPUs; `load_average_1m`; `threads`; `repeats`; `warmup_passes`; `chunk_size`)
  and every row (candidate, role, codec ids and parameters, byte counts, seconds, errors, flags). The results page
  validates and shows every one of these fields, so none can be left out without changing `web/`.
- `manifest.json`: per file, its name, a title (model name, optimizer, step, section), and a note with the run's
  directory name, the model's Hub id (or, for a local directory, only its name), the random init, the optimizer, the
  steps, the seed, the training device, the CPU model, the threads, the repeats, the commit, and the SHA-256 of the
  run's `compare.json`; and `commit`, the same commit as a field of its own.

No site file holds a path, a user name, or a host name. `numbers.json` and `summary.md`, which go into the paper's
repository, name every path relative to the output directory. The report refuses a result directory whose path
relative to the output directory names your user or home directory (results under `/scratch/<user>/` with the
output in the repository, for example); keep the results and the output under one directory, such as
`data/outputs/`. A test scans every file the report writes for the current user's name, home directory, and host
name.
