# LLM experiments

English / [日本語](README_JA.md)

Four stages. `train/run_train.py` fine-tunes a causal LM and saves checkpoints. The other three read its
`train.json`: `compare/run_compare.py` runs every codec on those checkpoints, `resume/run_resume.py` resumes the run
from Jabara archives and from the original checkpoint, and `overhead/run_overhead.py` times a `Trainer`'s checkpoint
save and load with and without Jabara. Each script reads one JSON config, writes one JSON result file, and does
nothing when that file already records the same run key. Run them from the repository root.

Configs, under `config/llm/<stage>/<script>/`:

| variant | device | what it is |
|---|---|---|
| `smoke_cpu` | CPU | a randomly initialised two-layer model with SmolLM2's tokenizer, 6 steps, 3 checkpoints; the four stages take about a minute |
| `smollm2_135m_adamw`, `smollm2_135m_muon` | CUDA | the paper's runs, on one GPU of the lab cluster (RTX 3090) |

```bash
uv run python scripts/llm/train/run_train.py config/llm/train/run_train/smoke_cpu.json
uv run python scripts/llm/compare/run_compare.py config/llm/compare/run_compare/smoke_cpu.json
uv run python scripts/llm/resume/run_resume.py config/llm/resume/run_resume/smoke_cpu.json
uv run python scripts/llm/overhead/run_overhead.py config/llm/overhead/run_overhead/smoke_cpu.json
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
- `quant-resume-codec` and `quant-resume-loss-diff`: both `lossy_codecs` run, and the paper states what the data
  shows for each. The loss difference quoted is `max_abs` of the lossy run in `hf.diffs`, the largest over the
  resumed steps; `final_abs` is recorded beside it. A run with `diverged_at_step` set has no difference to quote:
  the paper says it diverged at that step.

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
compute node itself: the job's local scratch (often `$TMPDIR` or `/local` inside a Slurm job; the site's
documentation names it). Home and project directories are usually NFS or Lustre. Check with `df -T <dir>` (or
`findmnt -T <dir>`) on the compute node: the type should be a local file system such as `ext4` or `xfs` on a local
device, not `nfs`, `lustre`, `tmpfs`, or `fuse.*`. A `tmpfs` directory is refused by the residency check, since its
pages cannot be dropped. The smoke config writes under `data/outputs/` and measures `warm` only.
