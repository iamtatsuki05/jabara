# Causal language modeling with the Hugging Face Trainer

English / [日本語](README_JA.md)

[`run_clm.py`](run_clm.py) is the official Hugging Face causal language modeling example with Jabara added in fenced blocks. With `--jabara`, every checkpoint the `Trainer` saves is compressed, and a resume reads the compressed checkpoint. Without `--jabara`, the script behaves as upstream.

## Source

- Repository: [huggingface/transformers](https://github.com/huggingface/transformers)
- Path: `examples/pytorch/language-modeling/run_clm.py`
- Tag: `v5.19.0`
- Commit: [`c4c4605f961877852b89b97478536bb3a26b6fd1`](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/examples/pytorch/language-modeling/run_clm.py)
- SHA-256 of the upstream file: `51c31563702ccf37c5e2924737725b872c5424cf66140c1c6a5193619ebd843f`
- License: Apache License 2.0, full text in [`LICENSE`](LICENSE). The upstream license header stays at the top of the file. See also [`../THIRD_PARTY.md`](../THIRD_PARTY.md).

`v5.19.0` is the last transformers release that ships this file. Upstream deleted `examples/pytorch/` in [huggingface/transformers#49357](https://github.com/huggingface/transformers/pull/49357), so the releases that `uv.lock` pins (5.24.1 on Python 3.11 and newer, 5.20.2 on Python 3.10) do not contain it. The script targets the newest supported Python with transformers 5.24.1, and the tests also run it on Python 3.10 with transformers 5.20.2. Its own version check, `check_min_version("4.57.0.dev0")`, passes on both pinned releases.

## Jabara blocks

1. Line 15: a notice that this copy is modified, which Apache License 2.0 section 4(b) requires.
2. Line 70: `import jabara.hf`.
3. Line 247: the `JabaraArguments` dataclass with two options. `--jabara` turns compression on. `--jabara_threads` sets the threads that Jabara uses to compress and restore (default: `min(8, CPU count)`).
4. Line 307: the parser takes `JabaraArguments` as a fourth dataclass.
5. Lines 314 and 319: the JSON-file branch and the command-line branch each receive the fourth result, `jabara_args`.
6. Line 323: with `--jabara`, `jabara.hf.check_arguments` refuses unsupported options (`--jabara_threads` below 1, `--push_to_hub` with `--hub_strategy checkpoint` or `all_checkpoints`, more than one process) from the parsed arguments. It runs before the `Trainer` is built, because `Trainer(...)` creates the Hub repository first. `attach` runs the same check.
7. Line 680: with `--jabara`, `jabara.hf.attach(trainer, threads=jabara_args.jabara_threads)` runs after the `Trainer` is built and before training starts.

Blocks 4 and 5 replace three upstream lines and keep them as `# upstream: ` comments. `training_args` stays a plain `TrainingArguments`, so `training_args.bin` loads without this script.

`uv run python scripts/integrations/check_upstream.py` prints the same list from the file.

## Run

Run these commands from the repository root after `uv sync --group integrations`. They fine-tune `HuggingFaceTB/SmolLM2-135M` on WikiText-2 for 20 steps and save a checkpoint every 10 steps. The `Trainer` picks the device.

Without Jabara:

```bash
uv run python scripts/integrations/transformers/run_clm.py \
	--model_name_or_path HuggingFaceTB/SmolLM2-135M \
	--dataset_name Salesforce/wikitext --dataset_config_name wikitext-2-raw-v1 \
	--do_train --block_size 512 --per_device_train_batch_size 4 \
	--max_steps 20 --save_steps 10 --logging_steps 5 --report_to none \
	--output_dir data/outputs/integrations/transformers/run_clm-plain
```

With Jabara, add `--jabara`, and optionally `--jabara_threads`:

```bash
uv run python scripts/integrations/transformers/run_clm.py \
	--model_name_or_path HuggingFaceTB/SmolLM2-135M \
	--dataset_name Salesforce/wikitext --dataset_config_name wikitext-2-raw-v1 \
	--do_train --block_size 512 --per_device_train_batch_size 4 \
	--max_steps 20 --save_steps 10 --logging_steps 5 --report_to none \
	--output_dir data/outputs/integrations/transformers/run_clm-jabara \
	--jabara
```

To resume the Jabara run from a checkpoint, repeat the Jabara command with `--resume_from_checkpoint`:

```bash
uv run python scripts/integrations/transformers/run_clm.py \
	--model_name_or_path HuggingFaceTB/SmolLM2-135M \
	--dataset_name Salesforce/wikitext --dataset_config_name wikitext-2-raw-v1 \
	--do_train --block_size 512 --per_device_train_batch_size 4 \
	--max_steps 20 --save_steps 10 --logging_steps 5 --report_to none \
	--output_dir data/outputs/integrations/transformers/run_clm-jabara \
	--jabara \
	--resume_from_checkpoint data/outputs/integrations/transformers/run_clm-jabara/checkpoint-10
```

Pass `--jabara` whenever you resume from a compressed checkpoint. Without it, the `Trainer` finds no `model.safetensors` in the checkpoint and stops with `ValueError: Can't find a valid checkpoint at ...`.

## Output directory

Each `checkpoint-<step>/` directory holds the files the `Trainer` writes. With `--jabara`, two of them are replaced by archives:

| Without `--jabara` | With `--jabara` |
| --- | --- |
| `model.safetensors` | `model.safetensors.jbr` |
| `optimizer.pt` | `optimizer.pt.jbr` |

Both runs write the same other checkpoint files: `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `trainer_state.json`, `scheduler.pt`, `rng_state.pth`, and `training_args.bin`.

The output directory itself holds the final model as `model.safetensors`, uncompressed in both runs, because `trainer.save_model()` is not a checkpoint save. Next to it are the config and tokenizer files, `train_results.json`, `all_results.json`, `trainer_state.json`, `training_args.bin`, and the model card `README.md`.
