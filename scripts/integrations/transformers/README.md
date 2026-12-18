# Causal language modeling with the Hugging Face Trainer

English / [日本語](README_JA.md)

Run [`run_clm.py`](run_clm.py) with `--jabara` to compress every checkpoint the `Trainer` saves. On resume, it restores the compressed checkpoint. The [fenced blocks](../README.md) show the changes to the official Hugging Face causal language modeling example.

## Run

Run from the repository root after `uv sync --group integrations`. These commands fine-tune `HuggingFaceTB/SmolLM2-135M` on WikiText-2 for 20 steps, saving a checkpoint every 10 steps. The `Trainer` selects the device automatically.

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

To resume the Jabara run, add `--resume_from_checkpoint`:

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

Always pass `--jabara` when resuming from a compressed checkpoint. Without it, the `Trainer` finds no `model.safetensors` in the checkpoint directory and exits with `ValueError: Can't find a valid checkpoint at ...`.

## Output directory

With `--jabara`, two files in each `checkpoint-<step>/` directory become archives:

| Without `--jabara` | With `--jabara` |
| --- | --- |
| `model.safetensors` | `model.safetensors.jbr` |
| `optimizer.pt` | `optimizer.pt.jbr` |

Both runs write the same remaining checkpoint files: `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `trainer_state.json`, `scheduler.pt`, `rng_state.pth`, and `training_args.bin`.

The final model saved directly under the output directory, `model.safetensors`, stays uncompressed in both runs because `trainer.save_model()` is not a checkpoint save.

## Source

- Repository: [huggingface/transformers](https://github.com/huggingface/transformers)
- Path: `examples/pytorch/language-modeling/run_clm.py`
- Tag: `v5.19.0`
- Commit: [`c4c4605f961877852b89b97478536bb3a26b6fd1`](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/examples/pytorch/language-modeling/run_clm.py)
- SHA-256 of the upstream file: `51c31563702ccf37c5e2924737725b872c5424cf66140c1c6a5193619ebd843f`
- License: Apache License 2.0, full text in [`LICENSE`](LICENSE). The upstream license header stays at the top of the file. See also [`../THIRD_PARTY.md`](../THIRD_PARTY.md).

`v5.19.0` is the last `transformers` release that includes this file. Upstream removed `examples/pytorch/` in [huggingface/transformers#49357](https://github.com/huggingface/transformers/pull/49357), so the releases pinned in `uv.lock` do not contain it (5.24.1 on Python 3.11 and newer, 5.20.2 on Python 3.10).

The script targets the newest supported Python with 5.24.1, and the tests also run it on Python 3.10 with 5.20.2. Its `check_min_version("4.57.0.dev0")` passes on both.

## Jabara blocks

1. Line 15: modification notice required by Apache License 2.0 section 4(b).
2. Line 70: `import jabara.hf`.
3. Line 247: the `JabaraArguments` dataclass. `--jabara` enables compression, and `--jabara_threads` sets the thread count for compressing and restoring (default: `min(8, CPU count)`).
4. Line 307: passes `JabaraArguments` to the parser as a fourth dataclass.
5. Lines 314 and 319: receives the fourth return value, `jabara_args`, in both the JSON-file and command-line parsing branches.
6. Line 323: with `--jabara`, calls `jabara.hf.check_arguments` to reject unsupported options in the parsed arguments: `--jabara_threads` below 1, `--push_to_hub` with `--hub_strategy checkpoint` or `all_checkpoints`, more than one process outside distributed data-parallel training, and `--save_on_each_node` with more than one process. This check runs before `Trainer(...)` is constructed because `Trainer(...)` creates the Hub repository. `attach` runs the same check.
7. Line 680: with `--jabara`, calls `jabara.hf.attach(trainer, threads=jabara_args.jabara_threads)` after constructing `Trainer` and before training starts.

After blocks 4 and 5, `training_args` remains a plain `TrainingArguments` instance, so `training_args.bin` loads without this script.
