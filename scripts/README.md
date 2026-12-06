# Scripts

English / [日本語](README_JA.md)

These scripts run the experiments reported in the paper. Each script is a [Fire](https://github.com/google/python-fire) entry point that loads one JSON config into a pydantic model and calls one function in `src/jabara_experiments/`. That package holds the experiment logic and its tests, and it is not included in the `jabara` wheel. Its dependencies live in the `experiments` dependency group, which `uv sync` installs by default.

## Running a script

Run every script from the repository root:

```bash
uv run python scripts/<pipeline>/<stage>/<script>.py config/<pipeline>/<stage>/<script>/<variant>.json
```

To override a config field, pass `--<field>=<value>` after the config path, such as `--device=cpu`. The result file records the config with those overrides and the git commit so you can reproduce the run.

Each script writes one JSON result file, defined as a pydantic model and validated when read. The file stores the config, the run environment, and a `run_key`. The run environment records package versions, CPU, device, git commit, whether the working tree had uncommitted changes, seed, load average, and a hash of the code. The `run_key` is computed from the config, the environment, and the inputs.

- If an existing result file has the same `run_key`, the script skips the run and leaves the file untouched.
- If the config, environment, or inputs differ, the script deletes the existing result file, runs again, and writes a new file. An interrupted run therefore leaves no outdated result behind.
- If an existing result file fails validation, the script stops with an error and leaves the file in place.

Outputs go under `data/outputs/`, which git ignores. `web/scripts/publish_report.py` copies measured reports into the web site. See [web/README.md](../web/README.md) for details.

## Pipelines

| Directory | Purpose |
|---|---|
| [`llm/`](llm/README.md) | Fine-tunes a causal LM with AdamW or Muon, compares every codec on its checkpoints, resumes training from Jabara archives, measures `Trainer` save and load times with Jabara, and writes every number in the paper from these results and the vision comparison. |
| [`vision/`](vision/README.md) | Trains `resnet18` with SGD and momentum on CIFAR-10 and compares every codec on its checkpoints using the compare stage from `llm/`. |
