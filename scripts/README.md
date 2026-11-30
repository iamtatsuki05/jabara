# Scripts

English / [日本語](README_JA.md)

These scripts run the experiments behind the paper. Each is a [Fire](https://github.com/google/python-fire) entry point that
loads one JSON config into a pydantic model and calls one function in `src/jabara_experiments/`, which holds the logic
and its tests. That package is not in the `jabara` wheel. `uv sync` installs its dependencies, the `experiments`
dependency group, by default.

## Running a script

From the repository root:

```bash
uv run python scripts/<pipeline>/<stage>/<script>.py config/<pipeline>/<stage>/<script>/<variant>.json
```

To replace a field of the config, add `--<field>=<value>` after the config path, for example `--device=cpu`. The
result file records the config with the overrides and the git commit, so the run can be reproduced from it.

Each script writes one JSON result file, a pydantic model that is validated when read. It holds the config, the run
environment (package versions, CPU, device, git commit and whether the source differed from it, seed, load average, a
hash of the code), and a `run_key` computed from the config, the environment, and the inputs.

- A run with the same `run_key` finds the file and does nothing.
- A run with another config, environment, or inputs deletes the file, runs again, and writes a new one, so an
  interrupted run leaves no outdated result.
- A result file that does not validate stops the run with an error and is not deleted.

Outputs go under `data/outputs/`, which git ignores. `web/scripts/publish_report.py` copies the measured reports into
the site; see [web/README.md](../web/README.md).

## Pipelines

| directory | what it does |
|---|---|
| [`llm/`](llm/README.md) | fine-tunes a causal LM with AdamW or Muon, compares every codec on its checkpoints, resumes training from Jabara archives, times a `Trainer`'s save and load with Jabara, and writes every number of the paper from these results and the vision comparison |
| [`vision/`](vision/README.md) | trains `resnet18` with SGD and momentum on CIFAR-10 and compares every codec on its checkpoints with the compare stage of `llm/` |
