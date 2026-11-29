# Scripts

English / [日本語](README_JA.md)

The experiments behind the paper. Each script is a thin [Fire](https://github.com/google/python-fire) entry point:
it loads one JSON config into a pydantic model and calls one function in `src/jabara_experiments/`, where the logic
and its tests live. That package is not part of the `jabara` wheel. Its dependencies are the `experiments`
dependency group, which `uv sync` installs by default.

## Running a script

From the repository root:

```bash
uv run python scripts/<pipeline>/<stage>/<script>.py config/<pipeline>/<stage>/<script>/<variant>.json
```

A flag `--<field>=<value>` after the config path replaces that field, for example `--device=cpu`. The result file
records the config the run used, overrides included, so a run is reproducible from its result file and the git
commit recorded in it.

Each script writes one JSON result file, a pydantic model that is validated when read. It holds the config, the run
environment (package versions, CPU, device, git commit and whether the source differed from it, seed, load
average, a hash of the code), and a `run_key` computed from the config, the environment, and the inputs. A second
run with the same `run_key` finds the file and does nothing; a run with another config, environment, or inputs
deletes the file first, runs again, and writes a new one, so an interrupted run leaves no outdated result. A result
file that does not validate stops the run with an error instead of being deleted.

Outputs go under `data/outputs/`, which git ignores. Results that the paper reads are committed under `results/`
by a later change.

## Pipelines

| directory | what it does |
|---|---|
| [`llm/`](llm/README.md) | fine-tunes a causal LM with AdamW or Muon, compares every codec on its checkpoints, resumes it from Jabara archives, times a `Trainer`'s save and load with Jabara, and writes every number of the paper from the results, those of the vision run's comparison included |
| [`vision/`](vision/README.md) | trains `resnet18` with SGD and momentum on CIFAR-10 and compares every codec on its checkpoints with the same compare stage as `llm/` |
