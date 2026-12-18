# Scripts

English / [日本語](README_JA.md)

Run the paper's experiments from the repository root. Install the `experiments` group with `uv sync`. It is included by default.

## Pipelines

- [Language models](llm/README.md). Fine-tune with AdamW or Muon, compare codecs, and resume training from Jabara archives. Measure `Trainer` save and load times with Jabara.
- [Image classification](vision/README.md). Train `resnet18` on CIFAR-10 with momentum SGD. Compare codecs with the same script as the language models.

The report step in `llm/` combines the results from both pipelines to produce the numbers in the paper.

## Running a script

Run every script from the repository root:

```bash
uv run python scripts/<pipeline>/<stage>/<script>.py config/<pipeline>/<stage>/<script>/<variant>.json
```

To override a config field, pass `--<field>=<value>` after the config path, such as `--device=cpu`. The result file records the config with those overrides and the git commit so you can reproduce the run.

Each script writes one JSON result file, defined as a pydantic model and validated when read. The file stores the config, the run environment, and a `run_key`.

The run environment records package versions, CPU, device, git commit, whether the working tree had uncommitted changes, seed, load average, and a hash of the code. The `run_key` is computed from the config, the environment, and the inputs.

- If an existing result file has the same `run_key`, the script skips the run and leaves the file untouched.
- If the config, environment, or inputs differ, the script deletes the existing result file, runs again, and writes a new file. An interrupted run therefore leaves no outdated result behind.
- If an existing result file fails validation, the script stops with an error and leaves the file in place.

Outputs go under `data/outputs/`, which git ignores. `web/scripts/publish_report.py` copies measured reports into the web site. See [web/README.md](../web/README.md) for details.

## Implementation

Each script uses [Fire](https://github.com/google/python-fire) to read one JSON config into a pydantic model. It calls one function in `src/jabara_experiments/`. The experiment code and its tests stay outside the `jabara` wheel.
