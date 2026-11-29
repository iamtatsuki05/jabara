"""The life cycle every stage runs through: `run_stage` decides whether the stage runs at all, and owns its result
file and its failure file."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Generic

from pydantic import BaseModel, TypeAdapter

from jabara_experiments.common import results
from jabara_experiments.common.checkpoints import deterministic_cuda
from jabara_experiments.common.environment import Device, RunEnvironment, run_environment
from jabara_experiments.common.results import R, StaleResultError


@dataclass(frozen=True)
class Stage(Generic[R]):
    """`<name>.json` holds the result, of class `result`. `failures` lists what makes a computed result wrong; such a
    result goes to `<name>.failed.json` instead. `None`: the stage checks nothing after it has computed its result."""

    name: str
    result: type[R]
    failures: Callable[[R], list[str]] | None = None


def run_stage(
    stage: Stage[R],
    cfg: BaseModel,
    out_dir: Path,
    device: Device,
    seed: int | None,
    inputs: Sequence[str],
    compute: Callable[[RunEnvironment, str], R],
) -> R:
    """The result of `stage` for `cfg` in `out_dir`. The run key covers `cfg`, the identity of the environment on
    `device` with `seed`, and `inputs` (see `run_key`). When the result file records that key and its covered files
    are unchanged, it is returned and nothing runs. Otherwise the old result and failure files are deleted and
    `compute(environment, run key)` runs. With `stage.failures`, a result whose covered files changed during the run
    raises `StaleResultError`, and one with failures is written to the failure file and raises `RuntimeError`.

    On `cuda` the determinism switches (`deterministic_cuda`) are set before the environment records them; they stay
    on for the rest of the process."""
    if device == "cuda":
        deterministic_cuda()
    environment = run_environment(device, seed)
    key = results.run_key(cfg, environment, *inputs)
    path, failed = out_dir / f"{stage.name}.json", out_dir / f"{stage.name}.failed.json"
    if (done := results.finished(path, stage.result, key)) is not None:
        return done
    failed.unlink(missing_ok=True)
    result = compute(environment, key)
    if stage.failures is not None:
        if stale := result.stale_files():
            raise StaleResultError("inputs changed during the run:\n" + "\n".join(stale))
        if bad := stage.failures(result):
            results.write_result(failed, result)
            raise RuntimeError(f"{stage.name} failed:\n" + "\n".join(bad))
    results.write_result(path, result)
    return result


def read_input(path: Path, model: type[R] | TypeAdapter[R]) -> tuple[R, str]:
    """The result in `path`, as `read_result` validates it, and the SHA-256 of the file, for the run key."""
    sha256 = results.sha256_file(path)
    return results.read_result(path, model), sha256


def check_environment_unchanged(environment: RunEnvironment) -> None:
    """Raise `RuntimeError` when the environment's identity is no longer the one `environment` recorded."""
    if run_environment(environment.device, environment.seed).identity() != environment.identity():
        raise RuntimeError("the environment changed during the run, a determinism switch or the thread count included")
