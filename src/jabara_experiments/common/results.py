"""Result files: one pydantic model per stage, written atomically and validated when read.

A stage is finished when its result file exists, validates, and records the run key of the current run: the config,
the environment's `identity()` (code, package versions, machine, device), and the inputs. Running the stage again
then does nothing.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from jabara_experiments.common.config import Frozen, config_hash
from jabara_experiments.common.environment import RunEnvironment

logger = logging.getLogger(__name__)


class RunResult(Frozen):
    """Fields every result file has. `run_key` is what `run_key()` returned for the run."""

    run_key: str
    environment: RunEnvironment


R = TypeVar("R", bound=RunResult)


def run_key(config: BaseModel, environment: RunEnvironment, *inputs: str) -> str:
    """SHA-256 over the config, `environment.identity()`, and `inputs` (digests of the files and tools the run reads).
    A change to any of them makes the stage run again."""
    parts = [config_hash(config), environment.identity(), *inputs]
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def write_result(path: Path, result: RunResult) -> None:
    """Write `result` as JSON to `path` through a temporary file in the same directory, fsynced and renamed, so `path`
    never holds a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(result.model_dump_json(indent=1))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    logger.info("wrote %s", path)


def read_result(path: Path, model: type[R]) -> R:
    """The result in `path`, validated as `model`. Raises `pydantic.ValidationError` for a file that does not match."""
    return model.model_validate_json(path.read_bytes())


def finished(path: Path, model: type[R], run_key: str) -> R | None:
    """The result in `path` if it records `run_key`, else `None`. A file that does not validate raises instead of
    being overwritten: it was written by another version of the harness, and deleting it is the reader's call."""
    if not path.exists():
        return None
    result = read_result(path, model)
    if result.run_key != run_key:
        logger.info("%s: recorded for another config, code, or input; running again", path)
        return None
    logger.info("%s: finished with this config, code, and input; skipping", path)
    return result
