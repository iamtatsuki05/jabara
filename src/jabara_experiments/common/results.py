"""Result files: one pydantic model per stage, written atomically and validated when read.

A stage is finished when its result file exists, validates, and records the run key the stage computes from its
config and inputs; running the stage again then does nothing.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import TypeVar

from jabara_experiments.common.config import Frozen
from jabara_experiments.common.environment import RunEnvironment

logger = logging.getLogger(__name__)


class RunResult(Frozen):
    """Fields every result file has. `run_key` is a SHA-256 over the config and the inputs of the run."""

    run_key: str
    environment: RunEnvironment


R = TypeVar("R", bound=RunResult)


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
        logger.info("%s: recorded for another config or input; running again", path)
        return None
    logger.info("%s: finished with this config and input; skipping", path)
    return result
