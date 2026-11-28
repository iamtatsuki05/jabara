"""Result files: one pydantic model per stage, written atomically and validated when read.

A stage is finished when its result file exists, validates, records the run key of the current run (the config, the
environment's `identity()`: code, package versions, machine, device, and the inputs), and every file it covers still
has the SHA-256 it records. Running the stage again then does nothing. Otherwise the run deletes the old file before
it starts, so an interrupted run leaves no result that describes other inputs.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, TypeAdapter

from jabara_experiments.common.config import Frozen, config_hash
from jabara_experiments.common.environment import RunEnvironment

logger = logging.getLogger(__name__)


class StaleResultError(RuntimeError):
    """A result file names a file whose SHA-256 is no longer the one it records."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(16 << 20):
            h.update(chunk)
    return h.hexdigest()


class RunResult(Frozen):
    """Fields every result file has. `run_key` is what `run_key()` returned for the run."""

    run_key: str
    environment: RunEnvironment

    def covered_files(self) -> dict[Path, str]:
        """The files whose numbers this result holds, with the SHA-256 they had: `read_result` checks them."""
        return {}

    def stale_files(self) -> list[str]:
        """One message per covered file that is missing or whose SHA-256 differs from the recorded one."""
        out = []
        for path, sha256 in self.covered_files().items():
            if not path.is_file():
                out.append(f"{path}: missing")
            elif sha256_file(path) != sha256:
                out.append(f"{path}: SHA-256 differs from the one recorded")
        return out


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


def read_result(path: Path, model: type[R] | TypeAdapter[R]) -> R:
    """The result in `path`, validated as `model` (a result class, or a `TypeAdapter` of a union of them), whose covered files still have their recorded SHA-256. Raises
    `pydantic.ValidationError` for a file that does not match `model` and `StaleResultError` for a covered file that
    is missing or changed."""
    result = (
        model.validate_json(path.read_bytes())
        if isinstance(model, TypeAdapter)
        else model.model_validate_json(path.read_bytes())
    )
    stale = result.stale_files()
    if stale:
        raise StaleResultError(f"{path} no longer describes its inputs:\n" + "\n".join(stale))
    return result


def finished(path: Path, model: type[R], run_key: str) -> R | None:
    """The result in `path` if it records `run_key` and its covered files are unchanged, else `None`, after deleting
    the file: the caller starts a run, and an interrupted run must not leave a result for other inputs. A file that
    does not validate raises instead of being deleted: another version of the harness wrote it, and deleting it is
    the reader's call."""
    if not path.exists():
        return None
    result = model.model_validate_json(path.read_bytes())
    if result.run_key != run_key:
        logger.info("%s: recorded for another config, environment, or input; deleting it and running again", path)
    elif stale := result.stale_files():
        logger.info("%s: %s; deleting it and running again", path, "; ".join(stale))
    else:
        logger.info("%s: finished with this config, environment, and input; skipping", path)
        return result
    path.unlink()
    return None
