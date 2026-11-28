"""Run configs: a JSON file validated into a frozen pydantic model, as the `fire` entry points under `scripts/` load it."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

M = TypeVar("M", bound=BaseModel)


class Frozen(BaseModel):
    """Base of every config and result model: immutable, unknown fields refused, NaN and infinity kept in JSON."""

    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="constants")


def load_cli_config(config_model: type[M], config_file_path: str | Path, /, **overrides: Any) -> M:
    """Read the JSON object in `config_file_path`, replace the fields named in `overrides` (the `--name=value` flags
    that `fire` passes), and validate the result as `config_model`. Both parameters are positional-only so that no
    override can collide with them: a config field called `model` is an override like any other.

    Raises `TypeError` when the file does not hold a JSON object and `pydantic.ValidationError` for a missing,
    unknown, or invalid field. The result file of a run records the validated config, overrides included.
    """
    raw = json.loads(Path(config_file_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"{config_file_path}: expected a JSON object, got {type(raw).__name__}")
    if overrides:
        logger.info("%s: overriding %s from the command line", config_file_path, ", ".join(sorted(overrides)))
    return config_model.model_validate({**raw, **overrides})


def config_hash(config: BaseModel) -> str:
    """SHA-256 of the config's JSON dump. Two configs hash the same exactly when every field, defaults included, is
    equal."""
    return hashlib.sha256(config.model_dump_json().encode()).hexdigest()
