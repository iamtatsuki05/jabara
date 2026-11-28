"""PyTorch Lightning `CheckpointIO` that stores checkpoints as Jabara archives. See DESIGN.md, "Adapters"."""

from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path
from typing import Any

from fsspec.core import split_protocol
from lightning.pytorch.plugins.io import CheckpointIO

from jabara.assign import Assigner
from jabara.schemas import OptimizerSchema
from jabara.torch import load_state, save_state
from jabara.types import Role


class _CheckpointSchema(OptimizerSchema):
    def role(self, path: tuple[object, ...]) -> Role:
        if path[:2] == ("checkpoint", "state_dict"):
            return "weight"
        return super().role(path)


def _local(path: Any) -> Any:
    """Refuse anything fsspec reads as a URL (`s3://`, `memory://`, `file://`), which Lightning would route to a
    remote filesystem but `save_state` would treat as a relative local path.
    """
    if split_protocol(os.fspath(path))[0] is not None:
        raise ValueError(f"{path}: JabaraCheckpointIO reads and writes local files only; pass a plain path")
    return path


class JabaraCheckpointIO(CheckpointIO):
    """Lossless: `load_checkpoint` returns the dict `save_checkpoint` received, tensors bit for bit.

    The module `state_dict` comes back as an `OrderedDict` with its `_metadata`; other values must be tensors,
    plain JSON values, or dicts, lists and tuples of them, or saving raises `UnsupportedStateError`.
    """

    def __init__(self, *, threads: int | None = None, assign: Assigner | None = None) -> None:
        self.threads = threads
        self.assign = assign

    def save_checkpoint(self, checkpoint: dict[str, Any], path: Any, storage_options: Any | None = None) -> None:
        """Write `checkpoint` to `path` as an archive, creating parent directories. Raises `ValueError` for a URL path,
        `TypeError` if `storage_options` is given, `UnsupportedStateError` for a value Jabara cannot store, and
        `LossyNotAllowedError` if `assign` picks a lossy codec.
        """
        if storage_options is not None:
            raise TypeError("JabaraCheckpointIO.save_checkpoint does not take storage_options")
        path = _local(path)
        state_dict = checkpoint.get("state_dict")
        metadata = None
        if type(state_dict) is OrderedDict:
            checkpoint = {**checkpoint, "state_dict": dict(state_dict)}
            metadata = {k: dict(v) for k, v in getattr(state_dict, "_metadata", {}).items()}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        save_state(
            {"checkpoint": checkpoint, "state_dict_metadata": metadata},
            path,
            schema=_CheckpointSchema(),
            threads=self.threads,
            assign=self.assign,
        )

    def load_checkpoint(self, path: Any, map_location: Any | None = None, weights_only: bool | None = None) -> Any:
        """Return the checkpoint dict that was saved at `path`, with tensors on `map_location` (CPU if None).
        `weights_only` is ignored.
        """
        stored = load_state(_local(path), map_location=map_location or "cpu", threads=self.threads)
        assert isinstance(stored, dict)
        checkpoint = stored["checkpoint"]
        metadata = stored["state_dict_metadata"]
        if metadata is not None:
            state_dict = OrderedDict(checkpoint["state_dict"])
            state_dict._metadata = OrderedDict(metadata)  # type: ignore[attr-defined]
            checkpoint["state_dict"] = state_dict
        return checkpoint

    def remove_checkpoint(self, path: Any) -> None:
        """Delete the file at `path` if it exists."""
        path = _local(path)
        if os.path.exists(path):
            os.remove(path)
