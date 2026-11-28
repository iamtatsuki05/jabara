"""PyTorch Lightning `CheckpointIO` that stores checkpoints as Jabara archives. See DESIGN.md, "Adapters"."""

from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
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


def _collect_metadata(node: Any, path: tuple[Any, ...], found: list[dict[str, Any]]) -> None:
    """Record the `_metadata` of every `OrderedDict` under `node` that has one, with its key path."""
    if isinstance(node, dict):
        metadata = getattr(node, "_metadata", None)
        if type(node) is OrderedDict and metadata is not None:
            found.append({"path": list(path), "metadata": {k: dict(v) for k, v in metadata.items()}})
        children: Any = node.items()
    elif isinstance(node, (list, tuple)):
        children = enumerate(node)
    else:
        return
    for key, child in children:
        _collect_metadata(child, (*path, key), found)


def _restore_metadata(checkpoint: dict[str, Any], found: list[dict[str, Any]]) -> None:
    for entry in found:
        node: Any = checkpoint
        for key in entry["path"]:
            node = node[key]
        node._metadata = OrderedDict(entry["metadata"])


def _local(path: Any) -> Any:
    """Refuse anything fsspec reads as a URL (`s3://`, `memory://`, `file://`), which Lightning would route to a
    remote filesystem but `save_state` would treat as a relative local path.
    """
    if split_protocol(os.fspath(path))[0] is not None:
        raise ValueError(f"{path}: JabaraCheckpointIO reads and writes local files only; pass a plain path")
    return path


class JabaraCheckpointIO(CheckpointIO):
    """Lossless: `load_checkpoint` returns the dict `save_checkpoint` received, tensors bit for bit.

    Every `OrderedDict` that carries `_metadata`, wherever it sits in the checkpoint (the module `state_dict`,
    the averaged model of `StochasticWeightAveraging`), comes back with it; other values must be tensors,
    plain JSON values, or dicts, lists and tuples of them, or saving raises `UnsupportedStateError`.
    """

    def __init__(self, *, threads: int | None = None, assign: Assigner | None = None) -> None:
        if threads is not None and threads < 1:
            raise ValueError(f"threads must be at least 1, got {threads}")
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
        metadata: list[dict[str, Any]] = []
        _collect_metadata(checkpoint, (), metadata)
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
        `weights_only` is ignored. Raises `ValueError` if `map_location` is a dict or a callable.
        """
        if map_location is not None and not isinstance(map_location, (str, torch.device)):
            raise ValueError(
                f"map_location must be None, a str or a torch.device, not {type(map_location).__name__}; "
                "JabaraCheckpointIO does not support dict or callable forms"
            )
        stored = load_state(_local(path), map_location=map_location or "cpu", threads=self.threads)
        assert isinstance(stored, dict)
        checkpoint = stored["checkpoint"]
        _restore_metadata(checkpoint, stored["state_dict_metadata"])
        return checkpoint

    def remove_checkpoint(self, path: Any) -> None:
        """Delete the file at `path` if it exists."""
        path = _local(path)
        if os.path.exists(path):
            os.remove(path)
