from __future__ import annotations

import struct
from collections import OrderedDict
from typing import Any

import torch


def raw_bytes(t: torch.Tensor) -> bytes:
    return t.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def assert_same_state(a: Any, b: Any, path: str = "") -> None:
    """Exact equality: same types (Parameter included), key order, tensor dtype, shape, requires_grad, and bits
    (NaN and -0.0 included), and the same `_metadata` on every `OrderedDict` (present on both or on neither)."""
    assert type(a) is type(b), f"{path}: {type(a)} != {type(b)}"
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape, f"{path}: dtype or shape differs"
        assert a.requires_grad == b.requires_grad, f"{path}: requires_grad differs"
        assert raw_bytes(a) == raw_bytes(b), f"{path}: bits differ"
    elif isinstance(a, dict):
        if type(a) is OrderedDict:
            assert hasattr(a, "_metadata") == hasattr(b, "_metadata"), f"{path}: _metadata on one side only"
            if hasattr(a, "_metadata"):
                assert_same_state(a._metadata, b._metadata, f"{path}._metadata")
        assert list(a) == list(b), f"{path}: keys differ"
        for k in a:
            assert_same_state(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"{path}: length differs"
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same_state(x, y, f"{path}/{i}")
    elif isinstance(a, float):
        assert struct.pack("<d", a) == struct.pack("<d", b), f"{path}: {a!r} != {b!r}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"
