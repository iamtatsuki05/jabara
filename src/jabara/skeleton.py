"""Split a nested state into a JSON skeleton and flat tensors, and put it back. See DESIGN.md."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Mapping
from typing import Any

from jabara.errors import ArchiveFormatError, UnsupportedStateError
from jabara.types import JSON

_NON_FINITE = {"inf": math.inf, "-inf": -math.inf, "nan": math.nan}


def _path_str(path: tuple[object, ...]) -> str:
    return "/".join(str(p) for p in path) or "<root>"


def _unsupported(path: tuple[object, ...], obj: object) -> UnsupportedStateError:
    return UnsupportedStateError(
        f"cannot store {type(obj).__module__}.{type(obj).__qualname__} at {_path_str(path)!r}"
    )


def _plain(obj: object, path: tuple[object, ...]) -> JSON:
    # Exact type checks: subclasses (IntEnum, namedtuple) would not round-trip to the same type.
    t = type(obj)
    if obj is None or t is bool or t is int or t is str:
        return obj
    if t is float:
        assert isinstance(obj, float)
        if math.isfinite(obj):
            return obj
        return {"$f": "nan" if math.isnan(obj) else ("inf" if obj > 0 else "-inf")}
    raise _unsupported(path, obj)


def flatten(
    obj: object, is_tensor: Callable[[object], bool], attrs: Callable[[object], dict[str, JSON]] | None = None
) -> tuple[JSON, list[tuple[str, object]]]:
    """Split a nested state into a JSON skeleton and its tensors. A leaf for which `is_tensor` is true becomes
    `{"$t": name}`, with the path joined by `/` as its name, or `{"$t": [name, attrs]}` when `attrs` gives it a
    non-empty dict of JSON attributes (what `unflatten`'s `rebuild` needs besides the bytes). Returns the
    skeleton and the `(name, tensor)` pairs. Raises `UnsupportedStateError` for an unsupported type, a subclass
    of a container type, or two tensors with the same name.
    """
    tensors: list[tuple[str, object]] = []
    seen: set[str] = set()

    def walk(x: object, path: tuple[object, ...]) -> JSON:
        if is_tensor(x):
            name = "/".join(str(p) for p in path)
            if name in seen:
                raise UnsupportedStateError(
                    f"two tensors share the name {name!r}; keys must differ once joined with '/'"
                )
            seen.add(name)
            tensors.append((name, x))
            extra = attrs(x) if attrs is not None else {}
            return {"$t": [name, extra] if extra else name}
        t = type(x)
        if t is list:
            assert isinstance(x, list)
            return [walk(v, (*path, i)) for i, v in enumerate(x)]
        if t is tuple:
            assert isinstance(x, tuple)
            return {"$tuple": [walk(v, (*path, i)) for i, v in enumerate(x)]}
        if t is dict:
            assert isinstance(x, dict)
            if all(type(k) is str for k in x):
                return {("$" + k if k.startswith("$") else k): walk(v, (*path, k)) for k, v in x.items()}
            return {"$dict": [[_plain(k, (*path, k)), walk(v, (*path, k))] for k, v in x.items()]}
        if t is OrderedDict:
            assert isinstance(x, OrderedDict)
            return {"$odict": [[_plain(k, (*path, k)), walk(v, (*path, k))] for k, v in x.items()]}
        return _plain(x, path)

    return walk(obj, ()), tensors


def unflatten(
    skeleton: JSON,
    tensors: Mapping[str, object],
    rebuild: Callable[[object, dict[str, JSON]], object] | None = None,
) -> object:
    """Rebuild the nested state from a skeleton and a mapping of tensors by name. A tensor stored with attributes
    becomes `rebuild(tensor, attrs)`. Raises `ArchiveFormatError` for a malformed skeleton, a tensor missing from
    `tensors`, or attributes with no `rebuild`.
    """

    def bad(msg: str) -> ArchiveFormatError:
        return ArchiveFormatError(f"malformed skeleton: {msg}")

    def walk(node: Any) -> object:
        if isinstance(node, list):
            return [walk(v) for v in node]
        if not isinstance(node, dict):
            return node
        if len(node) == 1:
            ((key, value),) = node.items()
            if key == "$t":
                name, extra = value if isinstance(value, list) and len(value) == 2 else (value, {})
                if not isinstance(name, str) or not isinstance(extra, dict):
                    raise bad(f"tensor marker {value!r}")
                if name not in tensors:
                    raise bad(f"tensor {name!r} is not in the archive")
                if not extra:
                    return tensors[name]
                if rebuild is None:
                    raise bad(f"tensor {name!r} has attributes {extra!r} and no rebuild function was given")
                return rebuild(tensors[name], extra)
            if key == "$f":
                if value not in _NON_FINITE:
                    raise bad(f"unknown float {value!r}")
                return _NON_FINITE[value]
            if key == "$tuple":
                return tuple(walk(v) for v in value)
            if key == "$dict":
                return {walk(k): walk(v) for k, v in value}
            if key == "$odict":
                return OrderedDict((walk(k), walk(v)) for k, v in value)
        out: dict[str, object] = {}
        for k, v in node.items():
            if k.startswith("$"):
                if not k.startswith("$$"):
                    raise bad(f"unknown marker {k!r}")
                k = k[1:]
            out[k] = walk(v)
        return out

    return walk(skeleton)
