"""Split a nested state into a JSON skeleton and flat tensors, and put it back. See DESIGN.md."""

from __future__ import annotations

__all__ = [
    "flatten",
    "unflatten",
]

import math
from collections import OrderedDict
from collections.abc import Callable, Mapping

from jabara.errors import ArchiveFormatError, UnsupportedStateError
from jabara.types import JSON

# A [key, value] item of a $dict or $odict, and a [name, attrs] tensor marker.
_PAIR = 2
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
    non-empty dict of JSON attributes (what `unflatten`'s `rebuild` needs besides the bytes). The `_metadata`
    attribute of an `OrderedDict` (a module `state_dict()` sets one) is stored beside its items; it holds no
    tensors. Other attributes are not stored. Returns the skeleton and the `(name, tensor)` pairs. Raises
    `UnsupportedStateError` for an unsupported type, a subclass of a container type, a tensor in `_metadata`, or
    two tensors with the same name.
    """
    tensors: list[tuple[str, object]] = []
    seen: set[str] = set()

    def walk(x: object, path: tuple[object, ...], *, in_metadata: bool = False) -> JSON:
        if not in_metadata and is_tensor(x):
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
            return [walk(v, (*path, i), in_metadata=in_metadata) for i, v in enumerate(x)]
        if t is tuple:
            assert isinstance(x, tuple)
            return {"$tuple": [walk(v, (*path, i), in_metadata=in_metadata) for i, v in enumerate(x)]}
        if t is dict:
            assert isinstance(x, dict)
            if all(type(k) is str for k in x):
                return {
                    ("$" + k if k.startswith("$") else k): walk(v, (*path, k), in_metadata=in_metadata)
                    for k, v in x.items()
                }
            return {
                "$dict": [[_plain(k, (*path, k)), walk(v, (*path, k), in_metadata=in_metadata)] for k, v in x.items()]
            }
        if t is OrderedDict:
            assert isinstance(x, OrderedDict)
            node: dict[str, JSON] = {
                "$odict": [[_plain(k, (*path, k)), walk(v, (*path, k), in_metadata=in_metadata)] for k, v in x.items()]
            }
            if "_metadata" in vars(x):
                node["$metadata"] = walk(vars(x)["_metadata"], (*path, "_metadata"), in_metadata=True)
            return node
        return _plain(x, path)

    return walk(obj, ()), tensors


def unflatten(
    skeleton: JSON,
    tensors: Mapping[str, object],
    rebuild: Callable[[object, dict[str, JSON]], object] | None = None,
) -> object:
    """Rebuild the nested state from a skeleton and a mapping of tensors by name. A tensor stored with attributes
    becomes `rebuild(tensor, attrs)`, and an `OrderedDict` stored with `$metadata` gets it back as `_metadata`.
    Raises `ArchiveFormatError`, naming the path in the skeleton, for a malformed skeleton, a tensor missing from
    `tensors` or inside `$metadata`, or attributes with no `rebuild`.
    """

    def bad(path: tuple[object, ...], msg: str) -> ArchiveFormatError:
        return ArchiveFormatError(f"malformed skeleton at {_path_str(path)!r}: {msg}")

    def non_finite(value: object, path: tuple[object, ...]) -> float:
        if not isinstance(value, str) or value not in _NON_FINITE:
            raise bad(path, f"unknown float {value!r}")
        return _NON_FINITE[value]

    def key(node: object, path: tuple[object, ...]) -> object:
        # flatten encodes keys as plain leaves; anything else, even a hashable tensor, is not a key it wrote.
        if node is None or type(node) in (bool, int, float, str):
            return node
        if isinstance(node, dict) and list(node) == ["$f"]:
            return non_finite(node["$f"], (*path, "$f"))
        raise bad(path, f"a key must be a plain value, not {type(node).__name__}")

    def items(value: object, path: tuple[object, ...], *, in_metadata: bool) -> list[tuple[object, object]]:
        if not isinstance(value, list):
            raise bad(path, f"expected a list of [key, value] pairs, not {type(value).__name__}")
        out = []
        for i, item in enumerate(value):
            if not isinstance(item, list) or len(item) != _PAIR:
                raise bad((*path, i), "expected a [key, value] pair")
            out.append((key(item[0], (*path, i, 0)), walk(item[1], (*path, i, 1), in_metadata=in_metadata)))
        return out

    def walk(node: object, path: tuple[object, ...], *, in_metadata: bool = False) -> object:
        if isinstance(node, list):
            return [walk(v, (*path, i), in_metadata=in_metadata) for i, v in enumerate(node)]
        if not isinstance(node, dict):
            return node
        if node.keys() == {"$odict", "$metadata"}:
            odict = OrderedDict(items(node["$odict"], (*path, "$odict"), in_metadata=in_metadata))
            vars(odict)["_metadata"] = walk(node["$metadata"], (*path, "$metadata"), in_metadata=True)
            return odict
        if len(node) == 1:
            ((marker, value),) = node.items()
            at = (*path, marker)
            if marker == "$t":
                if in_metadata:
                    raise bad(at, "a tensor inside $metadata")
                name, extra = value if isinstance(value, list) and len(value) == _PAIR else (value, {})
                if not isinstance(name, str) or not isinstance(extra, dict):
                    raise bad(at, f"tensor marker {value!r}")
                if name not in tensors:
                    raise bad(at, f"tensor {name!r} is not in the archive")
                if not extra:
                    return tensors[name]
                if rebuild is None:
                    raise bad(at, f"tensor {name!r} has attributes {extra!r} and no rebuild function was given")
                return rebuild(tensors[name], extra)
            if marker == "$f":
                return non_finite(value, at)
            if marker == "$tuple":
                if not isinstance(value, list):
                    raise bad(at, f"expected a list, not {type(value).__name__}")
                return tuple(walk(v, (*at, i), in_metadata=in_metadata) for i, v in enumerate(value))
            if marker == "$dict":
                return dict(items(value, at, in_metadata=in_metadata))
            if marker == "$odict":
                return OrderedDict(items(value, at, in_metadata=in_metadata))
        out: dict[str, object] = {}
        for k, v in node.items():
            at = (*path, k)
            name = k
            if k.startswith("$"):
                if not k.startswith("$$"):
                    raise bad(at, "unknown marker")
                name = k[1:]
            out[name] = walk(v, at, in_metadata=in_metadata)
        return out

    return walk(skeleton, ())
