import math
from collections import OrderedDict
from typing import Any

import numpy as np
import pytest

from jabara.errors import ArchiveFormatError, UnsupportedStateError
from jabara.skeleton import flatten, unflatten
from jabara.types import JSON


def is_tensor(x: object) -> bool:
    return isinstance(x, np.ndarray)


def roundtrip(x: object) -> object:
    skeleton, tensors = flatten(x, is_tensor)
    return unflatten(skeleton, dict(tensors))


def same(a: object, b: object) -> bool:
    """Strict equality: types, key order, nan == nan, and the `_metadata` of an `OrderedDict`."""
    if type(a) is not type(b):
        return False
    if isinstance(a, OrderedDict):
        if hasattr(a, "_metadata") != hasattr(b, "_metadata"):
            return False
        if hasattr(a, "_metadata") and not same(vars(a)["_metadata"], vars(b)["_metadata"]):
            return False
    if isinstance(a, dict):
        assert isinstance(b, dict)
        return (
            list(a) == list(b)
            and all(type(k1) is type(k2) for k1, k2 in zip(a, b, strict=True))
            and all(same(a[k], b[k]) for k in a)
        )
    if isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple))
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float):
        assert isinstance(b, float)
        return (math.isnan(a) and math.isnan(b)) or (a == b and math.copysign(1, a) == math.copysign(1, b))
    return bool(a == b)


def test_optimizer_shaped_state_roundtrips() -> None:
    state = {
        "state": {
            0: {"step": np.array(3.0), "exp_avg": np.zeros((3, 2)), "exp_avg_sq": np.ones((3, 2))},
        },
        "param_groups": [{"lr": 1e-3, "betas": (0.9, 0.999), "amsgrad": True, "params": [0]}],
    }
    skeleton, tensors = flatten(state, is_tensor)
    assert [n for n, _ in tensors] == ["state/0/step", "state/0/exp_avg", "state/0/exp_avg_sq"]
    out = unflatten(skeleton, dict(tensors))
    assert same({k: v for k, v in out.items() if k != "state"}, {k: v for k, v in state.items() if k != "state"})  # type: ignore[attr-defined]
    assert list(out["state"]) == [0]  # type: ignore[index]
    assert out["state"][0]["exp_avg"] is state["state"][0]["exp_avg"]  # type: ignore[index]


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        7,
        "s",
        1.5,
        -0.0,
        {},
        [],
        (),
        (1, (2, [3, (4,)])),
        {"a": 1, "b": [1, 2]},
        {0: "a", 1: "b"},
        {"a": 1, 2: "b", None: 3, True: 4, 1.5: 5},
        {2: "x", 1: "y", 0: "z"},
        {"$t": 1, "$f": 2, "$tuple": 3, "$dict": 4, "$$x": 5, "$": 6, "plain": 7},
        {1: {"$t": "not a tensor"}},
        [math.inf, -math.inf, math.nan],
        {math.nan: 1, math.inf: 2},
        {"k": ({"$dict": [[1, 2]]},)},
        OrderedDict(),
        OrderedDict([("b", 1), ("a", 2), (3, 4)]),
        {"outer": OrderedDict(inner=OrderedDict(x=[1, OrderedDict(y=None)])), "$odict": 1},
        OrderedDict({"$odict": 1, "$t": 2}),
    ],
)
def test_plain_values_roundtrip_exactly(value: object) -> None:
    assert same(roundtrip(value), value)


def test_tensors_are_named_by_path_and_restored_by_identity() -> None:
    a, b = np.zeros(1), np.ones(2)
    skeleton, tensors = flatten({"w": [a, (b,)]}, is_tensor)
    assert skeleton == {"w": [{"$t": "w/0"}, {"$tuple": [{"$t": "w/1/0"}]}]}
    out = unflatten(skeleton, dict(tensors))
    assert out["w"][0] is a
    assert out["w"][1][0] is b


@pytest.mark.parametrize(
    ("value", "path", "type_name"),
    [
        (object(), "<root>", "object"),
        ({"a": [1, {1, 2}]}, "a/1", "set"),
        ({"a": b"bytes"}, "a", "bytes"),
        ([1, 2j], "1", "complex"),
        ({"x": {(1, 2): 3}}, "x/(1, 2)", "tuple"),
    ],
)
def test_unsupported_leaf_names_path_and_type(value: object, path: str, type_name: str) -> None:
    with pytest.raises(UnsupportedStateError) as e:
        flatten(value, is_tensor)
    assert repr(path) in str(e.value)
    assert type_name in str(e.value)


def test_colliding_tensor_names_are_rejected() -> None:
    with pytest.raises(UnsupportedStateError, match="a/0"):
        flatten({"a/0": np.zeros(1), "a": [np.zeros(1)]}, is_tensor)


def test_ordered_dict_holds_tensors_and_keeps_its_type() -> None:
    state = OrderedDict([("weight", np.zeros((3, 2))), ("bias", np.zeros(3))])
    skeleton, tensors = flatten({"model": state}, is_tensor)
    assert [n for n, _ in tensors] == ["model/weight", "model/bias"]
    out = unflatten(skeleton, dict(tensors))
    assert type(out["model"]) is OrderedDict
    assert list(out["model"]) == ["weight", "bias"]


def test_ordered_dict_subclass_is_unsupported() -> None:
    class Mine(OrderedDict[str, int]):
        pass

    with pytest.raises(UnsupportedStateError, match="Mine"):
        flatten(Mine(a=1), is_tensor)


@pytest.mark.parametrize(
    ("skeleton", "path"),
    [
        ({"$dict": 5}, "$dict"),
        ({"a": [{"$tuple": 5}]}, "a/0/$tuple"),
        ({"$odict": 5}, "$odict"),
        ({"$dict": [[1, 2, 3]]}, "$dict/0"),
        ({"$odict": [1]}, "$odict/0"),
        ({"$dict": [[[1], 2]]}, "$dict/0/0"),
        ({"a": {"$odict": [[{"$t": "w"}, 1]]}}, "a/$odict/0/0"),
        ({"$f": []}, "$f"),
        ({"b": {"$f": "big"}}, "b/$f"),
        ({"$x": 1}, "$x"),
        ({"a": {"b": 1, "$$c": {"$x": 2, "d": 3}}}, "a/$$c/$x"),
    ],
)
def test_malformed_skeleton_names_the_path(skeleton: JSON, path: str) -> None:
    with pytest.raises(ArchiveFormatError) as e:
        unflatten(skeleton, {"w": np.zeros(1)})
    assert repr(path) in str(e.value)


def with_metadata(odict: OrderedDict[Any, Any], metadata: object) -> OrderedDict[Any, Any]:
    odict._metadata = metadata  # type: ignore[attr-defined]
    return odict


def module_metadata() -> OrderedDict[str, dict[str, int]]:
    """The shape `nn.Module.state_dict()` gives `_metadata`: module prefix -> {"version": n}, in module order."""
    return OrderedDict([("", {"version": 1}), ("layers.0", {"version": 2}), ("layers.1", {"version": 1})])


@pytest.mark.parametrize(
    "value",
    [
        with_metadata(OrderedDict(w=1), module_metadata()),
        with_metadata(OrderedDict(), OrderedDict()),
        with_metadata(OrderedDict(child=OrderedDict(x=1)), module_metadata()),
        with_metadata(OrderedDict(w=1), None),
        with_metadata(OrderedDict(w=1), {"": {"version": 1, "extra": (1.5, math.nan)}, 3: [None]}),
        with_metadata(OrderedDict(w=1), with_metadata(OrderedDict(a={"$t": 1}), OrderedDict(b=2))),
        {"model": with_metadata(OrderedDict(w=1), module_metadata()), "plain": OrderedDict(w=2)},
        [OrderedDict(a=with_metadata(OrderedDict(b=1), module_metadata())), (OrderedDict(),)],
        OrderedDict({"$metadata": 1, "_metadata": 2}),
    ],
)
def test_ordered_dict_metadata_roundtrips_exactly(value: object) -> None:
    assert same(roundtrip(value), value)


def test_ordered_dict_metadata_is_stored_beside_its_items() -> None:
    skeleton, _ = flatten(with_metadata(OrderedDict(w=1), module_metadata()), is_tensor)
    assert skeleton == {
        "$odict": [["w", 1]],
        "$metadata": {"$odict": [["", {"version": 1}], ["layers.0", {"version": 2}], ["layers.1", {"version": 1}]]},
    }
    skeleton, _ = flatten(OrderedDict(w=1), is_tensor)
    assert skeleton == {"$odict": [["w", 1]]}


def test_ordered_dict_without_metadata_comes_back_without_it() -> None:
    out = roundtrip({"a": OrderedDict(w=1)})
    assert isinstance(out, dict)
    assert not hasattr(out["a"], "_metadata")


def test_other_ordered_dict_attributes_are_not_stored() -> None:
    value = with_metadata(OrderedDict(w=1), module_metadata())
    value.note = "dropped"  # type: ignore[attr-defined]
    out = roundtrip(value)
    assert not hasattr(out, "note")
    assert same(out, with_metadata(OrderedDict(w=1), module_metadata()))


@pytest.mark.parametrize(
    ("metadata", "path", "type_name"),
    [
        (OrderedDict([("", {"version": np.zeros(1)})]), "m/_metadata//version", "ndarray"),
        ({"layer": {"version": object()}}, "m/_metadata/layer/version", "object"),
        ({"layer": {1, 2}}, "m/_metadata/layer", "set"),
        ({"layer": (1, np.zeros(1))}, "m/_metadata/layer/1", "ndarray"),
        ({3: [np.zeros(1)]}, "m/_metadata/3/0", "ndarray"),
        (OrderedDict(a=OrderedDict(b=np.zeros(1))), "m/_metadata/a/b", "ndarray"),
        (np.zeros(1), "m/_metadata", "ndarray"),
    ],
)
def test_metadata_that_is_not_json_is_refused_naming_the_path(metadata: object, path: str, type_name: str) -> None:
    with pytest.raises(UnsupportedStateError) as e:
        flatten({"m": with_metadata(OrderedDict(w=np.ones(1)), metadata)}, is_tensor)
    assert repr(path) in str(e.value)
    assert type_name in str(e.value)


@pytest.mark.parametrize(
    ("skeleton", "path"),
    [
        ({"a": {"$odict": [], "$metadata": {"$t": "w"}}}, "a/$metadata/$t"),
        ({"a": {"$odict": [], "$metadata": [{"x": {"$t": "w"}}]}}, "a/$metadata/0/x/$t"),
        ({"$odict": [], "$metadata": {"$tuple": [{"$t": "w"}]}}, "$metadata/$tuple/0/$t"),
        ({"$odict": [], "$metadata": {"$dict": [[1, {"$t": "w"}]]}}, "$metadata/$dict/0/1/$t"),
        ({"$odict": [], "$metadata": {"$odict": [["k", {"$t": "w"}]]}}, "$metadata/$odict/0/1/$t"),
        ({"$metadata": {}}, "$metadata"),
        ({"$odict": [], "$x": 1}, "$odict"),
        ({"$dict": [], "$metadata": {}}, "$dict"),
    ],
)
def test_malformed_metadata_names_the_path(skeleton: JSON, path: str) -> None:
    with pytest.raises(ArchiveFormatError) as e:
        unflatten(skeleton, {"w": np.zeros(1)})
    assert repr(path) in str(e.value)


def test_tensor_attributes_reach_rebuild_and_are_required() -> None:
    a, b = np.zeros(1), np.ones(1)
    skeleton, tensors = flatten([a, b], is_tensor, lambda t: {"tag": "x"} if t is b else {})
    assert skeleton == [{"$t": "0"}, {"$t": ["1", {"tag": "x"}]}]
    out = unflatten(skeleton, dict(tensors), lambda t, attrs: (t, attrs))
    assert isinstance(out, list)
    assert out[0] is a
    assert out[1][0] is b
    assert out[1][1] == {"tag": "x"}
    with pytest.raises(ArchiveFormatError, match="rebuild"):
        unflatten(skeleton, dict(tensors))
