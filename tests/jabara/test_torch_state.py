"""Skeleton and schema behaviour against real torch optimizer and module state."""

from __future__ import annotations

from collections import OrderedDict

import torch

from jabara.schemas import MuonSchema, OptimizerSchema
from jabara.skeleton import flatten, unflatten
from tests.jabara.statecmp import assert_same_state


def is_tensor(x: object) -> bool:
    return isinstance(x, torch.Tensor)


def run(opt: torch.optim.Optimizer, p: torch.nn.Parameter) -> None:
    for _ in range(2):
        p.grad = torch.randn_like(p)
        opt.step()


def state_paths(opt: torch.optim.Optimizer) -> dict[tuple[object, ...], torch.Tensor]:
    return {("state", pid, key): v for pid, entry in opt.state_dict()["state"].items() for key, v in entry.items()}


def test_real_adamw_state_flattens_and_rebuilds() -> None:
    p = torch.nn.Parameter(torch.randn(3, 2))
    opt = torch.optim.AdamW([p], lr=1e-3, amsgrad=True)
    run(opt, p)
    state = opt.state_dict()
    skeleton, tensors = flatten(state, is_tensor)
    assert [n for n, _ in tensors] == [
        "state/0/step",
        "state/0/exp_avg",
        "state/0/exp_avg_sq",
        "state/0/max_exp_avg_sq",
    ]
    out = unflatten(skeleton, dict(tensors))
    assert_same_state(out, state)
    assert out["state"][0]["exp_avg"] is state["state"][0]["exp_avg"]  # type: ignore[index]


def test_module_state_dict_keeps_its_type_and_order() -> None:
    state = torch.nn.Linear(2, 3).state_dict()
    assert type(state) is OrderedDict
    skeleton, tensors = flatten({"model": state}, is_tensor)
    assert [n for n, _ in tensors] == ["model/weight", "model/bias"]
    out = unflatten(skeleton, dict(tensors))
    assert type(out["model"]) is OrderedDict and list(out["model"]) == ["weight", "bias"]  # type: ignore[index]


def test_adamw_paths_map_to_adam_roles() -> None:
    p = torch.nn.Parameter(torch.randn(4))
    opt = torch.optim.AdamW([p], amsgrad=True)
    run(opt, p)
    roles = {path[-1]: OptimizerSchema().role(path) for path in state_paths(opt)}
    assert roles == {"step": "step", "exp_avg": "adam_m", "exp_avg_sq": "adam_v", "max_exp_avg_sq": "adam_vmax"}


def test_sgd_momentum_maps_to_momentum_and_muon_variant() -> None:
    p = torch.nn.Parameter(torch.randn(4))
    opt = torch.optim.SGD([p], lr=0.1, momentum=0.9)
    run(opt, p)
    (path,) = state_paths(opt)
    assert path == ("state", 0, "momentum_buffer")
    assert OptimizerSchema().role(path) == "momentum"
    assert MuonSchema().role(path) == "muon_momentum"


def test_flatten_names_match_schema_paths() -> None:
    p = torch.nn.Parameter(torch.randn(2))
    opt = torch.optim.AdamW([p])
    run(opt, p)
    _, tensors = flatten(opt.state_dict(), is_tensor)
    assert {n.split("/")[-1] for n, _ in tensors} == {"step", "exp_avg", "exp_avg_sq"}
