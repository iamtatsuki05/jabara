from typing import Any

import numpy as np
import pytest

from jabara.schemas import MuonSchema, OptimizerSchema, StateSchema, WeightsSchema
from jabara.skeleton import flatten


def adamw_state() -> dict[str, Any]:
    entry = {
        "step": np.array(2.0),
        "exp_avg": np.zeros(4),
        "exp_avg_sq": np.zeros(4),
        "max_exp_avg_sq": np.zeros(4),
    }
    return {"state": {0: entry}, "param_groups": [{"params": [0], "lr": 1e-3}]}


def test_adamw_paths_map_to_adam_roles() -> None:
    roles = {key: OptimizerSchema().role(("state", 0, key)) for key in adamw_state()["state"][0]}
    assert roles == {"step": "step", "exp_avg": "adam_m", "exp_avg_sq": "adam_v", "max_exp_avg_sq": "adam_vmax"}


def test_sgd_momentum_maps_to_momentum_and_muon_variant() -> None:
    path = ("state", 0, "momentum_buffer")
    assert OptimizerSchema().role(path) == "momentum"
    assert MuonSchema().role(path) == "muon_momentum"
    assert MuonSchema().role(("state", 0, "exp_avg")) == "adam_m"


def test_unknown_and_empty_paths_are_other_and_weights_schema_is_weight() -> None:
    assert OptimizerSchema().role(("state", 0, "mystery")) == "other"
    assert OptimizerSchema().role(("param_groups", 0, 1)) == "other"
    assert OptimizerSchema().role(()) == "other"
    assert WeightsSchema().role(("model", "layer.weight")) == "weight"


def test_flatten_names_match_schema_paths() -> None:
    _, tensors = flatten(adamw_state(), lambda x: isinstance(x, np.ndarray))
    assert {n.split("/")[-1] for n, _ in tensors} == {"step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"}


def test_custom_schema_subclass() -> None:
    class ByParamGroup(StateSchema):
        def role(self, path: tuple[object, ...]) -> str:
            return "weight" if path and path[0] == "model" else "other"

    schema = ByParamGroup()
    assert schema.role(("model", "w")) == "weight"
    assert schema.role(("state", 0)) == "other"
    with pytest.raises(TypeError):
        StateSchema()  # type: ignore[abstract]  # instantiating the abstract base is what is tested
