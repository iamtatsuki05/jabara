"""A state schema: name the roles of an Adafactor state, whose keys differ from Adam's, and keep them in the archive."""

import tempfile
from pathlib import Path

import numpy as np

from jabara.container import Archive, write_archive
from jabara.schemas import StateSchema
from jabara.skeleton import flatten
from jabara.types import TensorMeta, TensorRecord

ROLES = {"exp_avg_sq_row": "adafactor_row", "exp_avg_sq_col": "adafactor_col", "step": "step"}


class AdafactorSchema(StateSchema):
    def role(self, path: tuple[object, ...]) -> str:
        return ROLES.get(str(path[-1]), "other") if path else "other"


state = {
    "state": {
        0: {"step": np.array([10], "<i8"), "exp_avg_sq_row": np.ones(8, "<f4"), "exp_avg_sq_col": np.ones(4, "<f4")}
    }
}
skeleton, leaves = flatten(state, lambda x: isinstance(x, np.ndarray))
schema = AdafactorSchema()
records = []
for name, leaf in leaves:
    array = np.asarray(leaf)
    meta = TensorMeta(name=name, dtype=str(array.dtype), shape=array.shape, role=schema.role(tuple(name.split("/"))))
    records.append(TensorRecord(meta, array))
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "checkpoint.jbr"
    write_archive(path, records, skeleton=skeleton)
    with Archive.open(path) as archive:
        roles = {name: archive.meta(name).role for name in archive.names()}
assert roles == {
    "state/0/step": "step",
    "state/0/exp_avg_sq_row": "adafactor_row",
    "state/0/exp_avg_sq_col": "adafactor_col",
}
