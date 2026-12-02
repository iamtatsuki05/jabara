"""Write the archives of this directory that Windows cannot write: `zipnn.pt.jbr`, coded with `zipnn/1` (zipnn has no
Windows wheel), and `deep-skeleton.jbr`, whose skeleton is deeper than `write_archive` accepts on Windows. Run on Linux
or macOS with zipnn installed: `python tests/jabara/data/make_archives.py`. `test_data_archives.py` checks that this
script still writes them."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from pydantic import JsonValue

from jabara.assign import CodecChoice, UniformAssigner
from jabara.container import write_archive
from jabara.types import TensorMeta, TensorRecord

HERE = Path(__file__).parent
#: Deeper than the 97 levels that `write_archive` accepts on Windows, within the 199 it accepts elsewhere.
DEEP = 150
#: The zipnn that wrote `zipnn.pt.jbr`; another release may code the same tensor into other bytes.
ZIPNN_VERSION = "0.5.4"


def nested(depth: int) -> JsonValue:
    value: JsonValue = 0
    for _ in range(depth):
        value = [value]
    return value


def write_zipnn(path: Path) -> None:
    import torch

    from jabara.schemas import WeightsSchema
    from jabara.torch import save_state

    weight = torch.arange(64, dtype=torch.float32).reshape(8, 8) / 7
    save_state(
        {"weight": weight}, path, schema=WeightsSchema(), assign=UniformAssigner(CodecChoice(codec_id="zipnn/1"))
    )


def write_deep(path: Path) -> None:
    data = np.arange(16, dtype="<f4").tobytes()
    record = TensorRecord(TensorMeta(name="w", dtype="float32", shape=(16,)), data)
    write_archive(path, [record], skeleton=nested(DEEP))


WRITERS = {"zipnn.pt.jbr": write_zipnn, "deep-skeleton.jbr": write_deep}

if __name__ == "__main__":
    for name in sys.argv[1:] or WRITERS:
        WRITERS[name](HERE / name)
