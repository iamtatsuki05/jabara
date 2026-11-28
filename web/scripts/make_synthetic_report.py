"""Write web/public/data/bench-synthetic.json: jabara.bench.compare on a small synthetic checkpoint.

Run from the repository root: uv run python web/scripts/make_synthetic_report.py
Every candidate applies one codec to the float tensors; the int64 step counter takes the default codec. The tensors
are seeded random numbers shaped like a small model and its AdamW state, and the base is the same weights one
step earlier. They are not a trained checkpoint, so the sizes say nothing about real checkpoints. The times are
those of the machine that ran the script.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from jabara.assign import Assigner, CodecChoice, DefaultAssigner, UniformAssigner
from jabara.bench import compare
from jabara.types import TensorMeta, TensorRecord

OUT = Path(__file__).resolve().parents[1] / "public" / "data" / "bench-synthetic.json"
SHAPES = {"embed": (2048, 256), "attn": (256, 1024), "mlp": (256, 1024)}


def record(name: str, role: str, values: np.ndarray, dtype: str = "float32") -> TensorRecord:
    meta = TensorMeta(name=name, dtype=dtype, shape=tuple(values.shape), role=role)
    return TensorRecord(meta, np.ascontiguousarray(values.astype("<f4" if dtype == "float32" else "<i8")))


def checkpoint(
    rng: np.random.Generator, previous: dict[str, np.ndarray] | None
) -> tuple[list[TensorRecord], dict[str, np.ndarray]]:
    records: list[TensorRecord] = []
    weights: dict[str, np.ndarray] = {}
    for key, shape in SHAPES.items():
        if previous is None:
            w = rng.standard_normal(shape) * 0.02
        else:
            w = previous[key] + rng.standard_normal(shape) * 1e-4
        weights[key] = w.astype(np.float32)
        records.append(record(f"weights/{key}", "weight", weights[key]))
        records.append(record(f"state/{key}/exp_avg", "adam_m", rng.standard_normal(shape) * 1e-3))
        records.append(record(f"state/{key}/exp_avg_sq", "adam_v", (rng.standard_normal(shape) * 1e-3) ** 2))
    records.append(record("state/step", "step", np.array([1000]), dtype="int64"))
    return records, weights


def main() -> None:
    rng = np.random.default_rng(0)
    base_records, base_weights = checkpoint(rng, None)
    records, _ = checkpoint(rng, base_weights)
    fallback = CodecChoice(codec_id="bytegroup-zstd/1")
    candidates: dict[str, Assigner] = {
        "raw/1": UniformAssigner(CodecChoice(codec_id="raw/1")),
        "zstd/1": UniformAssigner(CodecChoice(codec_id="zstd/1")),
        "bytegroup-zstd/1": DefaultAssigner(),
        "xor-delta/1": UniformAssigner(CodecChoice(codec_id="xor-delta/1", fallback=fallback)),
        "sub-delta/1": UniformAssigner(CodecChoice(codec_id="sub-delta/1", fallback=fallback)),
        "quant8-linear/1": UniformAssigner(CodecChoice(codec_id="quant8-linear/1")),
        "quant8-log/1": UniformAssigner(CodecChoice(codec_id="quant8-log/1")),
    }
    report = compare(records, candidates, base=base_records, threads=1, repeats=5)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(report.model_dump_json(indent=2) + "\n")


if __name__ == "__main__":
    main()
