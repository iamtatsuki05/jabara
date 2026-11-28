"""An assigner: keep weights bit-exact and store every Adam moment as 8-bit codes."""

import tempfile
from pathlib import Path

import numpy as np

from jabara.assign import Assigner, CodecChoice
from jabara.container import Archive, write_archive
from jabara.types import TensorMeta, TensorRecord


class MomentsLossy(Assigner):
    def choose(self, meta: TensorMeta) -> CodecChoice:
        if meta.role.startswith("adam_"):
            return CodecChoice(codec_id="quant8-linear/1")  # lossy: write_archive needs allow_lossy=True
        return CodecChoice(codec_id="bytegroup-zstd/1")


rng = np.random.default_rng(0)
arrays = {
    role: (rng.standard_normal(4096) * scale).astype("<f4") for role, scale in [("weight", 0.02), ("adam_m", 1e-3)]
}
records = [TensorRecord(TensorMeta(name=r, dtype="float32", shape=a.shape, role=r), a) for r, a in arrays.items()]
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "checkpoint.jabara"
    write_archive(path, records, assign=MomentsLossy(), allow_lossy=True)
    with Archive.open(path) as archive:
        assert archive.read("weight") == arrays["weight"].tobytes()
        moment = np.frombuffer(archive.read("adam_m"), dtype="<f4")
        step = (arrays["adam_m"].max() - arrays["adam_m"].min()) / 255
        assert 0 < np.abs(moment - arrays["adam_m"]).max() <= step  # close, not bit-exact
