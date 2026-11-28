"""Print what the library gives on the host for the demo's default comparison, as JSON for the end-to-end test.

It reads the preset archives with `Archive` and calls `compare` itself, without the demo's own Python module, so the
test compares the browser against an independent run. Run from the repository root:
    uv run python web/scripts/demo_expected.py
"""

from __future__ import annotations

import json
from pathlib import Path

from jabara.bench import candidates_for, compare
from jabara.container import Archive
from jabara.types import TensorRecord

PRESETS = Path(__file__).resolve().parents[1] / "public" / "demo" / "presets"
LOSSLESS = ["raw/1", "zstd/1", "bytegroup-zstd/1"]
DELTA = ["sub-delta/1", "xor-delta/1"]
LOSSY = ["quant8-linear/1", "quant8-log/1"]


def records(name: str) -> list[TensorRecord]:
    with Archive.open(PRESETS / name) as archive:
        return [TensorRecord(archive.meta(n), archive.read(n)) for n in archive.names()]


def main() -> None:
    late, early = records("tiny-gpt-step-100.jabara"), records("tiny-gpt-step-050.jabara")
    rows = []
    for codecs in (LOSSLESS + LOSSY, DELTA):
        base = early if codecs is DELTA else None
        report = compare(late, candidates_for(codecs), base=base, threads=1)
        rows += [
            {k: getattr(r, k) for k in ("candidate", "role", "stored_bytes", "raw_bytes", "lossless", "bit_exact")}
            for r in report.rows
        ]
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
