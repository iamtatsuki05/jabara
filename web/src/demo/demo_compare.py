"""The Python half of the live demo. It runs in Pyodide, inside a Web Worker, and on the host in the tests.

It turns a preset archive or a safetensors file into tensor records and runs `jabara.bench.compare` on them. Nothing
here times anything itself: every number in the report is the library's own. `timer_resolution` measures the tick of
the clock the library times with, which a browser coarsens.
"""

from __future__ import annotations

import dataclasses
import math
import os
import time
from collections.abc import Mapping, Sequence

from jabara.bench import candidates_for, compare
from jabara.container import Archive
from jabara.formats.safetensors import read_safetensors
from jabara.types import TensorRecord

# The wasm build has one thread; starting a second one raises.
THREADS = 1


def load_archive(path: str | os.PathLike[str]) -> list[TensorRecord]:
    """Every tensor of a Jabara archive, decoded, with the role the archive recorded."""
    with Archive.open(path) as archive:
        return [TensorRecord(archive.meta(name), archive.read(name)) for name in archive.names()]


def load_safetensors(path: str | os.PathLike[str], roles: Mapping[str, str]) -> list[TensorRecord]:
    """The tensors of a safetensors file. `read_safetensors` tags all of them `weight`; `roles` maps a tensor name to
    the role the page chose for it, and a name it does not list stays `weight`.
    """
    _, records = read_safetensors(path)
    return [
        dataclasses.replace(r, meta=r.meta.model_copy(update={"role": roles.get(r.meta.name, "weight")}))
        for r in records
    ]


def run(
    records: Sequence[TensorRecord],
    codec_ids: Sequence[str],
    base: Sequence[TensorRecord] | None = None,
    repeats: int = 1,
) -> str:
    """The JSON of the `BenchReport` for `codec_ids` applied to `records`, with `base` for the delta codecs.

    The load average, CPU count, and CPU model are left out: under Pyodide they are constants of Emscripten (a load
    average of 0.1 and one CPU), not facts about the device.
    """
    report = compare(records, candidates_for(codec_ids), base=base, threads=THREADS, repeats=repeats)
    unmeasured = {"load_average_1m": None, "cpu_count": None, "cpu_model": None}
    environment = report.environment.model_copy(update=unmeasured)
    return report.model_copy(update={"environment": environment}).model_dump_json()


def timer_resolution(ticks: int = 10) -> float:
    """The tick of `time.perf_counter`, the clock `compare` times with: the smallest step seen over `ticks` steps,
    rounded to the nanosecond, since the clock counts nanoseconds and a difference of two readings in seconds is not
    exact.
    """
    smallest = math.inf
    last = time.perf_counter()
    for _ in range(ticks):
        now = time.perf_counter()
        while now == last:
            now = time.perf_counter()
        smallest = min(smallest, now - last)
        last = now
    return round(smallest, 9)


def raw_bytes(records: Sequence[TensorRecord]) -> int:
    """The raw size of all tensors, to choose how often to repeat a run."""
    return sum(r.meta.nbytes for r in records)
