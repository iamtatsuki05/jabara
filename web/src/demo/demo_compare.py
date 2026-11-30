"""The Python half of the live demo. It runs in Pyodide, inside a Web Worker, and on the host in the tests.

It turns a preset archive or a safetensors file into tensor records and runs `jabara.bench.compare` on them. Nothing
here times anything itself: every number in the report is the library's own. `timer_resolution` measures the tick of
the clock the library times with, which a browser coarsens.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import linecache
import math
import os
import re
import sys
import time
import traceback
import types
from collections.abc import Mapping, Sequence

from jabara.bench import candidates_for, compare
from jabara.codecs import Codec, get_codec, registry
from jabara.container import Archive
from jabara.formats.safetensors import read_safetensors
from jabara.types import TensorRecord

# The wasm build has one thread; starting a second one raises.
THREADS = 1

#: The name the visitor's code runs under, so that a traceback names it as the downloaded file does.
VISITOR_MODULE = "my_codec"
VISITOR_FILE = f"{VISITOR_MODULE}.py"
#: `<name>/<version>`, as the ids of the built-in codecs are; the version is a whole number.
CODEC_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[0-9]+")

#: The codecs that ship with the library, taken when this module loads, before any of the visitor's code runs. Every
#: other codec in the registry is the visitor's, which `define` removes before it runs new code.
BUILTIN_IDS = frozenset(
    i
    for i, cls in registry._CODECS.items()  # noqa: SLF001 - the library lists ids, not their classes
    if cls.__module__.startswith("jabara.codecs.")
)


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


def _error(code: str, detail: str, line: int | None = None) -> str:
    return json.dumps({"ok": False, "error": {"code": code, "detail": detail.rstrip("\n"), "line": line}})


def _trimmed(e: BaseException) -> tuple[str, int | None]:
    """The traceback of `e` with only the frames of the visitor's code, and the line of the last of them. A frame of
    the library or of Python itself says nothing the visitor can change.
    """
    frames = traceback.StackSummary.from_list(
        [f for f in traceback.extract_tb(e.__traceback__) if f.filename == VISITOR_FILE]
    )
    head = ["Traceback (most recent call last):\n", *frames.format()] if frames else []
    return "".join(head + traceback.format_exception_only(type(e), e)), frames[-1].lineno if frames else None


def _registering(e: BaseException) -> object:
    """The class that `register_codec` was registering when it raised `e`, or None if it was not."""
    for frame, _ in traceback.walk_tb(e.__traceback__):
        if frame.f_code is registry.register_codec.__code__:
            return frame.f_locals.get("cls")
    return None


def _line_of(cls: object) -> int | None:
    if not isinstance(cls, type):
        return None
    try:
        return inspect.getsourcelines(cls)[1]
    except (OSError, TypeError):
        return None


def _not_a_codec(cls: object) -> str | None:
    """Why a class the visitor registered under a well-formed id cannot run, in words, or None."""
    name = getattr(cls, "__name__", repr(cls))
    if not (isinstance(cls, type) and issubclass(cls, Codec)):
        return f"{name} is not a subclass of Codec"
    if not isinstance(getattr(cls, "lossless", None), bool):
        return f"{name} does not set lossless to True or False"
    try:
        get_codec(cls.id)
    except Exception as e:  # noqa: BLE001 - a method left abstract, or a Params model without defaults
        return f"{name} cannot be built: {traceback.format_exception_only(type(e), e)[-1].strip()}"
    return None


def define(source: str) -> str:
    """Run the visitor's code as the module `my_codec` and return, as JSON, the codecs it registered or why it cannot
    be used. Every codec but the built-in ones is removed first, so running the same code twice works, and a codec
    that earlier code registered under another id is gone.
    """
    codecs = registry._CODECS  # noqa: SLF001 - the library has no unregister
    for codec_id in set(codecs) - BUILTIN_IDS:
        del codecs[codec_id]
    linecache.cache[VISITOR_FILE] = (len(source), None, source.splitlines(keepends=True), VISITOR_FILE)
    try:
        code = compile(source, VISITOR_FILE, "exec")
    except SyntaxError as e:
        return _error("codec-syntax", "".join(traceback.format_exception_only(type(e), e)), e.lineno)
    module = types.ModuleType(VISITOR_MODULE)
    module.__file__ = VISITOR_FILE
    # pydantic finds the names that a `Params` model refers to through the module of its class.
    sys.modules[VISITOR_MODULE] = module
    try:
        exec(code, module.__dict__)
    except MemoryError:
        raise
    except BaseException as e:  # noqa: BLE001 - SystemExit too: whatever the code raises is its own error
        detail, line = _trimmed(e)
        cls = _registering(e)
        if cls is None:
            return _error("codec-raised", detail, line)
        try:
            taken = getattr(cls, "id", None)
        except Exception:  # noqa: BLE001 - an id that raises when read
            taken = None
        if taken is None:
            return _error("codec-bad-id", f"{getattr(cls, '__name__', cls)} sets no id", _line_of(cls))
        # Checked before the lookup in BUILTIN_IDS: an id that is not a string can be unhashable.
        if not isinstance(taken, str) or not CODEC_ID.fullmatch(taken):
            return _error("codec-bad-id", f"id = {taken!r}", _line_of(cls))
        return _error("codec-builtin-id" if taken in BUILTIN_IDS else "codec-duplicate", taken, _line_of(cls))
    # Sorted by their text, since a malformed id need not be a string.
    ids = sorted(set(codecs) - BUILTIN_IDS, key=str)
    if not ids:
        return _error("codec-none", "")
    for codec_id in ids:
        cls = codecs[codec_id]
        if not isinstance(codec_id, str) or not CODEC_ID.fullmatch(codec_id):
            return _error("codec-bad-id", f"id = {codec_id!r}", _line_of(cls))
        problem = _not_a_codec(cls)
        if problem is not None:
            return _error("codec-invalid", problem, _line_of(cls))
    built = [get_codec(i) for i in ids]
    return json.dumps(
        {"ok": True, "codecs": [{"id": c.id, "lossless": c.lossless, "needsBase": bool(c.needs_ref)} for c in built]}
    )


def run_visitor(
    records: Sequence[TensorRecord], codec_id: str, base: Sequence[TensorRecord] | None = None, repeats: int = 1
) -> str:
    """`run` for one codec of the visitor's, as JSON: the report, or the exception the codec raised, trimmed to the
    visitor's code. A decode that raises or gives other bytes is not an exception here: the library records it in the
    report's `decode_error`, which the page shows as a failed round trip.
    """
    try:
        return f'{{"ok": true, "report": {run(records, [codec_id], base, repeats)}}}'
    except MemoryError:
        raise
    except BaseException as e:  # noqa: BLE001
        detail, line = _trimmed(e)
        return _error("codec-raised", detail, line)
