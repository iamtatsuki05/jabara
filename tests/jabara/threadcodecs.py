"""Two test codecs that record, for every encode and decode, the thread it ran on: one with threads of its own
(`Codec.with_threads`), which also records its thread budget, and one without. Both count their calls in `in_flight`.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import ClassVar

from pydantic import BaseModel

from jabara.codecs import Codec, register_codec
from jabara.types import TensorMeta


class InFlight:
    """The sum of the thread budgets of the calls in progress, and the largest sum since `reset`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._now = 0
        self.peak = 0

    def reset(self) -> None:
        with self._lock:
            self._now = self.peak = 0

    @contextmanager
    def hold(self, threads: int) -> Iterator[None]:
        with self._lock:
            self._now += threads
            self.peak = max(self.peak, self._now)
        try:
            time.sleep(0.001)  # long enough for any call that could overlap this one to start
            yield
        finally:
            with self._lock:
                self._now -= threads


in_flight = InFlight()


@register_codec
class ThreadsInside(Codec):
    id = "test-threads-inside/1"
    lossless = True
    calls: ClassVar[list[tuple[int, int]]] = []  # (thread budget, thread ident) of each call

    def __init__(self, params: BaseModel | None = None, *, threads: int = 1) -> None:
        super().__init__(params)
        self.threads = threads

    def with_threads(self, threads: int) -> Codec:
        return ThreadsInside(self.params, threads=threads)

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        with in_flight.hold(self.threads):
            self.calls.append((self.threads, threading.get_ident()))
            return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        with in_flight.hold(self.threads):
            self.calls.append((self.threads, threading.get_ident()))
            return bytes(payload)


@register_codec
class NoThreadsInside(Codec):
    id = "test-no-threads-inside/1"
    lossless = True
    calls: ClassVar[list[int]] = []  # thread ident of each call

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        with in_flight.hold(1):
            self.calls.append(threading.get_ident())
            return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        with in_flight.hold(1):
            self.calls.append(threading.get_ident())
            return bytes(payload)
