"""Two test codecs that record, for every encode and decode, the thread it ran on: one with threads of its own
(`Codec.with_threads`), which also records its thread budget, and one without.
"""

from __future__ import annotations

import threading
from typing import ClassVar

from pydantic import BaseModel

from jabara.codecs import Codec, register_codec
from jabara.types import TensorMeta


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
        self.calls.append((self.threads, threading.get_ident()))
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        self.calls.append((self.threads, threading.get_ident()))
        return bytes(payload)


@register_codec
class NoThreadsInside(Codec):
    id = "test-no-threads-inside/1"
    lossless = True
    calls: ClassVar[list[int]] = []  # thread ident of each call

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        self.calls.append(threading.get_ident())
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        self.calls.append(threading.get_ident())
        return bytes(payload)
