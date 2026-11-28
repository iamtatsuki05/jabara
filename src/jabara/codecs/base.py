"""The codec interface. See DESIGN.md, "Codec interface"."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from pydantic import BaseModel

from jabara.types import TensorMeta


class NoParams(BaseModel, frozen=True, extra="forbid"):
    """The parameters of a codec that takes none."""


class Codec(ABC):
    """Base class of every codec. A subclass sets `id` and `lossless`, optionally `needs_ref` and `Params`, and
    implements `encode` and `decode` for one chunk of one tensor.
    """

    id: ClassVar[str]
    lossless: ClassVar[bool]
    needs_ref: ClassVar[bool] = False
    Params: ClassVar[type[BaseModel]] = NoParams

    def __init__(self, params: BaseModel | None = None) -> None:
        self.params = params or self.Params()

    @abstractmethod
    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        """Return the encoded bytes of one chunk. `ref` is the same chunk of the base tensor; only a codec with
        `needs_ref` reads it.
        """

    @abstractmethod
    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        """Return the `raw_length` bytes that were encoded. A lossless codec returns its input byte for byte. A
        lossy codec returns the same bytes every time for the same payload.
        """
