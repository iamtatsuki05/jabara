"""Codecs and their registry. See DESIGN.md, "Codec interface"."""

from __future__ import annotations

from jabara.codecs.base import Codec
from jabara.codecs.builtin import ByteGroupZstdCodec, RawCodec, ZstdCodec
from jabara.codecs.delta import SubDeltaCodec, XorDeltaCodec
from jabara.codecs.quant import Quant8LinearCodec, Quant8LogCodec
from jabara.codecs.registry import codec_ids, get_codec, register_codec
from jabara.codecs.zipnn import ZipNNCodec

__all__ = [
    "ByteGroupZstdCodec",
    "Codec",
    "Quant8LinearCodec",
    "Quant8LogCodec",
    "RawCodec",
    "SubDeltaCodec",
    "XorDeltaCodec",
    "ZipNNCodec",
    "ZstdCodec",
    "codec_ids",
    "get_codec",
    "register_codec",
]
