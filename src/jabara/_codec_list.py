"""What `jabara codecs --long`, `--json` and `jabara codecs ID` print: each codec's properties and references, read
from the codec class (`Codec.dtypes`, `extra`, `references`, `Params`, and the docstring)."""

from __future__ import annotations

import importlib.util
import inspect
import re
import textwrap

from pydantic import BaseModel, JsonValue

from jabara._help import width
from jabara.codecs import Codec, codec_ids, get_codec
from jabara.codecs.base import Reference, Work
from jabara.types import DTYPE_ITEMSIZE

RELATIONS = (
    ("wraps", "the codec calls this library."),
    ("describes", "the work describes the method or the format of a library the codec wraps."),
    ("related", "the work has the same idea; the codec is this project's own and does not reproduce its method."),
)


class CodecEntry(BaseModel, frozen=True, extra="forbid"):
    """One codec as `jabara codecs --json` prints it."""

    id: str
    #: The first sentence of the codec's docstring.
    summary: str
    lossless: bool
    needs_base: bool
    #: The dtypes it encodes, in the order of `jabara.types.DTYPE_ITEMSIZE`.
    dtypes: list[str]
    #: Every parameter and its default.
    params: dict[str, JsonValue]
    #: The jabara extra it needs, or None.
    extra: str | None
    #: Whether that extra's package is installed here; None for a codec that needs none.
    extra_installed: bool | None
    references: list[Reference]


def _plain(text: str) -> str:
    """Docstring text without its code markup."""
    return " ".join(re.sub(r"`+", "", text).split())


def _paragraphs(cls: type[Codec]) -> list[str]:
    # __doc__, not inspect.getdoc: a codec without a docstring must not take the one of Codec.
    return [_plain(p) for p in inspect.cleandoc(cls.__doc__ or "").split("\n\n") if p.strip()]


def entry(codec_id: str) -> CodecEntry:
    """The entry of a registered codec. Raises `UnknownCodecError` for an unknown id."""
    cls = type(get_codec(codec_id))
    first = (_paragraphs(cls) or [""])[0]
    return CodecEntry(
        id=codec_id,
        summary=first.split(". ")[0].rstrip(".") + "." if first else "",
        lossless=cls.lossless,
        needs_base=cls.needs_ref,
        dtypes=[d for d in DTYPE_ITEMSIZE if d in cls.dtypes],
        params=cls.Params().model_dump(mode="json"),
        extra=cls.extra,
        # find_spec locates the package without importing it: zipnn imports torch.
        extra_installed=None if cls.extra is None else importlib.util.find_spec(cls.extra) is not None,
        references=list(cls.references),
    )


def entries() -> list[CodecEntry]:
    return [entry(i) for i in codec_ids()]


def byline(work: Work) -> str:
    """A library's authors as it names them; for a paper or a specification the family names, `Waddington and
    Constantinescu`, or `Hershcovitch et al.` for more than two."""
    if work.kind == "implementation":
        return " and ".join(work.authors)
    names = [name.split()[-1] for name in work.authors]
    return f"{names[0]} et al." if len(names) > 2 else " and ".join(names)  # noqa: PLR2004 - two names fit


def cite(work: Work) -> str:
    return f"{work.title}. {byline(work)}, {work.year}. {work.url}"


def _flags(e: CodecEntry) -> str:
    rejected = [d for d in DTYPE_ITEMSIZE if d not in e.dtypes]
    if not rejected:
        dtypes = "every dtype"
    elif len(rejected) < len(e.dtypes):
        dtypes = "every dtype but " + ", ".join(rejected)
    else:
        dtypes = ", ".join(e.dtypes)
    params = ", ".join(f"{k}={v}" for k, v in e.params.items()) or "none"
    flags = [
        f"type: {'lossless' if e.lossless else 'lossy'}",
        "needs a base" if e.needs_base else "needs no base",
        f"dtypes: {dtypes}",
        f"parameters: {params}",
    ]
    if e.extra is not None:
        state = "installed" if e.extra_installed else f'not installed; pip install "jabara[{e.extra}]"'
        flags.append(f"needs the {e.extra} extra ({state})")
    return "; ".join(flags)


def _wrap(text: str, cols: int, indent: str, hang: str = "") -> list[str]:
    return textwrap.wrap(
        text,
        cols,
        initial_indent=indent,
        subsequent_indent=indent + hang,
        break_long_words=False,
        break_on_hyphens=False,
    )


def _legend(cols: int) -> list[str]:
    return [line for relation, meaning in RELATIONS for line in _wrap(f"{relation}: {meaning}", cols, "  ", "  ")]


def long_text(found: list[CodecEntry]) -> str:
    """`jabara codecs --long`: a block per codec."""
    cols = width()
    out: list[str] = []
    for e in found:
        out += [e.id, *_wrap(e.summary, cols, "  "), *_wrap(_flags(e), cols, "  ", "  ")]
        out += [line for r in e.references for line in _wrap(f"{r.relation}: {cite(r.work)}", cols, "  ", "  ")]
        out.append("")
    return "\n".join([*out, "References:", *_legend(cols)]) + "\n"


def show_text(e: CodecEntry) -> str:
    """`jabara codecs ID`: everything about one codec."""
    cols = width()
    cls = type(get_codec(e.id))
    out = [*_wrap(f"{e.id}: {e.summary}", cols, ""), "", *_wrap(_flags(e), cols, "")]
    for paragraph in _paragraphs(cls)[1:]:
        out += ["", *_wrap(paragraph, cols, "")]
    if cls.Params.model_fields:
        out += ["", *_wrap("Parameters: " + _plain(inspect.getdoc(cls.Params) or ""), cols, "")]
    if e.references:
        out += ["", "References:"]
        for r in e.references:
            work = r.work
            out += _wrap(f"{r.relation} ({work.kind}): {work.title}", cols, "  ", "  ")
            out += _wrap(", ".join(work.authors) + f", {work.year}", cols, "    ", "  ")
            out.append(f"    {work.url}")
        out += ["", *_legend(cols)]
    return "\n".join(out) + "\n"
