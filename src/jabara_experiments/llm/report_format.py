"""How the report specifies its numbers and prints them: the models of `report_spec.json`, the exact values, the one
formatter, and the words of the text keys in English and Japanese."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction
from typing import Literal

from jabara_experiments.common.config import Frozen
from jabara_experiments.llm.compare import SectionName
from jabara_experiments.llm.overhead import PageCache

# How setup-dtypes names the tensors of each role; roles with one phrase share it.
ROLE_PHRASES = {
    "weight": "weights",
    "adam_m": "Adam moments",
    "adam_v": "Adam moments",
    "adam_vmax": "AMSGrad maxima",
    "momentum": "momentum buffers",
    "muon_momentum": "Muon momentum buffers",
    "step": "step counters",
    "other": "other optimizer state",
}
# The same phrases in Japanese, for numbers-ja.tex.
ROLE_PHRASES_JA = {
    "weight": "重み",
    "adam_m": "Adam モーメント",
    "adam_v": "Adam モーメント",
    "adam_vmax": "AMSGrad の最大値",
    "momentum": "モーメンタムバッファ",
    "muon_momentum": "Muon のモーメンタムバッファ",
    "step": "ステップカウンタ",
    "other": "その他のオプティマイザ状態",
}
# Significant digits of a Fraction turned into a Decimal before it is rounded: far more than any format keeps.
PRECISION = 80
# Scientific notation is base 10: a mantissa that rounds up to it carries into the exponent.
_BASE = 10

Optimizer = Literal["adamw", "muon"]
Format = Literal["text", "count", "decimal1", "integer", "sci2", "loss", "yesno"]
Scope = Literal["global", "pooled", "run", "vision"]
Measure = Literal["size", "encode_mb_per_s", "decode_mb_per_s", "max_abs_err"]
Machine = Literal["comparison", "overhead"]


class KeySpec(Frozen):
    """One inline key. `scope`: `global` (the measurement conditions, the config, the repository), `pooled` (over
    every language-model run, or every run of one model), `run` (the AdamW run of the primary model, and with `-muon`
    the Muon run), `vision` (the vision run of the report config alone, mirroring a pooled key; not emitted when the
    config names no vision run). `optimizers` lists the runs a `run` key exists for; `page_cache` names the state a key
    needs the report config to declare; `per_model: false` keeps a pooled key from getting per-model copies. `machine`
    names the machine whose speed the value measures or which it describes: the one of the comparisons or the one of
    the overhead stage."""

    key: str
    scope: Scope
    in_paper: bool
    unit: str
    format: Format
    definition: str
    per_model: bool = True
    optimizers: tuple[Optimizer, ...] = ("adamw", "muon")
    page_cache: PageCache | None = None
    machine: Machine | None = None


class RowSpec(Frozen):
    candidate: str
    section: SectionName


class ColumnSpec(Frozen):
    label: str
    measure: Measure
    role: str | None
    unit: str
    format: Format


class TableSpec(Frozen):
    name: str
    definition: str
    rows: list[RowSpec]
    columns: list[ColumnSpec]


class ReportSpec(Frozen):
    source: str
    conventions: list[str]
    keys: list[KeySpec]
    tables: list[TableSpec]


@dataclass(frozen=True)
class Diverged:
    """A lossy resume whose loss turned NaN or infinite at `step`; `before` is the largest difference over the steps
    before it, `None` when it diverged at its first step."""

    step: int
    before: Fraction | None


Exact = Fraction | float | str | bool | Diverged


@dataclass(frozen=True)
class Value:
    """An unrounded value, the formula it follows, and the result file fields it is computed from."""

    exact: Exact
    formula: str
    fields: tuple[str, ...]


def _decimal(x: Fraction | float) -> Decimal:
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError(f"not a finite number: {x}")
        return Decimal(x)
    if isinstance(x, int):
        return Decimal(x)
    with localcontext() as ctx:
        ctx.prec = PRECISION
        return Decimal(x.numerator) / Decimal(x.denominator)


def as_number(x: Exact) -> Fraction | float:
    """`x` as the number it is; `TypeError` for text, yes/no, and a divergence marker."""
    if isinstance(x, bool) or not isinstance(x, (Fraction, int, float)):
        raise TypeError(f"expected a number, got {x!r}")
    return x


def latex_text(s: str) -> str:
    """`s` with the characters LaTeX treats specially escaped, so it typesets as written."""
    special = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(special.get(c, c) for c in s)


def _sci2(x: Fraction | float) -> str:
    d = _decimal(x)
    if d == 0:
        return "0"
    exponent = d.adjusted()
    with localcontext() as ctx:
        ctx.prec = PRECISION  # scaleb rounds to the context's precision; this keeps it exact
        mantissa = d.scaleb(-exponent).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    if abs(mantissa) >= _BASE:  # 9.96e-5 rounds to 10.0e-5, which is 1.0e-4
        mantissa, exponent = Decimal("1.0") * (1 if mantissa > 0 else -1), exponent + 1
    return f"${mantissa}{{\\times}}10^{{{exponent}}}$"


def _round_two_significant(d: Decimal) -> Decimal:
    """`d` rounded half up to two significant digits."""
    with localcontext() as ctx:
        ctx.prec = PRECISION
        q = d.quantize(Decimal(1).scaleb(d.adjusted() - 1), rounding=ROUND_HALF_UP)
        if q.adjusted() > d.adjusted():  # 0.00995 rounds to 0.0100, which is 0.010
            q = q.quantize(Decimal(1).scaleb(q.adjusted() - 1), rounding=ROUND_HALF_UP)
    return q


def _two_significant(d: Decimal) -> str:
    """`d` rounded half up to two significant digits, in positional notation: 0.043, 0.0072, 0.010."""
    return format(_round_two_significant(d), "f")


def _loss(x: Fraction | float) -> str:
    """A loss difference to two significant digits, positional from 1 up (59, 1.2, 12,000) and `_sci2` below 1. The
    rounded value picks the form, so 0.999 prints as 1.0 and 9.95 as 10."""
    d = _decimal(x)
    if d == 0:
        return "0"
    q = _round_two_significant(d)
    return format(q, ",f") if q.adjusted() >= 0 else _sci2(x)


def _rounded(d: Decimal, fmt: Literal["decimal1", "integer"]) -> Decimal:
    return d.quantize(Decimal("0.1") if fmt == "decimal1" else Decimal(1), rounding=ROUND_HALF_UP)


def two_significant_digits(x: Exact, fmt: Format) -> bool:
    """Whether `format_value` prints `x` with two significant digits instead of `fmt`: `x` is not zero, and `fmt`
    (`decimal1` or `integer`) would print it as zero."""
    if fmt not in ("decimal1", "integer") or not isinstance(x, (Fraction, int, float)) or isinstance(x, bool):
        return False
    d = _decimal(x)
    return d != 0 and _rounded(d, fmt) == 0


def format_value(x: Exact, fmt: Format) -> str:
    """The one place a value is rounded: `decimal1` to one decimal place, `integer` to a whole number, both half up,
    `sci2` to two significant digits as `$3.1{\\times}10^{-4}$` (exactly zero is `0`), `loss` the same below 1 and in
    positional notation from 1 up (59, 1.2, 12,000), `count` exactly; `integer`, `count`
    and `loss` from 1 up with thousands separators (the paper's checker reads only key names, `&` and `\\\\`). A value that is not
    zero but that `decimal1` or `integer` would print as zero is printed with two significant digits instead
    (`two_significant_digits`), such as 0.043; exactly zero prints as `0.0` and `0`. `loss` for a
    divergence is 'diverged at step N' and the largest difference before it. `text` is escaped for LaTeX. Raises
    `ValueError` for NaN or infinity and `TypeError` for a value the format does not take."""
    if fmt == "text":
        if not isinstance(x, str):
            raise TypeError(f"text: expected a string, got {x!r}")
        return latex_text(x)
    if fmt == "yesno":
        if not isinstance(x, bool):
            raise TypeError(f"yesno: expected a bool, got {x!r}")
        return "yes" if x else "no"
    if fmt == "count":
        if isinstance(x, bool) or not isinstance(x, int):
            raise TypeError(f"count: expected an integer, got {x!r}")
        return f"{x:,}"
    if fmt == "loss" and isinstance(x, Diverged):
        if x.before is None:
            return f"diverged at step {x.step}"
        return f"diverged at step {x.step}, after differing by at most {_loss(x.before)}"
    number = as_number(x)
    if fmt in ("decimal1", "integer"):
        d = _decimal(number)
        if two_significant_digits(number, fmt):
            return _two_significant(d)
        rounded = _rounded(d, "decimal1" if fmt == "decimal1" else "integer")
        return str(rounded) if fmt == "decimal1" else f"{int(rounded):,}"
    return _loss(number) if fmt == "loss" else _sci2(number)


@dataclass(frozen=True)
class Words:
    """How the text keys put their parts into words in one language. Model names, optimizer names, dtype names and
    CPU models stay as they are in every language."""

    join: Callable[[list[str]], str]
    model: str
    random_init: str
    roles: dict[str, str]
    dtype: Callable[[str, str], str]
    cpu: str
    allocator: dict[str, str]
    removed: str


def _join(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _ja(*pieces: str) -> str:
    """`pieces` joined as Japanese text is written: a space between a Latin letter or digit and a Japanese character,
    none between two Japanese characters."""
    out = pieces[0]
    for piece in pieces[1:]:
        latin = out[-1].isascii() and out[-1].isalnum(), piece[0].isascii() and piece[0].isalnum()
        out += (" " if latin[0] != latin[1] else "") + piece
    return out


def _join_ja(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else _ja("、".join(parts[:-1]), "と", parts[-1])


ENGLISH = Words(
    join=_join,
    model="{name} ({millions}M parameters{init})",
    random_init=", random init",
    roles=ROLE_PHRASES,
    dtype=lambda dtypes, role: f"{dtypes} {role}",
    cpu="{model} ({count} logical CPUs)",
    allocator={
        "glibc": "glibc {version} malloc, default settings",
        "macOS": "macOS {version} system allocator, default settings",
        "unknown": "the allocator of an unknown C library",
    },
    removed=" ({names} removed from the environment)",
)
JAPANESE = Words(
    join=_join_ja,
    model="{name}（パラメータ数 {millions}M{init}）",
    random_init="、ランダム初期化",
    roles=ROLE_PHRASES_JA,
    dtype=lambda dtypes, role: _ja(dtypes, "の", role),
    cpu="{model}（論理 CPU {count} 個）",
    allocator={
        "glibc": "glibc {version} の malloc、既定の設定",
        "macOS": "macOS {version} のシステムアロケータ、既定の設定",
        "unknown": "不明な C ライブラリのアロケータ",
    },
    removed="（環境変数 {names} を除去）",
)
