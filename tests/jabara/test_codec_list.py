"""`jabara codecs`: the plain id list, and the properties and references of --long, --json and ID."""

from __future__ import annotations

import importlib.util
import subprocess
import sys

import pytest
from pydantic import TypeAdapter

from jabara import _codec_list
from jabara.cli import main
from jabara.codecs import Codec, codec_ids, get_codec
from jabara.types import DTYPE_ITEMSIZE, TensorMeta

Capture = pytest.CaptureFixture[str]
BUILT_IN = [i for i in codec_ids() if type(get_codec(i)).__module__.startswith("jabara.codecs.")]


def printed(capsys: Capture, *argv: str) -> str:
    capsys.readouterr()
    main(list(argv))
    out, err = capsys.readouterr()
    assert err == ""
    return out


def test_plain_listing_stays_one_id_per_line(capsys: Capture) -> None:
    # Scripts and docs/getting-started/installation.md read this output.
    assert printed(capsys, "codecs") == "\n".join(codec_ids()) + "\n"


def test_json_lists_every_codec_with_what_its_class_declares(capsys: Capture) -> None:
    found = TypeAdapter(list[_codec_list.CodecEntry]).validate_json(printed(capsys, "codecs", "--json"))
    assert [e.id for e in found] == codec_ids()
    for e in found:
        cls = type(get_codec(e.id))
        assert (e.lossless, e.needs_base, e.extra) == (cls.lossless, cls.needs_ref, cls.extra)
        assert e.dtypes == [d for d in DTYPE_ITEMSIZE if d in cls.dtypes]
        assert e.references == list(cls.references)
        assert e.params == cls.Params().model_dump(mode="json")


def test_extra_installed_is_whether_its_package_can_be_imported(capsys: Capture) -> None:
    (zipnn,) = [e for e in _codec_list.entries() if e.id == "zipnn/1"]
    assert zipnn.extra == "zipnn"
    assert zipnn.extra_installed is (importlib.util.find_spec("zipnn") is not None)
    assert {e.extra_installed for e in _codec_list.entries() if e.extra is None} == {None}


def test_long_listing_has_a_block_per_codec_with_its_references(capsys: Capture) -> None:
    out = printed(capsys, "codecs", "--long")
    flat = " ".join(out.split())
    for codec_id in codec_ids():
        assert f"\n{codec_id}\n" in f"\n{out}"
        for r in get_codec(codec_id).references:
            assert f"{r.relation}: {r.work.title}." in flat
            assert r.work.url in out.split()
    for relation, meaning in _codec_list.RELATIONS:
        assert f"{relation}: {meaning}" in flat


@pytest.mark.parametrize("codec_id", BUILT_IN)
def test_one_codec(capsys: Capture, codec_id: str) -> None:
    e = _codec_list.entry(codec_id)
    out = printed(capsys, "codecs", codec_id)
    assert " ".join(out.split()).startswith(f"{codec_id}: {e.summary}")
    assert _codec_list.CodecEntry.model_validate_json(printed(capsys, "codecs", codec_id, "--json")) == e


def test_an_unknown_codec_is_one_error_line(capsys: Capture) -> None:
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        main(["codecs", "nope/1"])
    out, err = capsys.readouterr()
    assert (exc.value.code, out, err) == (1, "", "jabara: unknown codec 'nope/1'\n")


@pytest.mark.parametrize("codec_id", BUILT_IN)
def test_every_built_in_codec_has_a_summary_sentence(codec_id: str) -> None:
    summary = _codec_list.entry(codec_id).summary
    assert summary.endswith(".")
    assert "`" not in summary


def test_every_built_in_codec_but_raw_cites_what_it_builds_on() -> None:
    assert [i for i in BUILT_IN if not get_codec(i).references] == ["raw/1"]
    # A codec that needs an extra wraps the package that the extra installs.
    for codec_id in BUILT_IN:
        codec = get_codec(codec_id)
        if codec.extra is not None:
            assert any(r.relation == "wraps" and r.work.kind == "implementation" for r in codec.references)


def test_a_codec_without_a_docstring_or_references_is_listed() -> None:
    class Bare(Codec):
        id = "bare/1"
        lossless = True

        def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
            return bytes(data)

        def decode(
            self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None
        ) -> bytes:
            return bytes(payload)

    # Not registered, so that no other test sees it; the listing reads the class the registry would hand it.
    assert _codec_list._paragraphs(Bare) == []
    assert (Bare.references, Bare.extra, Bare.dtypes) == ((), None, frozenset(DTYPE_ITEMSIZE))


def test_listing_imports_no_optional_package() -> None:
    # find_spec answers "installed" without importing zipnn, which would import torch.
    code = (
        "import sys\nfrom jabara.cli import main\n"
        "for argv in (['codecs', '--long'], ['codecs', '--json'], ['codecs', 'zipnn/1']):\n"
        "    main(argv)\n"
        "heavy = sorted(m for m in ('torch', 'zipnn') if m in sys.modules)\n"
        "sys.stderr.write(repr(heavy))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stderr == "[]"
