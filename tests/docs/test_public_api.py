"""Each module the API reference publishes declares `__all__`, and `__all__` is what the reference shows.

`automodule` documents the names in a module's `__all__`, so `__all__` is the published API. A public-looking name
(no leading underscore) defined in such a module that is not in `__all__` must be listed in `INTERNAL`: adding a
helper without an underscore forces the choice between documenting it and keeping it out.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import re
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAGE = (ROOT / "docs" / "reference" / "api.md").read_text(encoding="utf-8")
MODULES = sorted(set(re.findall(r"^\.\. automodule:: (\S+)", PAGE, re.MULTILINE)))
PACKAGES = ["jabara", "jabara.codecs", "jabara.formats"]

# Public-looking names that stay importable but are not part of the published API.
INTERNAL: dict[str, set[str]] = {
    "jabara.assign": set(),
    "jabara.bench": {"OPTIONAL_PACKAGES", "T"},
    "jabara.cli": {
        "Bench",
        "CLOSED_OUTPUT",
        "COMMANDS",
        "CodecList",
        "Codecs",
        "Compress",
        "Decompress",
        "ExportWeights",
        "Help",
        "Join",
        "Ls",
        "Man",
        "Overview",
        "PartSize",
        "PathArg",
        "PositiveInt",
        "Split",
        "Verify",
    },
    "jabara.codecs.base": set(),
    "jabara.codecs.builtin": set(),
    "jabara.codecs.delta": {"Array"},
    "jabara.codecs.quant": {"Array", "to_float64"},
    "jabara.codecs.registry": {"C"},
    "jabara.codecs.zipnn": {"ZIPNN_DTYPES"},
    "jabara.container": {"FORMAT", "K", "R", "T", "is_reference", "seal_chunks"},
    "jabara.errors": set(),
    "jabara.files": {
        "BASE_FALLBACK",
        "DELTA_CODEC",
        "REMAINDER",
        "ParentScan",
        "check_source",
        "dependants",
        "is_linked",
        "missing_base",
        "open_bases",
        "refuse_to_orphan",
        "skip_links",
    },
    "jabara.formats.base": set(),
    "jabara.formats.coreml": set(),
    "jabara.formats.flax_msgpack": {"Bad"},
    "jabara.formats.gguf": set(),
    "jabara.formats.hdf5": set(),
    "jabara.formats.mindspore": set(),
    "jabara.formats.npy": set(),
    "jabara.formats.onnx": set(),
    "jabara.formats.registry": {"F"},
    "jabara.formats.safetensors": {"write_safetensors"},
    "jabara.formats.splice": {"Source", "tensor_meta"},
    "jabara.formats.tensorflow": set(),
    "jabara.formats.torch_zip": set(),
    "jabara.hf": set(),
    "jabara.lightning": set(),
    "jabara.parts": {
        "PartsFile",
        "continuation_paths",
        "copy_joined",
        "describe",
        "is_split",
        "part_path",
        "plan_cuts",
        "write_parts",
    },
    "jabara.schemas": set(),
    "jabara.skeleton": set(),
    "jabara.torch": {"SOURCE"},
    "jabara.types": {"Buffer", "JSON", "Role"},
}


def _top_level(tree: ast.Module) -> list[ast.stmt]:
    """The module's statements, with the bodies of top-level `if` and `try` blocks."""
    out: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.If, ast.Try)):
            out += node.body + getattr(node, "orelse", []) + getattr(node, "finalbody", [])
        else:
            out.append(node)
    return out


def _defined(path: Path) -> dict[str, ast.stmt]:
    """Each name a module binds at top level by `def`, `class`, or assignment, with the statement that binds it."""
    names: dict[str, ast.stmt] = {}
    for node in _top_level(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names[node.name] = node
        elif isinstance(node, ast.Assign):
            names.update((t.id, node) for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names[node.target.id] = node
    return names


def _documented_constant(path: Path, node: ast.stmt) -> bool:
    """Whether a `#:` comment (the form Sphinx reads) sits right above the assignment."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return lines[node.lineno - 2].lstrip().startswith("#:")


def _module(name: str) -> tuple[ModuleType, Path]:
    module = importlib.import_module(name)
    assert module.__file__ is not None
    return module, Path(module.__file__)


def test_every_published_module_is_listed_here() -> None:
    assert sorted(INTERNAL) == MODULES


@pytest.mark.parametrize("name", MODULES)
def test_all_is_the_documented_api_and_every_other_public_name_is_listed_as_internal(name: str) -> None:
    module, path = _module(name)
    exported = getattr(module, "__all__", None)
    assert exported is not None, f"{name} has no __all__"
    defined = _defined(path)
    assert set(exported) <= set(defined), f"{name}.__all__ names what the module does not define"
    for item in exported:
        obj = getattr(module, item)
        if inspect.isclass(obj) or inspect.isfunction(obj):
            doc = vars(obj).get("__doc__") if inspect.isclass(obj) else obj.__doc__  # a class's own, not inherited
            assert doc, f"{name}.{item} has no docstring"
        else:
            assert _documented_constant(path, defined[item]), f"{name}.{item} has no #: comment"
    public = {n for n in defined if not n.startswith("_")}
    assert INTERNAL[name] <= public, f"INTERNAL lists names {name} does not define"
    assert not INTERNAL[name] & set(exported)
    undecided = public - set(exported) - INTERNAL[name]
    assert not undecided, f"{name}: put {sorted(undecided)} in __all__ with a docstring, or in INTERNAL"


@pytest.mark.parametrize("package", PACKAGES)
def test_a_package_reexports_only_published_names(package: str) -> None:
    module = importlib.import_module(package)
    exported = getattr(module, "__all__", [n for n in vars(module) if not n.startswith("_")])
    for item in exported:
        obj = getattr(module, item)
        home: str = getattr(obj, "__module__", "")
        if inspect.ismodule(obj) or home == package or home not in MODULES:
            continue
        assert item in importlib.import_module(home).__all__, f"{package} re-exports {home}.{item}, not in __all__"
