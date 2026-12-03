"""Each module the API reference publishes declares `__all__`, and `__all__` is what the reference shows.

`automodule` documents the names in a module's `__all__`, so `__all__` is the published API. A public-looking name
(no leading underscore) defined in such a module that is not in `__all__` must be listed in `INTERNAL`: adding a
helper without an underscore forces the choice between documenting it and keeping it out.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pkgutil
import re
from pathlib import Path
from types import ModuleType

import pytest

import jabara

ROOT = Path(__file__).resolve().parents[2]
PAGE = (ROOT / "docs" / "reference" / "api.md").read_text(encoding="utf-8")
MODULES = sorted(set(re.findall(r"^\.\. automodule:: (\S+)", PAGE, re.MULTILINE)))
PACKAGES = ["jabara", "jabara.codecs", "jabara.formats"]

# Public-looking names that stay importable but are not part of the published API. `AGENTS.md` ("Rules that are
# easy to break") says which names are public: those meant for users or extension authors, each with a docstring.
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
    "jabara.container": {"FORMAT", "is_reference"},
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
    "jabara.types": {"Buffer", "JSON", "Role", "as_memoryview"},
}

# Public-looking names that an earlier release's reference published from a module that no longer defines them: they
# stay importable there, from the module that defines them now.
MOVED: dict[str, dict[str, str]] = {
    "jabara.container": {"seal_chunks": "jabara._chunks"},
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


@pytest.mark.parametrize(("name", "item"), [(n, i) for n, moved in MOVED.items() for i in moved])
def test_a_moved_name_stays_importable_where_it_was_published(name: str, item: str) -> None:
    home = MOVED[name][item]
    assert getattr(importlib.import_module(name), item) is getattr(importlib.import_module(home), item)
    assert item not in importlib.import_module(name).__all__


def _definers(item: str, obj: object) -> list[str]:
    """The modules of the package that bind `item` at top level to `obj` itself: where a constant, which has no
    `__module__`, comes from."""
    found = []
    for info in pkgutil.walk_packages(jabara.__path__, "jabara."):
        module, path = _module(info.name)
        if item in _defined(path) and getattr(module, item, None) is obj:
            found.append(info.name)
    return found


@pytest.mark.parametrize("package", PACKAGES)
def test_a_package_reexports_only_published_names(package: str) -> None:
    module, path = _module(package)
    own = _defined(path)  # what the package defines itself, as `jabara.formats.UNSUPPORTED`
    exported = getattr(module, "__all__", [n for n in vars(module) if not n.startswith("_")])
    for item in exported:
        obj = getattr(module, item)
        if inspect.ismodule(obj) or item in own:
            continue
        home: str = getattr(obj, "__module__", "")
        homes = [home] if inspect.isclass(obj) or inspect.isfunction(obj) else _definers(item, obj)
        assert any(h in MODULES and item in importlib.import_module(h).__all__ for h in homes), (
            f"{package} re-exports {item} from {homes}, which is not in the __all__ of a published module"
        )


def _design_api_blocks() -> list[tuple[str | None, str]]:
    """Each `def` and `class` that a Python block of `DESIGN.md` declares, with the module of its section. A
    decorated one is an example of an extension, such as a codec, not part of the API."""
    found: list[tuple[str | None, str]] = []
    module: str | None = None
    lines = (ROOT / "DESIGN.md").read_text(encoding="utf-8").splitlines()
    in_block = False
    for k, line in enumerate(lines):
        if heading := re.match(r"^(#{2,3}) (.*)$", line):
            named = re.search(r"`(jabara(?:\.\w+)*)`", heading.group(2))
            if named or heading.group(1) == "##":
                module = named.group(1) if named else None
        elif line.startswith("```"):
            in_block = not in_block and line.strip() == "```python"
        elif in_block and (d := re.match(r"^(?:def|class) (\w+)", line)) and not lines[k - 1].startswith("@"):
            found.append((module, d.group(1)))
    return found


def test_every_name_in_the_api_blocks_of_design_is_in_all() -> None:
    missing = [
        f"{module}.{name}"
        for module, name in _design_api_blocks()
        if module is None or name not in importlib.import_module(module).__all__
    ]
    assert len(_design_api_blocks()) > 30
    assert not missing, f"DESIGN.md declares {missing}, which no __all__ exports"
