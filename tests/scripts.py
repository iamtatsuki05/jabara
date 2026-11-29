"""Import a script that is not in a package, as the tests of `docs/`, `web/` and `scripts/` need."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def load_script(path: Path, *, register: bool = False) -> ModuleType:
    """Run the file `path` as a module named after it. With `register` it is in `sys.modules` while it runs, where
    `dataclasses` looks a module up by name."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    if register:
        sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
