"""Sphinx configuration for the Jabara documentation. docs/README.md lists the pages and the build commands."""

import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent
sys.path.insert(0, str(DOCS / "_ext"))

project = "Jabara"
author = "Tatsuki Okada"
copyright = "2026, Tatsuki Okada"
language = "en"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.doctest",
    "sphinx.ext.viewcode",
    "myst_parser",
    "jabara_reference",
]

myst_heading_anchors = 3
# Command lines are full of "--"; smart quotes would turn them into dashes.
smartquotes = False
# Docstrings write `name` for code, as Markdown does.
default_role = "literal"

autodoc_member_order = "bysource"
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
    "exclude-members": "model_config",
}

# Each page's {testcode} blocks run in a fresh temporary directory, so they can write files.
doctest_global_setup = f"""
import os
import tempfile

SNIPPETS = {str(DOCS / "_snippets")!r}
_docs_cwd = os.getcwd()
_docs_tmp = tempfile.TemporaryDirectory(prefix="jabara-docs-")
os.chdir(_docs_tmp.name)
"""
doctest_global_cleanup = """
os.chdir(_docs_cwd)
_docs_tmp.cleanup()
"""

# _generated holds fragments that pages include; README.md is the maintainers' note.
exclude_patterns = ["_build", "_generated", "README.md"]

# The links that matter are internal. External sites (and the repository, which is private for now) are not
# fetched, so the check does not depend on the network.
linkcheck_ignore = [r"^https?://"]

html_theme = "furo"
html_title = "Jabara"
html_theme_options = {
    "source_repository": "https://github.com/iamtatsuki05/jabara",
    "source_branch": "main",
    "source_directory": "docs/",
}
