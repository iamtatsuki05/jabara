"""Sphinx configuration for the Jabara documentation. docs/README.md lists the pages and the build commands."""

import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent
sys.path.insert(0, str(DOCS / "_ext"))

project = "Jabara"
author = "Tatsuki Okada"
copyright = "2026, Tatsuki Okada"  # noqa: A001 - the setting Sphinx reads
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

# Each page's {testcode} blocks run in a fresh temporary directory, so they can write files. It lies two levels below
# the temporary directory: Jabara looks for base archives in the parent's other subdirectories too.
doctest_global_setup = f"""
import os
import sys
import tempfile

SNIPPETS = {str(DOCS / "_snippets")!r}
sys.path.insert(0, SNIPPETS)
_docs_cwd = os.getcwd()
_docs_tmp = tempfile.TemporaryDirectory(prefix="jabara-docs-")
os.makedirs(os.path.join(_docs_tmp.name, "isolated", "tmp"))
os.chdir(os.path.join(_docs_tmp.name, "isolated", "tmp"))
"""
doctest_global_cleanup = """
os.chdir(_docs_cwd)
_docs_tmp.cleanup()
"""

# _generated holds fragments that pages include; README.md is the maintainers' note; ja/ is the Japanese tree, which
# ja/conf.py builds into ja/ of this site.
exclude_patterns = ["_build", "_generated", "_templates", "ja", "README.md"]

html_theme = "furo"
html_title = "Jabara"
# The site's icon, so that the documentation and the project page share one. An absolute path, because docs/ja/conf.py
# reuses this file from another directory.
html_favicon = str(DOCS.parent / "web" / "public" / "favicon.svg")
html_theme_options = {
    "source_repository": "https://github.com/iamtatsuki05/jabara",
    "source_branch": "main",
    "source_directory": "docs/",
    # The fonts of the project page and their fallbacks (web/src/style.css). Furo applies these in both themes; the
    # font files come from the deployed site (_templates/base.html).
    "light_css_variables": {
        "font-stack": "'BIZ UDPGothic', ui-sans-serif, system-ui, sans-serif",
        "font-stack--monospace": "'JetBrains Mono', ui-monospace, 'SF Mono', Menlo, Consolas, monospace",
    },
}
# Absolute, so that docs/ja/conf.py, which reuses this file from another directory, finds it.
html_static_path = [str(DOCS / "_static")]
html_css_files = ["font-rules.css"]

# A link on every page to the same page of the Japanese site, which is built into ja/ of this site (docs/ja/conf.py).
# The deployed documentation sits one level below the project page; the sidebar links back to it. That link is
# relative to the deployed layout, so it does not resolve in a stand-alone local build.
templates_path = ["_templates"]
html_sidebars = {
    "**": [
        "sidebar/brand.html",
        "sidebar/search.html",
        "sidebar/scroll-start.html",
        "sidebar/navigation.html",
        "language-switch.html",
        "project-link.html",
        "sidebar/scroll-end.html",
    ],
}
