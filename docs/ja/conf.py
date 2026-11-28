"""Sphinx configuration for the Japanese documentation. It reuses docs/conf.py and changes only what is Japanese.

The site is built into ja/ of the English site, so one deployment serves both. docs/ja/README.md has the commands.
"""

import runpy
from pathlib import Path

english = runpy.run_path(str(Path(__file__).resolve().parents[1] / "conf.py"))
globals().update(english)

language = "ja"
html_title = "Jabara 日本語ドキュメント"
html_theme_options = {**english["html_theme_options"], "source_directory": "docs/ja/"}

# The English conf.py excludes ja/ and uses docs/_templates; here the folders are the Japanese tree's own.
exclude_patterns = ["_build", "_templates", "README.md"]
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

# Sphinx's own catalog is Japanese too; locale/ overrides the one string of it that breaks the reStructuredText.
locale_dirs = ["locale"]
