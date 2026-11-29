"""Sphinx configuration for mesoq."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mesoq  # noqa: E402

# The tutorials live in ../notebooks (where CI executes them); copy them in.
_tut = Path(__file__).parent / "tutorials"
_tut.mkdir(exist_ok=True)
for _nb in sorted((ROOT / "notebooks").glob("*.ipynb")):
    shutil.copy2(_nb, _tut / _nb.name)

project = "mesoq"
author = "Ismaila Amadou Deh"
copyright = "2026, Ismaila Amadou Deh"  # noqa: A001
release = mesoq.__version__
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_autodoc_typehints",
    "myst_nb",
]

source_suffix = {".rst": "restructuredtext", ".md": "myst-nb", ".ipynb": "myst-nb"}
exclude_patterns = ["_build", "**.ipynb_checkpoints", "jupyter_execute"]
templates_path = ["_templates"]

autosummary_generate = True
autodoc_default_options = {"members": True, "show-inheritance": True, "inherited-members": False}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
typehints_use_signature = False
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_rtype = False

myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
# Notebooks are executed (and validated) by the CI ``notebooks`` job; the
# committed outputs are rendered as is. Set MESOQ_DOCS_EXECUTE=1 to rerun.
nb_execution_mode = "force" if os.environ.get("MESOQ_DOCS_EXECUTE") else "off"
nb_execution_timeout = 900

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
}

html_theme = "furo"
html_title = f"mesoq {release}"
html_static_path = ["_static"]

# ---------------------------------------------------------------- LaTeX / PDF
latex_engine = "pdflatex"
latex_documents = [("index", "mesoq.tex", "mesoq Documentation", author, "manual")]
latex_elements = {
    "papersize": "a4paper",
    "pointsize": "10pt",
    "preamble": r"""
\usepackage{amsmath,amssymb}
\usepackage{braket}
\DeclareUnicodeCharacter{2212}{-}
\DeclareUnicodeCharacter{03B1}{$\alpha$}
\DeclareUnicodeCharacter{03BA}{$\kappa$}
\DeclareUnicodeCharacter{03C1}{$\rho$}
\DeclareUnicodeCharacter{03C9}{$\omega$}
\DeclareUnicodeCharacter{0393}{$\Gamma$}
\DeclareUnicodeCharacter{03C6}{$\varphi$}
\DeclareUnicodeCharacter{03C3}{$\sigma$}
\DeclareUnicodeCharacter{03A3}{$\Sigma$}
\DeclareUnicodeCharacter{03B7}{$\eta$}
\DeclareUnicodeCharacter{03BE}{$\xi$}
\DeclareUnicodeCharacter{03C7}{$\chi$}
\DeclareUnicodeCharacter{0394}{$\Delta$}
\DeclareUnicodeCharacter{03A9}{$\Omega$}
\DeclareUnicodeCharacter{03B3}{$\gamma$}
\DeclareUnicodeCharacter{03C4}{$\tau$}
\DeclareUnicodeCharacter{00B1}{$\pm$}
\DeclareUnicodeCharacter{2248}{$\approx$}
\DeclareUnicodeCharacter{2264}{$\leq$}
\DeclareUnicodeCharacter{2265}{$\geq$}
\DeclareUnicodeCharacter{226A}{$\ll$}
\DeclareUnicodeCharacter{2192}{$\to$}
\DeclareUnicodeCharacter{00B2}{$^2$}
\DeclareUnicodeCharacter{2081}{$_1$}
\DeclareUnicodeCharacter{2082}{$_2$}
\DeclareUnicodeCharacter{2207}{$\nabla$}
\DeclareUnicodeCharacter{221A}{$\sqrt{}$}
\DeclareUnicodeCharacter{00D7}{$\times$}
\DeclareUnicodeCharacter{2013}{--}
\DeclareUnicodeCharacter{0179}{\'Z}
\DeclareUnicodeCharacter{03C0}{$\pi$}
\DeclareUnicodeCharacter{00B7}{$\cdot$}
\DeclareUnicodeCharacter{2297}{$\otimes$}
\DeclareUnicodeCharacter{27E8}{$\langle$}
\DeclareUnicodeCharacter{27E9}{$\rangle$}
\DeclareUnicodeCharacter{0127}{$\hbar$}
\DeclareUnicodeCharacter{017B}{\.Z}
\DeclareUnicodeCharacter{017C}{\.z}
""",
}
