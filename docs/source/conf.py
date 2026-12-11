# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# add path of source:
import os
import sys

# Read the Docs may give a build fewer CPUs than its host has cores. BLAS then
# starts one thread per host core and the threads slow each other down, as on
# Binder (binder/start). The notebook kernels and the fits of the example
# views therefore use one thread per BLAS library. Set before NumPy loads.
ON_READTHEDOCS = os.environ.get("READTHEDOCS") == "True"
if ON_READTHEDOCS:
    for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_variable, "1")

sys.path.insert(0, os.path.abspath("../../src"))  # for the source code
sys.path.insert(0, os.path.abspath("external_docs"))  # for git submodule docs

from hypermri.datasets import is_dataset_cached  # noqa: E402

# Ensure Matplotlib writes caches to a writable location during docs builds.
_docs_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_docs_dir, "_build", "mplconfig"))


# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "HyperMRI"
copyright = "2026, HyperMRI contributors"
author = "HyperMRI contributors"
try:
    from importlib.metadata import version as package_version

    release = package_version("hypermri")
except Exception:
    release = "unknown"
version = release

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",  # For NumPy-style docstrings
    "sphinx.ext.autosummary",
    "sphinx_autodoc_typehints",  # Type hint rendering in signatures
    "sphinx.ext.mathjax",  # For equations to be displayed nicely
    "sphinx.ext.intersphinx",
    "myst_nb",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxcontrib.mermaid",
]

autosummary_generate = True

napoleon_google_docstring = False
napoleon_numpy_docstring = True

# sphinx_autodoc_typehints inserts ``:rtype: None`` after the last field of a
# docstring, which lands inside a following "Examples" or "Notes" block and
# breaks its markup. A None return carries no information for the reader.
typehints_document_rtype_none = False

if os.environ.get("HYPERMRI_ENABLE_INTERSPHINX", "").lower() in {"1", "true", "yes"}:
    intersphinx_mapping = {
        "python": ("https://docs.python.org/3", None),
        "numpy": ("https://numpy.org/doc/stable/", None),
        "scipy": ("https://docs.scipy.org/doc/scipy/", None),
        "xarray": ("https://docs.xarray.dev/en/stable/", None),
    }
else:
    intersphinx_mapping = {}

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "dollarmath",
]

myst_heading_anchors = 3

# Allow warning-as-error documentation builds in offline environments. The
# external inventories are useful when available, but missing network access
# should not make local docs validation fail.
suppress_warnings = [
    # Avoid failing local warning-as-error builds on external references pulled
    # in from third-party autodoc docstrings.
    "ref.ref",
]

# Tutorials are MyST text notebooks (``.md`` with a ``file_format: mystnb``
# header) that myst-nb executes during the build. Results are cached in
# ``docs/_build/.jupyter_cache`` and reused until a page's code changes.
nb_execution_mode = os.environ.get("HYPERMRI_DOCS_EXECUTE", "cache")
nb_execution_timeout = int(os.environ.get("HYPERMRI_DOCS_TIMEOUT", "900"))
nb_execution_raise_on_error = True
nb_execution_show_tb = True
nb_merge_streams = True

# Pages that read the public Lego phantom (Zenodo 10.5281/zenodo.4048253) run
# only where that folder exists; elsewhere they show their code without
# output. Their viewer snapshots are committed files in ``_static/snapshots``
# (``scripts/build_docs_snapshots.py``), so they stay interactive either way.
PHANTOM_FOLDER = "20200612_094625_lego_phantom_3_1_2"
PHANTOM_PAGES = [
    "tutorials/loading.md",
    "tutorials/reconstruction.md",
    "tutorials/viewer.md",
]


def _find_phantom() -> str | None:
    """Return the local Lego phantom folder, or None when it is not present."""
    repository = os.path.abspath(os.path.join(_docs_dir, ".."))
    candidates = [os.environ.get("HYPERMRI_DOCS_PHANTOM", "")]
    for root in (
        os.environ.get("HYPERMRI_TEST_DATA", ""),
        os.path.join(repository, "tests", "data"),
        os.path.join(repository, "examples"),
    ):
        if root:
            candidates.append(os.path.join(root, PHANTOM_FOLDER))
    return next((path for path in candidates if path and os.path.isdir(path)), None)


_phantom = _find_phantom()
if _phantom is None:
    nb_execution_excludepatterns = list(PHANTOM_PAGES)
else:
    # The executed pages read this variable in a hidden cell.
    os.environ["HYPERMRI_DOCS_PHANTOM"] = _phantom
    nb_execution_excludepatterns = []

# Pages that read the hyperpolarized bSSFP example run only where it is in the
# dataset cache; Read the Docs downloads it before the build. With the data,
# the HTML build also writes the views of these pages and of the landing page
# to ``_static/generated`` and sets the tag ``bssfp_views``, which shows them.
# The PHIP tutorial works the same way with the tag ``phip_views``.
BSSFP_DATASET = "hp_pyruvate_bssfp_mouse"
BSSFP_PAGES = [
    "getting_started/first_look.md",
    "tutorials/pyruvate_bssfp.md",
]
_has_bssfp = is_dataset_cached(BSSFP_DATASET)
if not _has_bssfp:
    nb_execution_excludepatterns += BSSFP_PAGES

# The PHIP pyruvate tutorial reads its example dataset the same way; without
# it the page shows its code without output.
PHIP_DATASET = "hp_pyruvate_phip_rat_kidney"
PHIP_PAGES = ["tutorials/pyruvate_phip_rat_kidney.md"]
_has_phip = is_dataset_cached(PHIP_DATASET)
if not _has_phip:
    nb_execution_excludepatterns += PHIP_PAGES

# Tag that shows the views of a dataset, and whether its data are cached.
EXAMPLE_VIEW_TAGS = {
    BSSFP_DATASET: ("bssfp_views", _has_bssfp),
    PHIP_DATASET: ("phip_views", _has_phip),
}

# Read the Docs stops a build after 15 minutes. There the build leaves out the
# saved view that fits the four PHIP shots again, and the page omits it; every
# other build writes it and sets the tag ``phip_fit_view``, which shows it.
PHIP_FIT_VIEW = ("phip_stacked_fit", "phip_fit_view")

# Builders of the website. Only they write the example views, the tutorial
# notebooks and the card images; the epub builder also has the format "html"
# but cannot show them, so ``app.builder.format`` is not a sufficient check.
WEBSITE_BUILDERS = ("html", "dirhtml")

templates_path = ["_templates"]
exclude_patterns = [
    "api/generated/**",
    "tutorials/to dos.md",  # Untracked local notes, not published documentation.
]


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# html_theme = "alabaster"
# html_theme = 'press'
html_theme = "pydata_sphinx_theme"

html_title = "HyperMRI documentation"

html_static_path = ["_static"]

# ``tutorial_notebooks`` is filled when the builder starts (see setup below).
# ``binder_ref`` is the Git branch or tag that the Binder button of a tutorial
# starts: the one Read the Docs builds this version from, locally ``main``.
html_context = {
    "tutorial_notebooks": [],
    "binder_ref": os.environ.get("READTHEDOCS_GIT_IDENTIFIER", "main"),
}

html_css_files = [
    # "css/numpy-theme.css",
    "css/custom.css",  # This will override specific properties
]


html_theme_options = {
    "logo": {
        "text": "hypermri",
    },
    "navbar_start": ["navbar-logo"],
    "navbar_center": ["navbar-nav"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "show_toc_level": 2,
    "show_nav_level": 2,
    "navigation_depth": 4,
    "use_edit_page_button": False,
    "collapse_navigation": False,
    "header_links_before_dropdown": 4,
    "secondary_sidebar_items": {
        "**": ["page-toc", "sourcelink"],
        "index": [],
    },
    "navbar_align": "left",
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/LucaNagel/hypermri",
            "icon": "fa-brands fa-github",
        },
    ],
    # Link to the downloadable notebook at the top of each tutorial page.
    "article_header_end": ["notebook-download.html"],
    "footer_start": ["copyright"],
    "footer_end": ["theme-version"],
}


autodoc_member_order = "groupwise"

# Use a light syntax theme for the default light page background and
# a separate dark theme when the user switches the site to dark mode.
pygments_style = "sphinx"
pygments_dark_style = "github-dark"


# Do not show "Created using Sphinx" footer
html_show_sphinx = False


def setup(app):
    def _qualify_builtin_type_references(app, doctree):
        """Disambiguate builtin class references from handler type properties."""
        from sphinx import addnodes

        for node in doctree.findall(addnodes.pending_xref):
            if (
                node.get("refdomain") == "py"
                and node.get("reftype") == "class"
                and node.get("reftarget") == "type"
            ):
                node["reftarget"] = "builtins.type"

    app.connect("doctree-read", _qualify_builtin_type_references)
    app.connect("builder-inited", _show_example_views)
    app.connect("builder-inited", _list_tutorial_notebooks)
    app.connect("build-finished", _write_tutorial_notebooks)
    # The card images are photographed from the views, so the views come first.
    app.connect("build-finished", _write_example_views)
    app.connect("build-finished", _write_tutorial_thumbnails)


def _load_script(name):
    """Import a documentation script from the ``scripts`` folder."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look up their module
    spec.loader.exec_module(module)
    return module


def _show_example_views(app):
    """Set the tag of each example dataset whose views this build writes."""
    from sphinx.util import logging

    for dataset, (tag, cached) in EXAMPLE_VIEW_TAGS.items():
        if not cached:
            logging.getLogger(__name__).info(
                "Dataset %s is not in the cache: its pages show code without "
                "output. Run 'hypermri-download-example-data %s' to add the output.",
                dataset,
                dataset,
            )
        elif app.builder.name in WEBSITE_BUILDERS:
            app.tags.add(tag)
            if dataset == PHIP_DATASET and not ON_READTHEDOCS:
                app.tags.add(PHIP_FIT_VIEW[1])


def _list_tutorial_notebooks(app):
    """Name the pages that link to their notebook at the top.

    ``html_context["tutorial_notebooks"]`` holds the page names, for example
    ``"tutorials/loading"``; ``_templates/notebook-download.html`` reads it.
    """
    pages = _load_script("build_docs_notebooks").tutorial_pages()
    app.config.html_context["tutorial_notebooks"] = [
        f"tutorials/{page.stem}" for page in pages
    ]


def _write_tutorial_notebooks(app, exception):
    """Write the downloadable notebooks of the tutorials into the HTML build.

    Every tutorial page links to its notebook, so an error stops the build.
    """
    from pathlib import Path

    if exception is None and app.builder.name in WEBSITE_BUILDERS:
        _load_script("build_docs_notebooks").build_notebooks(Path(app.outdir))


def _write_example_views(app, exception):
    """Write the views of the cached example datasets into the HTML build.

    They hold measured data of many slices and are too large for the
    repository. An error stops the build, because the pages link to them.
    Without the tag ``phip_fit_view`` the stacked PHIP fit view is left out.
    """
    from pathlib import Path

    if exception is not None or app.builder.name not in WEBSITE_BUILDERS:
        return
    view, view_tag = PHIP_FIT_VIEW
    for dataset, (tag, _cached) in EXAMPLE_VIEW_TAGS.items():
        if app.tags.has(tag):
            skip = set()
            if dataset == PHIP_DATASET and not app.tags.has(view_tag):
                skip = {view}
            _load_script("build_docs_snapshots").build_example_views(
                dataset, Path(app.outdir) / "_static" / "generated", skip=skip
            )


def _write_tutorial_thumbnails(app, exception):
    """Photograph the tutorial card images into the finished HTML build.

    The images come from the built pages and are not kept in the repository.
    Without Playwright, a browser or network access the cards show only
    their icon and text, so a failure is reported and never stops the build.
    """
    from pathlib import Path

    from sphinx.util import logging

    if exception is not None or app.builder.name not in WEBSITE_BUILDERS:
        return
    logger = logging.getLogger(__name__)
    try:
        thumbnails = _load_script("build_docs_thumbnails")
        names = sorted(thumbnails.THUMBNAILS)
        if not app.tags.has("bssfp_views"):
            names.remove("pyruvate_bssfp")
        if not app.tags.has("phip_views"):
            names.remove("pyruvate_phip_rat_kidney")
        written = thumbnails.build_thumbnails(Path(app.outdir), names)
    except Exception as error:  # noqa: BLE001 - the images are optional
        logger.info("Tutorial card images skipped: %s", error)
    else:
        logger.info("Tutorial card images written: %d", len(written))
