"""Tests of the script that writes the downloadable tutorial notebooks."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "build_docs_notebooks.py"

HEADER = "---\nfile_format: mystnb\nkernelspec:\n  name: python3\n---\n"


@pytest.fixture
def notebooks():
    spec = importlib.util.spec_from_file_location("build_docs_notebooks", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cells(notebook):
    return [(cell.cell_type, cell.source) for cell in notebook.cells]


def test_code_cells_and_python_blocks_become_code_cells(notebooks):
    page = HEADER + (
        "# Title\n\nText with {class}`~hypermri.Study`.\n\n"
        "```{code-cell} ipython3\nx = 1\n```\n\n"
        "```python\nscan.plot()\n```\n"
    )
    cells = _cells(notebooks.tutorial_notebook(page))
    assert cells == [
        ("markdown", "# Title\n\nText with `Study`."),
        ("code", "x = 1"),
        ("code", "scan.plot()"),
    ]


def test_build_only_cells_and_raw_blocks_are_left_out(notebooks):
    page = HEADER + (
        "(target)=\n# Title\n\n"
        "```{code-cell} ipython3\n:tags: [remove-cell]\n\npath = 'build'\n```\n\n"
        "```{code-cell} ipython3\n:tags: [remove-input]\n\nstatic()\n```\n\n"
        "```{code-cell} ipython3\n:tags: [remove-stderr]\n\nstudy = load()\n```\n\n"
        "```{raw} html\n<iframe></iframe>\n```\n\n"
        "````{only} bssfp_views\n```{raw} html\n<iframe></iframe>\n```\n````\n"
    )
    notebook = notebooks.tutorial_notebook(page)
    assert _cells(notebook) == [("markdown", "# Title"), ("code", "study = load()")]
    assert notebook.cells[1].metadata["tags"] == ["remove-stderr"]


def test_cell_skipped_by_the_build_runs_in_the_notebook(notebooks):
    """A cell the build skips is a normal code cell in the downloaded notebook."""
    page = HEADER + (
        "# Title\n\n"
        "```{code-cell} ipython3\n:tags: [skip-execution]\n\nfit = slow()\n```\n"
    )
    notebook = notebooks.tutorial_notebook(page)
    assert _cells(notebook) == [("markdown", "# Title"), ("code", "fit = slow()")]
    assert "tags" not in notebook.cells[1].metadata


def test_code_block_directive_stays_text(notebooks):
    page = HEADER + "Save masks:\n\n```{code-block} python\nsave(path)\n```\n"
    cells = _cells(notebooks.tutorial_notebook(page))
    assert cells == [("markdown", "Save masks:\n\n```python\nsave(path)\n```")]


def test_unknown_directive_and_plain_markdown_are_rejected(notebooks):
    with pytest.raises(ValueError, match="directive {note}"):
        notebooks.tutorial_notebook(HEADER + "```{note}\nText\n```\n", "page.md")
    with pytest.raises(ValueError, match="not a MyST text notebook"):
        notebooks.tutorial_notebook("# Overview\n", "index.md")
    with pytest.raises(ValueError, match="not closed"):
        notebooks.tutorial_notebook(HEADER + "```python\nx = 1\n", "page.md")


def test_every_tutorial_page_converts_to_a_valid_notebook(notebooks, tmp_path):
    pages = notebooks.tutorial_pages()
    assert "index.md" not in [page.name for page in pages]
    assert "pyruvate_phip_rat_kidney.md" in [page.name for page in pages]

    written = notebooks.build_notebooks(tmp_path)

    assert [path.name for path in written] == [f"{page.stem}.ipynb" for page in pages]
    for path in written:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        code = [cell for cell in notebook.cells if cell.cell_type == "code"]
        assert code, path.name
        assert all(not cell.outputs for cell in code)
        assert not any("HYPERMRI_DOCS_PHANTOM" in cell.source for cell in code)


def test_notebook_dir_writes_the_notebooks_binder_opens(notebooks, tmp_path):
    """binder/postBuild writes the same notebooks into a plain folder."""
    output = tmp_path / "notebooks"
    assert notebooks.main(["--notebook-dir", str(output)]) == 0

    pages = notebooks.tutorial_pages()
    assert sorted(path.name for path in output.iterdir()) == sorted(
        f"{page.stem}.ipynb" for page in pages
    )
    postbuild = (ROOT / "binder" / "postBuild").read_text("utf-8")
    assert "build_docs_notebooks.py --notebook-dir notebooks" in postbuild


def test_binder_start_limits_blas_to_one_thread():
    """binder/start runs JupyterLab with one BLAS thread per library.

    A Binder session may use one CPU but sees all host cores; with the default
    thread count one spectral fit of the PHIP tutorial did not finish in 300 s
    on mybinder.org, with one thread it took 138 s.
    """
    start = ROOT / "binder" / "start"
    text = start.read_text("utf-8")
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert f"export {variable}=1" in text
    assert text.rstrip().endswith('exec "$@"')
    assert os.access(start, os.X_OK)


BLAS_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _blas_threads_after_conf(read_the_docs):
    """BLAS thread variables after ``docs/source/conf.py`` ran in a fresh Python."""
    env = {k: v for k, v in os.environ.items() if k not in BLAS_VARIABLES}
    env.pop("READTHEDOCS", None)
    if read_the_docs:
        env["READTHEDOCS"] = "True"
    code = (
        "import os, runpy; runpy.run_path('conf.py'); "
        f"print([os.environ.get(v) for v in {BLAS_VARIABLES!r}])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT / "docs" / "source",
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip().splitlines()[-1]


def test_read_the_docs_build_limits_blas_to_one_thread():
    """On Read the Docs the docs build uses one BLAS thread per library.

    The build container may see more cores than it may use, as on Binder, and
    the spectral fits of the PHIP tutorial ran into the 15-minute limit.
    """
    assert _blas_threads_after_conf(read_the_docs=True) == "['1', '1', '1']"


def test_local_docs_build_keeps_the_blas_threads():
    """Other builds leave the BLAS thread count to the libraries."""
    assert _blas_threads_after_conf(read_the_docs=False) == "[None, None, None]"
