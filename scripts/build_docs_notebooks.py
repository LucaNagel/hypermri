#!/usr/bin/env python3
"""Write the downloadable Jupyter notebooks of the tutorial pages.

Each tutorial in ``docs/source/tutorials`` is a MyST text notebook. The
documentation build converts every one of them into an ``.ipynb`` file in
``_static/notebooks`` of the built HTML documentation, and the top of the
tutorial page links to it (see ``docs/source/conf.py`` and
``docs/source/_templates/notebook-download.html``). The notebooks are not part
of the repository.

A downloaded notebook holds what a reader runs in Jupyter, without outputs:

* ``{code-cell}`` blocks become code cells, except those tagged
  ``remove-cell`` or ``remove-input``, which only serve the documentation
  build (its data path, a static stand-in for an interactive figure);
* a ``{code-cell}`` tagged ``skip-execution``, which the documentation build
  does not run because it takes too long there, becomes an ordinary code cell
  without that tag, so that it runs in Jupyter;
* ordinary ``python`` and ``ipython`` code blocks become code cells, because
  they hold the interactive steps the build cannot run;
* ``{code-block}`` blocks stay in the text as an example that is not run;
* ``{raw}`` and ``{only}`` blocks (saved views, HTML) are left out;
* Sphinx roles such as ``{class}`Study``` become plain text.

To write the notebooks by hand into an existing build::

    sphinx-build -b html docs/source docs/_build/html
    python scripts/build_docs_notebooks.py

Binder (``binder/postBuild``) writes the same notebooks into the folder
``notebooks`` of the repository::

    python scripts/build_docs_notebooks.py --notebook-dir notebooks
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import nbformat

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "docs" / "source"
BUILD_DIR = PROJECT_ROOT / "docs" / "_build" / "html"

TUTORIAL_FOLDER = "tutorials"
"""Folder below the documentation source whose text notebooks are converted."""

NOTEBOOK_FOLDER = "_static/notebooks"
"""Folder of the built documentation that receives the ``.ipynb`` files."""

_FENCE = re.compile(r"^(?P<ticks>`{3,})(?P<info>.*)$")
_ROLE = re.compile(r"\{(?P<role>[a-z:]+)\}`(?P<text>[^`]+)`")
_CODE_ROLES = {"class", "func", "meth", "attr", "mod", "data", "obj", "exc"}
_BUILD_ONLY_TAGS = {"remove-cell", "remove-input"}
_BUILD_ONLY_CELL_TAGS = {"skip-execution"}
_DROPPED_DIRECTIVES = {"raw", "only"}


def tutorial_pages(source_dir: Path = SOURCE_DIR) -> list[Path]:
    """Return the tutorial pages that are MyST text notebooks.

    Parameters
    ----------
    source_dir : pathlib.Path
        Source folder of the Sphinx documentation.

    Returns
    -------
    list of pathlib.Path
        ``tutorials/*.md`` files whose front matter sets
        ``file_format: mystnb``, sorted by name. The overview page is not
        a notebook and is not returned.
    """
    pages = sorted((source_dir / TUTORIAL_FOLDER).glob("*.md"))
    return [page for page in pages if _front_matter(page.read_text("utf-8"))[0]]


def _front_matter(text: str) -> tuple[dict[str, str], list[str]]:
    """Split a page into its notebook front matter and its body lines.

    Returns an empty mapping when the page is not a MyST text notebook.
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, lines
    end = next(
        (index for index, line in enumerate(lines[1:], 1) if line.strip() == "---"),
        None,
    )
    if end is None:
        return {}, lines
    header = lines[1:end]
    if not any(line.strip() == "file_format: mystnb" for line in header):
        return {}, lines
    return {"header": "\n".join(header)}, lines[end + 1 :]


def _plain_role(match: re.Match) -> str:
    """Return the reader-facing text of one Sphinx role."""
    role = match.group("role").split(":")[-1]
    text = match.group("text")
    titled = re.fullmatch(r"(?P<title>.+?)\s*<[^>]+>", text)
    if titled:
        return titled.group("title")
    if text.startswith("~"):
        text = text[1:].rsplit(".", 1)[-1]
    return f"`{text}`" if role in _CODE_ROLES else text


def _markdown_cell(lines: list[str]):
    """Return a markdown cell of ``lines``, or None when they are blank."""
    text = "\n".join(lines).strip("\n")
    if not text.strip():
        return None
    return nbformat.v4.new_markdown_cell(_ROLE.sub(_plain_role, text))


def _code_cell_options(body: list[str]) -> tuple[list[str], list[str]]:
    """Split the ``:tags:`` options from the source of a ``{code-cell}``."""
    tags: list[str] = []
    index = 0
    while index < len(body) and body[index].startswith(":"):
        key, _, value = body[index][1:].partition(":")
        if key.strip() == "tags":
            tags = [tag.strip() for tag in value.strip().strip("[]").split(",")]
        index += 1
    while index < len(body) and not body[index].strip():
        index += 1
    return [tag for tag in tags if tag], body[index:]


def tutorial_notebook(text: str, name: str = "page") -> nbformat.NotebookNode:
    """Convert one MyST text notebook into a Jupyter notebook without outputs.

    Parameters
    ----------
    text : str
        Content of a tutorial page with ``file_format: mystnb`` front matter.
    name : str
        Name of the page, used in error messages.

    Returns
    -------
    nbformat.NotebookNode
        Notebook in format version 4 with markdown and code cells in page
        order and a Python 3 kernel. No cell has outputs or an execution
        count.

    Raises
    ------
    ValueError
        If the page is not a MyST text notebook, a code fence is not closed,
        or the page uses a directive the conversion does not know.

    Examples
    --------
    >>> page = "---\\nfile_format: mystnb\\n---\\n# Title\\n```python\\nx = 1\\n```\\n"
    >>> [cell.cell_type for cell in tutorial_notebook(page).cells]
    ['markdown', 'code']
    """
    header, lines = _front_matter(text)
    if not header:
        raise ValueError(f"{name}: not a MyST text notebook (file_format: mystnb).")

    cells = []
    markdown: list[str] = []

    def flush_markdown():
        cell = _markdown_cell(markdown)
        if cell is not None:
            cells.append(cell)
        markdown.clear()

    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("(") and line.rstrip().endswith(")="):
            index += 1  # a MyST reference target
            continue
        fence = _FENCE.match(line)
        if fence is None:
            markdown.append(line)
            index += 1
            continue

        ticks, info = fence.group("ticks"), fence.group("info").strip()
        end = next(
            (
                position
                for position in range(index + 1, len(lines))
                if lines[position].rstrip() == ticks
            ),
            None,
        )
        if end is None:
            raise ValueError(
                f"{name}: the code block in line {index + 1} is not closed."
            )
        body = lines[index + 1 : end]
        index = end + 1

        directive = re.fullmatch(r"\{(?P<name>[a-z-]+)\}\s*(?P<argument>.*)", info)
        if directive is None:
            if info in {"python", "ipython", "ipython3"}:
                flush_markdown()
                cells.append(nbformat.v4.new_code_cell("\n".join(body)))
            else:
                markdown.extend([ticks + info, *body, ticks])
            continue

        kind = directive.group("name")
        if kind == "code-cell":
            tags, source = _code_cell_options(body)
            if _BUILD_ONLY_TAGS.isdisjoint(tags):
                flush_markdown()
                cell = nbformat.v4.new_code_cell("\n".join(source))
                kept_tags = [tag for tag in tags if tag not in _BUILD_ONLY_CELL_TAGS]
                if kept_tags:
                    cell.metadata["tags"] = kept_tags
                cells.append(cell)
        elif kind == "code-block":
            language = directive.group("argument") or ""
            markdown.extend([ticks + language, *body, ticks])
        elif kind not in _DROPPED_DIRECTIVES:
            raise ValueError(
                f"{name}: the directive {{{kind}}} cannot be converted into a "
                "notebook; add it to scripts/build_docs_notebooks.py."
            )
    flush_markdown()

    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    notebook.metadata["language_info"] = {"name": "python"}
    nbformat.validate(notebook)
    return notebook


def build_notebooks(build_dir: Path, source_dir: Path = SOURCE_DIR) -> list[Path]:
    """Write one notebook per tutorial page into a built HTML documentation.

    Parameters
    ----------
    build_dir : pathlib.Path
        Output folder of the Sphinx HTML builder; the notebooks are written
        to its ``_static/notebooks`` folder.
    source_dir : pathlib.Path
        Source folder of the documentation.

    Returns
    -------
    list of pathlib.Path
        Written files, as :func:`write_notebooks` returns them.

    Raises
    ------
    ValueError
        If a tutorial page cannot be converted (see :func:`tutorial_notebook`).
    """
    return write_notebooks(build_dir / NOTEBOOK_FOLDER, source_dir)


def write_notebooks(output: Path, source_dir: Path = SOURCE_DIR) -> list[Path]:
    """Write one notebook per tutorial page into a folder.

    Parameters
    ----------
    output : pathlib.Path
        Folder that receives the notebooks; it is created if missing.
    source_dir : pathlib.Path
        Source folder of the documentation.

    Returns
    -------
    list of pathlib.Path
        Written files, ``<page name>.ipynb`` for every page of
        :func:`tutorial_pages`. Existing files of the same name are
        overwritten.

    Raises
    ------
    ValueError
        If a tutorial page cannot be converted (see :func:`tutorial_notebook`).
    """
    output.mkdir(parents=True, exist_ok=True)
    written = []
    for page in tutorial_pages(source_dir):
        notebook = tutorial_notebook(page.read_text("utf-8"), page.name)
        path = output / f"{page.stem}.ipynb"
        nbformat.write(notebook, path)
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and write the tutorial notebooks.

    Parameters
    ----------
    argv : list of str or None
        Command-line arguments without the program name; None reads
        ``sys.argv``.

    Returns
    -------
    int
        Process exit code, 0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--build-dir",
        type=Path,
        default=BUILD_DIR,
        help="built HTML documentation to add the notebooks to",
    )
    target.add_argument(
        "--notebook-dir",
        type=Path,
        help="folder to write the notebooks to directly, for example for Binder",
    )
    args = parser.parse_args(argv)
    if args.notebook_dir is not None:
        written = write_notebooks(args.notebook_dir)
    else:
        written = build_notebooks(args.build_dir)
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
