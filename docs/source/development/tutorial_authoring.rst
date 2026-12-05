Writing tutorials
=================

Tutorials live in ``docs/source/tutorials`` as MyST text notebooks
(``.md`` files with ``file_format: mystnb``). The documentation build runs
their code cells with myst-nb and shows the real output, so a tutorial that
no longer matches the code fails the build. Notebook files (``.ipynb``) are
not committed.

Use the public loading, analysis and viewer APIs. Keep scientific defaults in
the modules that own them instead of copying an algorithm into a page.

Start from synthetic data
-------------------------

A synthetic example runs everywhere and can be checked against known
parameters. State units, dimensions and physical assumptions. For example,
this snippet generates a noiseless 32-sample complex FID, with times in
seconds and frequency in Hz:

.. code-block:: python

   import numpy as np

   from hypermri.analysis.spectroscopy import generate_fid
   from hypermri.utils.time.temporal import calc_sampling_time_axis

   time_s = calc_sampling_time_axis(npoints=32, dwell_time_s=0.0005)
   fid = generate_fid(time_axis_s=time_s, t2_s=0.025, freq_hz=80.0, noise_std=0.0)
   assert fid.shape == time_s.shape

This exact snippet is executed by ``tests/unit/test_tutorial_authoring.py``.
The fitting tutorial follows the same rule: its signal is the fixture of
``tests/fixtures/synthetic_spectroscopy_uncertainty.py``, whose numbers are
checked by unit tests.

Page structure
--------------

A tutorial page starts with this front matter:

.. code-block:: yaml

   ---
   file_format: mystnb
   kernelspec:
     name: python3
     display_name: Python 3
   ---

Executed code goes into ``{code-cell} ipython3`` blocks. Interactive steps
that cannot run during the build (drawing a mask, clicking a button) go into
ordinary ``python`` code blocks. Show the viewer with a saved snapshot instead
of executing it in the build:

.. code-block:: html

   <iframe class="hm-snapshot" src="../_static/snapshots/rare.html"
           loading="lazy" title="RARE scan in the HyperMRI viewer"></iframe>

inside a ``{raw} html`` block. ``scripts/build_docs_snapshots.py`` writes
these files; add a new snapshot there and run it with the phantom folder.
The documentation build photographs the preview images of the tutorial
overview from these files with ``scripts/build_docs_thumbnails.py``; the
images are not committed.

Measurement data
----------------

The pages in ``BSSFP_PAGES`` of ``docs/source/conf.py`` use the example dataset
``hp_pyruvate_bssfp_mouse`` (Zenodo DOI 10.5281/zenodo.24742011). Read the Docs
downloads it before the build. The files are restricted, so the download needs
the token of a Zenodo share link (the part after ``token=`` in the link) in the
environment variable ``HYPERMRI_ZENODO_TOKEN``. On Read the Docs, keep this
variable non-public. Locally, set the variable and run::

   hypermri-download-example-data hp_pyruvate_bssfp_mouse

Without the dataset these pages show their code without output. With it, the
HTML build runs them, writes the views in ``EXAMPLE_VIEWS`` of
``scripts/build_docs_snapshots.py`` to ``_static/generated`` of the build and
sets the tag ``bssfp_views``; ``EXAMPLE_VIEWS`` holds the views of each
dataset. These views are too large for the repository.
Put their iframes in an ``{only} bssfp_views`` block. Saved views leave out the
animal's name and ID; do not print ``params``, ``study.subject`` or the
subject rows of ``paper_summary`` on a page.

The other pages with measured data use the public Lego phantom (BrukerAPI test data,
Zenodo DOI 10.5281/zenodo.4048253). Each page shows the user's path in a
visible cell and reads the build's copy in a hidden one:

.. code-block:: python

   # cell tagged remove-cell
   import os

   study_path = Path(os.environ["HYPERMRI_DOCS_PHANTOM"])

``docs/source/conf.py`` looks for the phantom in ``HYPERMRI_DOCS_PHANTOM``,
``HYPERMRI_TEST_DATA``, ``tests/data`` and ``examples``. When it is missing,
the phantom pages listed in ``PHANTOM_PAGES`` are shown without running them;
add a new phantom page to that list.

The page ``tutorials/pyruvate_phip_rat_kidney.md`` (``PHIP_PAGES``) uses the
example dataset ``hp_pyruvate_phip_rat_kidney`` (Zenodo DOI
10.5281/zenodo.24862308) in the same way. Its files are restricted as well;
each Zenodo record has its own share link, so its token goes into
``HYPERMRI_ZENODO_TOKEN_PHIP``::

   hypermri-download-example-data hp_pyruvate_phip_rat_kidney

Its views in ``EXAMPLE_VIEWS`` are shown in ``{only} phip_views`` blocks.

Do not add private scanner data or identifying metadata to make a page run.
``src/hypermri/datasets/registry.json`` owns the metadata of every public
dataset.

Downloadable notebooks
----------------------

The top of every tutorial page links to the page as a Jupyter notebook.
After the HTML build, ``scripts/build_docs_notebooks.py`` converts each
tutorial into ``_static/notebooks/<page>.ipynb`` of the build; the notebooks
are not committed. A notebook contains what a reader runs:

- ``{code-cell}`` blocks become code cells, except those tagged
  ``remove-cell`` or ``remove-input``, which only serve the build (its data
  path, a static stand-in for an interactive figure);
- ``python`` code blocks become code cells too: they hold the interactive
  steps the build cannot run, such as ``scan.plot()``;
- ``{code-block} python`` blocks stay text, for an example that must not run
  as it stands, for example because it needs a file of the reader's own;
- ``{raw}`` and ``{only}`` blocks are left out.

A directive the conversion does not know stops the build; add it to the
script.

Building
--------

::

   sphinx-build -E -a -b html docs/source docs/_build/html -W --keep-going

Executed outputs are cached in ``docs/_build/.jupyter_cache``; a page runs
again when its code changes. ``HYPERMRI_DOCS_EXECUTE=force`` runs every page,
``off`` none. The build must finish without warnings.
