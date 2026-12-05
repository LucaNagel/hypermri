API reference
=============

The functions and classes of HyperMRI, documented from the source code. The
pages follow the path the data take: load a study, reconstruct its scans,
analyse the labelled arrays and look at them in the viewer.

.. admonition:: What is stable?
   :class: tip

   Only the names on :doc:`public` are covered by the compatibility promise.
   Everything else documented here is Beta or internal and may change between
   ``0.x`` releases; :doc:`../support` lists the supported vendors and
   sequences.

Start here
----------

Most work starts with a :class:`~hypermri.Study`. Its scans hold their data as
labelled :class:`xarray.DataArray` objects with named dimensions such as
``read_idx``, ``repetition_idx`` or ``acquisition_idx``, and every analysis
function below takes and returns such arrays:

.. code-block:: python

   import hypermri

   study = hypermri.Study("path/to/study")  # one folder per scan inside
   scan = study[5]                          # scan by its experiment number
   scan.data                                # labelled xarray.DataArray
   scan.plot()                              # interactive viewer

.. list-table::
   :header-rows: 1
   :widths: 40 60
   :class: hm-api-tasks

   * - I want to …
     - Use
   * - load a folder of scans
     - :class:`hypermri.Study`
   * - load a single scan
     - :func:`hypermri.load_scan <hypermri.loading.scans.load_scan>`
   * - download an example dataset
     - :func:`~hypermri.datasets.fetch_example_data`,
       :func:`~hypermri.datasets.list_datasets`
   * - look at a scan, a map or a fit
     - ``scan.plot()`` or :func:`hypermri.visualization.plot`
   * - find the peaks of a spectrum
     - :func:`~hypermri.analysis.spectroscopy.peaks.find_npeaks_nd`
   * - fit spectra
     - :func:`~hypermri.analysis.fitting.spectroscopy.def_fit_params`,
       :func:`~hypermri.analysis.spectroscopy.fitting.fit_spectrum`
   * - estimate the noise and the SNR
     - :func:`~hypermri.analysis.spectroscopy.noise_estimation.estimate_noise`
   * - fit the conversion of pyruvate to lactate
     - :func:`~hypermri.analysis.spectroscopy.conversion_kinetics.fit_pyruvate_lactate_kinetics`
   * - combine several scans into one array
     - :func:`~hypermri.utils.study.manipulation.stack_scans_from_study`

The :doc:`../tutorials/index` show these functions on measured data.

Reference pages
---------------

.. grid:: 1 2 3 3
   :gutter: 3

   .. grid-item-card:: :octicon:`file-directory` Loading
      :link: core
      :link-type: doc

      ``Study``, ``load_scan`` and ``MRIExperiment``: find, detect and load
      scans, with their geometry.

   .. grid-item-card:: :octicon:`server` Vendors
      :link: vendors
      :link-type: doc

      Handlers that read the files of Bruker ParaVision and TopSpin, Agilent
      and Magritek.

   .. grid-item-card:: :octicon:`stack` Sequences
      :link: sequences
      :link-type: doc

      Sequence classes that give each scan type its reconstruction and its
      helpers.

   .. grid-item-card:: :octicon:`download` Example datasets
      :link: datasets
      :link-type: doc

      The registry of released datasets and their download.

   .. grid-item-card:: :octicon:`workflow` Reconstruction
      :link: reconstruction
      :link-type: doc

      From raw k-space to labelled images and spectra: Fourier transforms,
      axes, precision.

   .. grid-item-card:: :octicon:`graph` Analysis
      :link: analysis
      :link-type: doc

      Spectroscopy, fitting, kinetics, DCE, physiology, denoising and
      filtering.

   .. grid-item-card:: :octicon:`paintbrush` Masking
      :link: masking
      :link-type: doc

      Draw masks in the viewer, apply them and move them between scans.

   .. grid-item-card:: :octicon:`eye` Viewer
      :link: plotters
      :link-type: doc

      ``plot``, the browser viewer, its state and the saved HTML views.

   .. grid-item-card:: :octicon:`tools` Utilities
      :link: utils
      :link-type: doc

      Study tools, file input and output, coordinates, physics and other
      helpers.

.. toctree::
   :hidden:

   public

.. toctree::
   :hidden:
   :caption: Loading

   core
   vendors
   sequences
   datasets

.. toctree::
   :hidden:
   :caption: Reconstruction

   reconstruction

.. toctree::
   :hidden:
   :caption: Analysis

   analysis
   masking

.. toctree::
   :hidden:
   :caption: Visualization

   plotters

.. toctree::
   :hidden:
   :caption: Utilities

   utils
