Example datasets
================

Public example data are not part of the package. The package ships a small
registry of released datasets with their source, licence and checksum;
:func:`~hypermri.datasets.fetch_example_data` downloads one into a local
cache on first use. The command ``hypermri-download-example-data --list``
lists the released datasets from a shell. The dataset
``hp_pyruvate_bssfp_mouse`` is used in :doc:`../tutorials/pyruvate_bssfp`;
its files are restricted for now, so downloading them needs a token.
The public BrukerAPI Lego phantom ``brukerapi_pv601_lego_phantom``
(ParaVision 6.0.1, about 780 MB) needs no token.

.. autofunction:: hypermri.datasets.fetch_example_data

.. autofunction:: hypermri.datasets.list_datasets

.. autofunction:: hypermri.datasets.get_dataset_info

.. autofunction:: hypermri.datasets.is_dataset_cached

.. autoexception:: hypermri.datasets.DatasetError
