Analysis
========

Numerical analysis of reconstructed, labelled data. The functions take and
return :class:`xarray.DataArray` or :class:`xarray.Dataset` objects and keep
their dimensions, coordinates and units; none of them needs the viewer.

- :doc:`analysis/spectroscopy`: frequency axes, peaks, noise, SNR, spectral
  fitting and the conversion kinetics of hyperpolarized substrates.
- :doc:`analysis/fitting`: the general fitting framework, its models and the
  labelled fit results.
- :doc:`analysis/anatomical`, :doc:`analysis/dce`,
  :doc:`analysis/physiology`, :doc:`analysis/denoising` and
  :doc:`analysis/spatial_filtering` for images, contrast-agent curves,
  breathing and temperature traces, and noise reduction.
- :doc:`analysis/repetitions`: the mean over repetitions that a fit of
  averaged repetitions fits.

.. toctree::
   :maxdepth: 2
   :caption: Analysis modules

   analysis/anatomical
   analysis/dce
   analysis/denoising
   analysis/fitting
   analysis/physiology
   analysis/repetitions
   analysis/spectroscopy
   analysis/spatial_filtering
