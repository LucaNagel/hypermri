Averaged repetitions
====================

A fit of averaged repetitions fits the mean over a range of repetitions and
has no ``repetition_idx`` dimension, while the scan data keep it. The range is
recorded in ``attrs["averaged_repetitions"]`` of the mean and of the fit
results; :func:`~hypermri.analysis.repetitions.fitted_data` rebuilds the
fitted mean from the scan data. The viewer's fit tools use these functions
while ``plot_scan`` averages repetitions.

.. code-block:: python

   from hypermri.analysis.repetitions import average_repetitions, fitted_data

   mean = average_repetitions(scan.data, 2, 10)
   # fit_results = ... a fit of ``mean``, with its attrs carried over
   fitted = fitted_data(scan.data, fit_results)  # the same mean again

.. automodule:: hypermri.analysis.repetitions
   :members: AVERAGED_REPETITIONS_ATTR, average_repetitions, averaged_range, fitted_data, carry_averaged_range
