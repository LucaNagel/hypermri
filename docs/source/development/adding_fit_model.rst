Adding a Fit Model
==================

This guide adds a new voxel-wise fit model in four steps: the model in
``hypermri.analysis``, the named fit function, the viewer, and the
documentation. The monoexponential T2 decay serves as the worked example; its
files are the template to copy:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - File
     - Holds
   * - ``analysis/fitting/models/quantitative/t2.py``
     - model constants, option checks, single-voxel fit, model function
   * - ``analysis/quantitative/options.py``
     - ``T2FitOptions``, the typed settings
   * - ``analysis/quantitative/fitting.py``
     - ``fit_t2``, the public fit of all voxels
   * - ``analysis/fitting/registry.py``
     - entry for ``fit(data, "t2")`` and ``result.hp.reconstruct()``
   * - ``visualization/curve_fit_tool.py``
     - the T2 entry of the viewer's quantitative fit tool
   * - ``tests/unit/analysis/fitting/test_t2_domain.py``
     - tests of the model
   * - ``docs/source/tutorials/viewer_fitting.md``
     - the tutorial section with equation, parameters and viewer steps

Read :doc:`viewer_development` before the viewer step. Fits of spectra
(Lorentzian lines) and of pyruvate-to-lactate conversion have their own
modules (``analysis/spectroscopy``); this guide covers models that fit one
curve per voxel along one dimension, such as echo time, b-value or inversion
time.

Step 1: the model module
------------------------

Create ``src/hypermri/analysis/fitting/models/quantitative/<id>.py``. ``<id>``
is the model name, the value of ``MODEL`` (``t2``). The module holds the
science of one voxel and nothing about voxel loops, widgets or plotting.

Model constants
   Four module constants describe the model to the rest of the package:

   .. code-block:: python

      MODEL = "t2"
      RESULT_MODEL_NAME = "monoexponential_t2"
      MODEL_EQUATION = "s0 * exp(-echo_time_s / (t2 / 1000))"
      OUTPUT_PARAM_NAMES = ["t2", "s0", "rss_t2"]

   ``MODEL`` selects the model, for example in ``fit(data, "t2")`` and in
   ``attrs["model"]`` of the prepared options. ``RESULT_MODEL_NAME`` is
   stored in every result and selects the reconstruction later.
   ``OUTPUT_PARAM_NAMES`` are the result variables, one number per voxel.
   Keep a residual (``rss_<id>``) so that a bad fit is visible.

Option check
   ``_validate_options(params)`` accepts the scientific options and the
   shared execution keys (``use_multiprocessing``, ``number_of_cpu_cores``)
   and raises an error that names every unknown key. Check ranges here
   (finite, positive, units) so that a wrong option fails before any voxel is
   fitted.

Preparation
   ``prepare_<id>_fit_params_dataset(data, fit_params=None,
   return_params_info=False)`` checks the options and the sampling of the
   data, fills in the defaults and returns them as the attributes of an
   empty :class:`xarray.Dataset`. It reads coordinates, never the signal.
   Check the unit of the sampling coordinate (T2 requires ``unit="s"`` on
   ``echo_idx``) and the minimum number of samples, and call
   ``copy_execution_params(params, attrs)`` from
   ``hypermri.analysis.fitting.execution``.

Single-voxel fit
   One function fits one curve and returns a dictionary with exactly the
   keys of ``OUTPUT_PARAM_NAMES``. It never raises for bad data: a voxel
   with too few valid samples or a failed optimiser returns NaN for every
   value. T2 (``_fit_decay``) shows the usual pattern:

   .. code-block:: python

      def _fit_decay(signal, times_s, threshold, maximum_t2_s):
          magnitude = np.abs(np.asarray(signal)).astype(np.float64)
          valid = np.isfinite(magnitude) & (magnitude > threshold)
          failed = dict.fromkeys(OUTPUT_PARAM_NAMES, np.nan)
          times = np.asarray(times_s, dtype=np.float64)[valid]
          if times.size < _MINIMUM_VALID_ECHOES:
              return failed
          # start values from a log-linear fit, then least squares in
          # signal space with bounds 0 <= S0 and 0 < T2 <= maximum_t2_s
          ...
          return {"t2": t2_s * 1000.0, "s0": s0, "rss_t2": rss}

   Calculate in float64 and in SI units; convert to the reported unit (T2 in
   ms) in one place.

Model function
   A public function evaluates the model from the fitted maps, for example
   ``monoexponential_t2_model(echo_times_s, s0, t2)``. It is used by
   ``result.hp.reconstruct()``, by the viewer to draw the fitted curve and by
   the tests. Give it the units in its argument names.

Parameter description
   ``get_<id>_params_info()`` returns a dictionary with
   ``required_fit_params``, ``optional_fit_params``, ``output_parameters``
   and ``model_equation``.
   ``prepare_fit_params(data, "<id>", return_params_info=True)`` prints it.

Every public function in the module gets a NumPy docstring with units,
dimensions and failure behaviour (see ``CONTRIBUTING.md``).

Step 2: options and the named fit function
------------------------------------------

Options
   Add a frozen dataclass ``<Id>FitOptions`` to
   ``analysis/quantitative/options.py``. Every field defaults to ``None``,
   which leaves the default to the model module, and carries its unit in the
   name (``maximum_t2_ms``). The last field is
   ``execution: ExecutionConfig | None``. ``_options_mapping`` turns the
   dataclass into the option dictionary of step 1; add a line to its
   ``renames`` only if a field name differs from the option key.

Fit function
   In ``analysis/quantitative/fitting.py``:

   #. add a voxel wrapper ``_fit_<id>_voxel(signal, dynamic_coords,
      fit_params, indices)`` that calls the single-voxel fit and returns
      ``(result, indices)``, and list it in ``_QUANTITATIVE_VOXELS``;
   #. add ``<id>.MODEL: (module, fit_<id>, <Id>FitOptions)`` to
      ``_QUANTITATIVE_MODELS``;
   #. add the default sampling dimension to the dictionary in
      ``_fit_prepared_quantitative_maps``. That function stores
      ``RESULT_MODEL_NAME`` and ``MODEL_EQUATION`` in the result; T2 also
      adds units and the echo times with ``t2._attach_metadata``;
   #. write ``fit_<id>(data, fit_params=None, return_params_info=False)``
      with a complete docstring. Its body is one line:
      ``return _fit_quantitative_maps(data, <id>.MODEL, fit_params,
      return_params_info)``.

   The voxel loop, the parallel execution and the progress bar come from
   ``VoxelwiseExecutor``; the new model does not implement them.

Exports
   Export ``fit_<id>`` and ``<Id>FitOptions`` from
   ``hypermri.analysis.quantitative`` (``__init__.py`` and ``__all__`` of
   ``fitting.py``).

Generic interface
   In ``register_default_models`` of ``analysis/fitting/registry.py`` add
   the module to ``quantitative_modules`` and the model function to
   ``reconstructors``. Then ``fit(data, "<id>")``,
   ``prepare_fit_params(data, "<id>")`` and ``result.hp.reconstruct()``
   work without further code.

Tests
   Add ``tests/unit/analysis/fitting/test_<id>_domain.py`` with small
   synthetic data whose true parameters are known:

   * recovery of the true parameters, with the tolerance and its reason in
     the module docstring;
   * bounds: a voxel beyond a bound stays at the bound;
   * failures: too few samples, wrong coordinate unit and unknown options
     raise an error naming the option; a voxel without signal gives NaN;
   * another order of the dimensions gives the same maps;
   * serial and parallel execution (``ExecutionConfig``) give the same maps;
   * ``result.hp.reconstruct()`` equals the model function.

API documentation
   Add ``fit_<id>`` and ``<Id>FitOptions`` to the ``:members:`` lists and
   the public model functions as ``autofunction`` entries in
   ``docs/source/api/analysis/fitting.rst``.

Step 3: the viewer
------------------

Fits in the viewer are tools: Python modules in ``hypermri.visualization``
that keep the settings and call the analysis function, plus a JavaScript file
that draws the controls. They make no scientific decisions of their own.
There are two ways in.

A model along the curve axis: the quantitative fit tool
   The quantitative fit tool fits ADC, T2 and T1 along the curve axis of an image
   series and is the shortest path for a new model of this kind. All changes
   are in ``visualization/curve_fit_tool.py``:

   #. Add a ``CurveModel`` to ``CURVE_MODELS``. Its curve dimension selects
      the model; a dimension with a second model offers it through a
      setting, as ``ADC_MODELS`` does for b-values:

      .. code-block:: python

         CurveModel(
             "t2",
             "T2 (echo decay)",
             "echo_idx",
             "s",
             "t2",
             "ms",
             3,
             "S(TE) = S0 · exp(−TE / T2)",
             "Nonlinear least squares of the magnitude.",
         )

      The fields are model name, label, curve dimension, required unit of its
      coordinate, result variable shown as map, unit of that map, the
      minimum number of points, the fitted formula and the fit method; the
      browser shows the formula in the row "Model".
   #. Add a branch for the model to ``run_curve_fit`` (call ``fit_<id>`` with
      its options) and to ``model_signal`` (call the model function of
      step 1, which draws the fitted curve over the voxel's data).
   #. Add the table columns to ``_TABLE_COLUMNS``.
   #. If the model has a setting the user should change, add it to
      ``CurveFitState`` and ``_OPTION_KINDS``, add its input to
      ``browser/controls_curve_fit.js`` under ``settings.model ===
      "<id>"``, and show it in ``CurveFitRun.label`` so the fit history
      tells runs apart. T2 does this for ``minimum_t2_ms`` and
      ``maximum_t2_ms``.
   #. Extend ``tests/unit/visualization/test_curve_fit_tool.py``: the model
      is selected for its dimension, ``run_curve_fit`` recovers a known
      parameter, ``model_signal`` reproduces the data and a wrong coordinate
      unit gives a clear message.

   The run, the test fit, the history, the overlay map and **Save** need no
   new code.

A model with its own controls: a new tool
   A model that does not fit one curve axis, or needs settings of its own
   (IDEAL needs component names and frequencies), gets its own tool. Follow
   "Adding a tool" in :doc:`viewer_development` with
   ``visualization/ideal_tool.py``, ``browser/controls_ideal.js`` and
   ``tests/unit/visualization/test_ideal_tool.py`` as the template:

   #. a module ``visualization/<id>_tool.py`` with a settings dataclass, a
      function to change one option, one to check whether the tool applies to
      the data (``ideal_offered``), one to run the fit with the function of
      step 2, and functions that turn the result into maps and a table;
   #. the controls in ``browser/controls_<id>.js``, which send
      ``model.send({type: "<id>", action, ...})``;
   #. the answer to those messages in ``scan_view/tools.py`` (compare
      ``_apply_browser_ideal_action``), a ``<id>_result`` property and a
      ``FitHistory`` of the runs;
   #. the tool listed in ``TOOLS``, ``CONTROL_GROUPS`` and
      ``BROWSER_PARTS`` of ``visualization/layout.py``.

Check the tool in a notebook with synthetic data, as in the tutorial below:
the tool appears, a run fills the map overlay, the voxel curve shows the
fitted model and a second run appears in the history.

Step 4: tutorial and changelog
------------------------------

Every fit offered in the viewer has a section in
:doc:`../tutorials/viewer_fitting`. Add one for the new model, following
the existing sections and :doc:`tutorial_authoring`:

* the model equation, with the unit of every symbol;
* a table of the options (with defaults and units) and of the result
  variables;
* an executed cell that simulates a small map with known parameters, fits
  it with ``fit_<id>`` and compares the result with the truth;
* a plot of one voxel's data with the fitted model function;
* a plain ``python`` block that opens the viewer on the same data and
  selects the tool.

Finally, record the new model in the changelog and run the checks listed in
:doc:`setup`, including the documentation build.
