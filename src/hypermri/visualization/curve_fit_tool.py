"""State and steps of the "curve fit" tool of the browser viewer.

The quantitative fit tool fits a relaxation or diffusion model along the curve axis
of the viewer, for every voxel at once:

======================  ==========  ===================  ==================
curve axis              model       axis unit            result map
======================  ==========  ===================  ==================
``bvalue_idx``          ADC         b-value, s/mm2       ``adc`` in mm²/s
``echo_idx``            T2          echo time, s         ``t2`` in ms
``inversion_idx``       T1          inversion time, ms   ``t1`` in ms
======================  ==========  ===================  ==================

The fits themselves are :func:`~hypermri.analysis.quantitative.fit_adc`,
:func:`~hypermri.analysis.quantitative.fit_t2` and
:func:`~hypermri.analysis.quantitative.fit_t1`; the fitted curves come from
the model equations of those fits. A test fit (:func:`run_curve_test_fit`)
fits only the selected voxel, for example to choose the upper T2 bound
before fitting all voxels. Every fit of all voxels is kept as a
:class:`CurveFitRun` in the fit history of the view
(:class:`~hypermri.visualization.fit_history.FitHistory`);
:func:`restore_curve_fit_run` brings back its settings. This module only chooses the model, checks the
axis and prepares what the browser shows. It builds no widgets.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import xarray as xr

from hypermri.analysis.fitting.execution import ExecutionConfig
from hypermri.analysis.fitting.models.quantitative.adc import (
    monoexponential_adc_model,
)
from hypermri.analysis.fitting.models.quantitative.t1 import inversion_recovery_model
from hypermri.analysis.fitting.models.quantitative.t2 import (
    monoexponential_t2_model,
)
from hypermri.analysis.quantitative import (
    ADCFitOptions,
    T1FitOptions,
    T2FitOptions,
    fit_adc,
    fit_t1,
    fit_t2,
)
from hypermri.visualization.contracts import RenderPayload
from hypermri.visualization.fit_history import kept_settings, restore_settings
from hypermri.visualization.render_data import (
    FIT_RESIDUAL_OVERLAY,
    FIT_RESIDUAL_ZERO_OVERLAY,
    add_fit_residual_overlay,
    select_complex_part,
)

__all__ = [
    "CURVE_MODELS",
    "CurveFitRun",
    "CurveFitState",
    "CurveModel",
    "check_curve_axis",
    "curve_fit_curves",
    "curve_fit_run",
    "curve_fit_settings",
    "curve_fit_summary",
    "curve_fit_table",
    "curve_model",
    "curve_test_fit_summary",
    "model_signal",
    "restore_curve_fit_run",
    "run_curve_fit",
    "run_curve_test_fit",
    "set_curve_fit_option",
    "voxel_parameters",
]

# Points of the drawn fit curve between the first and last sample.
_FIT_CURVE_POINTS = 200
# Colour of the drawn fit curve, as for the spectral fit.
_FIT_COLOUR = "#d62728"
# Upper T2 bound of the tool in ms, the default of T2FitOptions.
_DEFAULT_MAXIMUM_T2_MS = 5000.0
# A T2 within this relative distance of the upper bound counts as at the bound.
_BOUND_TOLERANCE = 1e-6
# Fit parameters of each model in the result table: (variable, label).
_TABLE_COLUMNS = {
    "adc": (("adc", "ADC mm²/s"), ("s0", "S0"), ("rss_adc", "RSS")),
    "t2": (("t2", "T2 ms"), ("s0", "S0"), ("rss_t2", "RSS")),
    "t1": (("t1", "T1 ms"), ("A", "A"), ("B", "B"), ("rss_t1", "RSS")),
}


@dataclass(frozen=True)
class CurveModel:
    """One model of the quantitative fit tool.

    Attributes
    ----------
    key : str
        Short model name, also the ``kind`` of a saved fit
        (:class:`~hypermri.visualization.saved_fits.SavedFit`): ``"adc"``,
        ``"t2"`` or ``"t1"``.
    label : str
        Name shown in the browser.
    dim : str
        Curve dimension the model is fitted along.
    axis_unit : str
        Required ``unit`` attribute of the coordinate of ``dim``.
    result_variable : str
        Variable of the fit result shown as map.
    result_unit : str
        Unit of ``result_variable``.
    min_points : int
        Smallest number of distinct axis values the fit needs.
    """

    key: str
    label: str
    dim: str
    axis_unit: str
    result_variable: str
    result_unit: str
    min_points: int


CURVE_MODELS: dict[str, CurveModel] = {
    model.dim: model
    for model in (
        CurveModel("adc", "ADC (diffusion)", "bvalue_idx", "s/mm2", "adc", "mm²/s", 2),
        CurveModel("t2", "T2 (echo decay)", "echo_idx", "s", "t2", "ms", 3),
        CurveModel(
            "t1", "T1 (inversion recovery)", "inversion_idx", "ms", "t1", "ms", 3
        ),
    )
}
"""Curve-fit model of each curve dimension."""


@dataclass
class CurveFitState:
    """Settings and last note of the quantitative fit tool.

    The object is changed in place by the functions of this module.

    Attributes
    ----------
    fit_baseline : bool
        T1 only: fit a constant offset ``B`` besides the amplitude ``A``
        (:class:`~hypermri.analysis.quantitative.T1FitOptions`).
    maximum_t2_ms : float
        T2 only: upper bound of the fitted T2 in ms
        (:class:`~hypermri.analysis.quantitative.T2FitOptions`), finite and
        positive. A voxel at the bound decays more slowly than it allows.
    solver : str
        T2 only: ``"least_squares"`` or ``"golden_section"``
        (:class:`~hypermri.analysis.quantitative.T2FitOptions`).
    signal_threshold : float or None
        T2 only: minimum included echo magnitude, in input signal units
        (:class:`~hypermri.analysis.quantitative.T2FitOptions`). None means
        no exclusion at all (passed to the fit as 0), unlike leaving
        ``T2FitOptions.signal_threshold`` at its own None, which keeps the
        model's default of 1e-5.
    message : str
        Last note or error shown below the tool.
    """

    fit_baseline: bool = False
    maximum_t2_ms: float = _DEFAULT_MAXIMUM_T2_MS
    solver: str = "least_squares"
    signal_threshold: float | None = None
    message: str = ""


@dataclass(frozen=True)
class CurveFitRun:
    """One fit of all voxels by the quantitative fit tool, kept in the history of a view.

    Every "Run fit" becomes one run, so that a later fit with other settings
    or along another curve axis never replaces an earlier one:
    :func:`restore_curve_fit_run` brings back its settings, and the view
    shows its map again. Test fits of one voxel are not kept. The history
    lives only as long as the view; nothing is written to the scan or to
    disk.

    Attributes
    ----------
    number : int
        Position in the history, counted from 1.
    model : CurveModel
        Fitted model.
    settings : CurveFitState
        Copy of the tool settings the run used, with an empty ``message``.
    result : xarray.Dataset
        Fit result of :func:`run_curve_fit`. Kept, not copied; every fit
        returns a new Dataset.
    """

    number: int
    model: CurveModel
    settings: CurveFitState
    result: xr.Dataset

    @property
    def label(self) -> str:
        """Short button text: number, model and the setting that bounds it."""
        detail = ""
        if self.model.key == "t2":
            detail = f" · max {self.settings.maximum_t2_ms:g} ms"
        elif self.model.key == "t1" and self.settings.fit_baseline:
            detail = " · baseline"
        return f"{self.number} {self.model.key.upper()}{detail}"

    @property
    def description(self) -> str:
        """Longer text for a tooltip: number and summary of the fit."""
        return f"Fit {self.number}: {curve_fit_summary(self.model, self.result)}"


def curve_fit_run(
    state: CurveFitState, number: int, model: CurveModel, result: xr.Dataset
) -> CurveFitRun:
    """Return a history entry of a curve fit with a copy of the tool settings.

    Parameters
    ----------
    state : CurveFitState
        Tool settings the fit used. Not modified; a copy without
        ``message`` is kept, so later changes of the settings do not
        change the entry.
    number : int
        Position of the run in the history, counted from 1.
    model : CurveModel
        Fitted model.
    result : xarray.Dataset
        Fit result of :func:`run_curve_fit`. Kept, not copied.

    Returns
    -------
    CurveFitRun
        The new history entry.
    """
    return CurveFitRun(number, model, kept_settings(state), result)


def restore_curve_fit_run(state: CurveFitState, run: CurveFitRun) -> None:
    """Give the tool the settings of an earlier curve-fit run.

    Parameters
    ----------
    state : CurveFitState
        Tool state; every field is replaced by the run's setting, and
        ``message`` names the run.
    run : CurveFitRun
        History entry. Not modified.
    """
    restore_settings(
        state,
        run.settings,
        f"Showing fit {run.number} ({run.model.label}); its settings are back.",
    )


def curve_model(data: xr.DataArray, curve_dim: str | None) -> CurveModel | None:
    """Return the model fitted along a curve dimension.

    Parameters
    ----------
    data : xarray.DataArray
        Data shown by the viewer. Not modified.
    curve_dim : str or None
        Dimension shown on the curve axis.

    Returns
    -------
    CurveModel or None
        The model of ``curve_dim`` from :data:`CURVE_MODELS`, or None when
        no model belongs to it or ``data`` lacks the dimension. The axis is
        not checked; see :func:`check_curve_axis`.
    """
    model = CURVE_MODELS.get(curve_dim) if curve_dim else None
    if model is None or model.dim not in data.dims:
        return None
    return model


def check_curve_axis(data: xr.DataArray, model: CurveModel) -> np.ndarray:
    """Return the axis values of a curve fit after checking them.

    Parameters
    ----------
    data : xarray.DataArray
        Data to fit. Not modified.
    model : CurveModel
        Model to fit along ``model.dim``.

    Returns
    -------
    numpy.ndarray
        Float axis values in ``model.axis_unit``, in data order, with the
        dimensions of the coordinate. A coordinate may depend on voxel
        dimensions besides ``model.dim``, such as the slice-dependent
        inversion times ``(slice_idx, inversion_idx)`` of a multi-slice FAIR
        scan; the fit then uses the axis of each voxel's slice.

    Raises
    ------
    ValueError
        If the coordinate of ``model.dim`` is missing, does not run along
        ``model.dim``, has another ``unit`` attribute, has non-finite or negative values or fewer than
        ``model.min_points`` distinct values in some curve.
    """
    dim = model.dim
    what = f"Curve fit {model.label}"
    if dim not in data.coords:
        raise ValueError(
            f"{what}: the data have no coordinate {dim!r}; it must hold the "
            f"axis values in {model.axis_unit}."
        )
    coord = data.coords[dim]
    unit = coord.attrs.get("unit", coord.attrs.get("units"))
    if dim not in coord.dims:
        raise ValueError(
            f"{what}: coordinate {dim!r} must run along {dim!r}; it has dims "
            f"{coord.dims}."
        )
    if unit != model.axis_unit:
        raise ValueError(
            f"{what}: coordinate {dim!r} has unit {unit!r}, but "
            f"{model.axis_unit!r} is needed. Assign the axis values in "
            f"{model.axis_unit} with attrs={{'unit': {model.axis_unit!r}}}."
        )
    values = np.asarray(coord.values, dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError(
            f"{what}: the values of {dim!r} must be finite and not negative."
        )
    curves = np.moveaxis(values, coord.dims.index(dim), -1).reshape(
        -1, coord.sizes[dim]
    )
    distinct = min(np.unique(curve).size for curve in curves)
    if distinct < model.min_points:
        raise ValueError(
            f"{what}: {dim!r} needs at least {model.min_points} distinct values; "
            f"it has {distinct}."
        )
    return values


def set_curve_fit_option(state: CurveFitState, name: str, value: Any) -> None:
    """Change one setting of the quantitative fit tool.

    Parameters
    ----------
    state : CurveFitState
        Tool state; the attribute ``name`` is replaced.
    name : str
        ``"fit_baseline"``, ``"maximum_t2_ms"``, ``"solver"`` or
        ``"signal_threshold"``.
    value : Any
        New value: converted to bool for ``fit_baseline``, to a float in ms
        for ``maximum_t2_ms``, used as-is for ``solver``, to a float or None
        for ``signal_threshold`` (None, or an empty string, means no
        exclusion).

    Raises
    ------
    ValueError
        If the setting does not exist, ``maximum_t2_ms`` is not a finite
        positive number, ``solver`` is not a known solver, or
        ``signal_threshold`` is not None/empty or a finite nonnegative number.
    """
    if name == "fit_baseline":
        state.fit_baseline = bool(value)
    elif name == "maximum_t2_ms":
        try:
            maximum = float(value)
        except (TypeError, ValueError):
            maximum = float("nan")
        if not (np.isfinite(maximum) and maximum > 0):
            raise ValueError(
                f"Curve fit: max T2 must be a positive number of ms; got {value!r}."
            )
        state.maximum_t2_ms = maximum
    elif name == "solver":
        if value not in ("least_squares", "golden_section"):
            raise ValueError(
                f"Curve fit: solver must be 'least_squares' or 'golden_section'; "
                f"got {value!r}."
            )
        state.solver = value
    elif name == "signal_threshold":
        if value is None or value == "":
            state.signal_threshold = None
        else:
            try:
                threshold = float(value)
            except (TypeError, ValueError):
                threshold = float("nan")
            if not (np.isfinite(threshold) and threshold >= 0):
                raise ValueError(
                    "Curve fit: min signal must be empty (no exclusion) or a "
                    f"finite nonnegative number; got {value!r}."
                )
            state.signal_threshold = threshold
    else:
        raise ValueError(
            f"Curve fit: unknown setting {name!r}; choose 'fit_baseline', "
            "'maximum_t2_ms', 'solver' or 'signal_threshold'."
        )


def run_curve_fit(
    data: xr.DataArray,
    model: CurveModel,
    state: CurveFitState,
    execution: ExecutionConfig | None = None,
) -> xr.Dataset:
    """Fit the model along the curve axis in every voxel.

    Parameters
    ----------
    data : xarray.DataArray
        Signal with dimension ``model.dim``; all other dimensions are voxels.
        Not modified. ADC and T2 fit the magnitude; T1 fits the values as
        given (real or complex).
    model : CurveModel
        Model to fit.
    state : CurveFitState
        Tool settings: ``fit_baseline`` for T1, ``maximum_t2_ms``, ``solver``
        and ``signal_threshold`` for T2. Not modified.
    execution : ExecutionConfig or None, optional
        Parallel execution of the fit; None uses the default of the fit
        options (all CPU cores).

    Returns
    -------
    xarray.Dataset
        The result of :func:`~hypermri.analysis.quantitative.fit_adc`,
        :func:`~hypermri.analysis.quantitative.fit_t2` or
        :func:`~hypermri.analysis.quantitative.fit_t1`, with the voxel
        dimensions of ``data``. Failed voxels are NaN. A T2 result records
        its bound as ``attrs["maximum_t2_s"]``.

    Raises
    ------
    ValueError
        If the axis fails :func:`check_curve_axis` or the fit rejects the data.
    """
    check_curve_axis(data, model)
    if model.key == "adc":
        return fit_adc(data, ADCFitOptions(execution=execution))
    if model.key == "t2":
        return fit_t2(
            data,
            T2FitOptions(
                maximum_t2_ms=state.maximum_t2_ms,
                execution=execution,
                solver=state.solver,
                # None means "no exclusion" in the tool, unlike the option's
                # own None, which keeps the model's default threshold 1e-5.
                signal_threshold=(
                    0.0 if state.signal_threshold is None else state.signal_threshold
                ),
            ),
        )
    return fit_t1(
        data, T1FitOptions(fit_baseline=state.fit_baseline, execution=execution)
    )


def run_curve_test_fit(
    data: xr.DataArray,
    model: CurveModel,
    state: CurveFitState,
    indices: dict[str, int],
) -> xr.Dataset:
    """Fit the model in one voxel only.

    A test fit is quick and shows whether the settings suit the data, for
    example whether T2 stays below ``state.maximum_t2_ms``, before
    :func:`run_curve_fit` fits all voxels with the same settings.

    Parameters
    ----------
    data : xarray.DataArray
        Signal with dimension ``model.dim``. Not modified.
    model : CurveModel
        Model to fit.
    state : CurveFitState
        Tool settings, as for :func:`run_curve_fit`. Not modified.
    indices : dict
        Zero-based position of the voxel per dimension of ``data``;
        dimensions not named use 0, ``model.dim`` is ignored, indices
        outside a dimension are clamped to it.

    Returns
    -------
    xarray.Dataset
        Fit result as of :func:`run_curve_fit`, with every voxel dimension
        of size 1 and the coordinates of the voxel. Runs in this process.

    Raises
    ------
    ValueError
        As :func:`run_curve_fit`.
    """
    voxel = {
        dim: [min(max(int(indices.get(dim, 0)), 0), size - 1)]
        for dim, size in data.sizes.items()
        if dim != model.dim
    }
    return run_curve_fit(
        data.isel(voxel), model, state, ExecutionConfig(use_multiprocessing=False)
    )


def model_signal(
    model: CurveModel, parameters: dict[str, Any], x: np.ndarray
) -> np.ndarray:
    """Return the fitted model signal of one voxel.

    Parameters
    ----------
    model : CurveModel
        Fitted model.
    parameters : dict
        Fit result of the voxel: ``s0`` and ``adc`` (mm²/s) for ADC, ``s0``
        and ``t2`` (ms) for T2, ``A``, ``B`` and ``t1`` (ms) for T1.
    x : numpy.ndarray
        One-dimensional axis values in ``model.axis_unit``.

    Returns
    -------
    numpy.ndarray
        Model signal at ``x`` in the signal units of the fit; complex for a
        complex T1 fit.
    """
    x = np.asarray(x, dtype=float)
    if model.key == "adc":
        signal = monoexponential_adc_model(
            x, np.float64(parameters["s0"]), np.float64(parameters["adc"])
        )
    elif model.key == "t2":
        signal = monoexponential_t2_model(
            x, np.float64(parameters["s0"]), np.float64(parameters["t2"])
        )
    else:
        signal = inversion_recovery_model(
            x, a=parameters["A"], b=parameters["B"], t1_ms=parameters["t1"]
        )
    return np.asarray(signal)


def voxel_parameters(result: xr.Dataset, indices: dict[str, int]) -> dict[str, Any]:
    """Return the fit result of one voxel.

    Parameters
    ----------
    result : xarray.Dataset
        Fit result of :func:`run_curve_fit`. Not modified.
    indices : dict
        Position of the voxel per dimension; dimensions not named use 0.

    Returns
    -------
    dict
        Scalar value of every result variable.
    """
    voxel = {dim: int(indices.get(dim, 0)) for dim in result.dims}
    selected = result.isel(voxel)
    return {name: selected[name].values[()] for name in selected.data_vars}


def curve_fit_curves(
    model: CurveModel,
    parameters: dict[str, Any],
    x: np.ndarray,
    measured: np.ndarray,
    state: Any,
) -> list[dict[str, Any]]:
    """Return the fit curve and residual of one voxel for the curve panel.

    Parameters
    ----------
    model : CurveModel
        Fitted model.
    parameters : dict
        Fit result of the voxel, see :func:`model_signal`.
    x : numpy.ndarray
        Axis values of the measured curve in ``model.axis_unit``.
    measured : numpy.ndarray
        Displayed measured curve at ``x`` (already the shown complex part).
    state : PlotState
        Viewer state: ``state.spectral.spec_part`` chooses the complex part
        of the fit, ``state.spectral.show_fit_residual`` the residual.

    Returns
    -------
    list of dict
        ``{"name", "x", "y", "color"}`` of the fit curve, dense between the
        smallest and largest ``x``, then the residual and its dashed zero
        line as in the spectral fit (:func:`add_fit_residual_overlay`).
        Empty when the voxel fit failed.
    """
    x = np.asarray(x, dtype=float).ravel()
    measured = np.asarray(measured, dtype=float).ravel()
    if x.size == 0 or not all(np.all(np.isfinite(v)) for v in parameters.values()):
        return []
    part = state.spectral.spec_part
    dense_x = np.linspace(float(x.min()), float(x.max()), _FIT_CURVE_POINTS)
    dense_y = select_complex_part(model_signal(model, parameters, dense_x), part)
    curves = [
        {
            "name": f"Fit {model.label}",
            "x": dense_x.tolist(),
            "y": _finite_list(dense_y),
            "color": _FIT_COLOUR,
        }
    ]
    payload = RenderPayload(
        spectral_x=x,
        spectral_y=measured,
        overlays={"Fit": select_complex_part(model_signal(model, parameters, x), part)},
    )
    add_fit_residual_overlay(payload, state)
    labels = payload.metadata.get("spectral_overlay_legend_labels", {})
    colours = payload.metadata.get("spectral_overlay_colors", {})
    for name in (FIT_RESIDUAL_OVERLAY, FIT_RESIDUAL_ZERO_OVERLAY):
        if name not in payload.overlays:
            continue
        own_x = payload.metadata.get(f"overlay_x_{name}", x)
        curve = {
            "name": str(labels.get(name, name)),
            "x": np.asarray(own_x, dtype=float).tolist(),
            "y": _finite_list(payload.overlays[name]),
            "color": colours.get(name, "gray"),
        }
        if name == FIT_RESIDUAL_ZERO_OVERLAY:
            curve["dash"] = "dash"
        curves.append(curve)
    return curves


def curve_fit_summary(model: CurveModel, result: xr.Dataset) -> str:
    """Return a one-line note on a finished curve fit.

    Parameters
    ----------
    model : CurveModel
        Fitted model.
    result : xarray.Dataset
        Fit result of :func:`run_curve_fit`. Not modified.

    Returns
    -------
    str
        Number of voxels with a finite result and the median result with
        its unit.
    """
    values = np.asarray(result[model.result_variable].values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return f"{model.label}: no voxel could be fitted."
    summary = (
        f"{model.label}: {finite.size} of {values.size} voxels fitted, median "
        f"{model.result_variable} {np.median(finite):.4g} {model.result_unit}."
    )
    maximum_ms = _maximum_t2_ms(model, result)
    if maximum_ms is not None:
        at_bound = int(np.count_nonzero(_at_upper_bound(finite, maximum_ms)))
        if at_bound:
            summary += f" {at_bound} at the upper bound {maximum_ms:.4g} ms."
    return summary


def curve_test_fit_summary(model: CurveModel, result: xr.Dataset) -> str:
    """Return a one-line note on a test fit of one voxel.

    Parameters
    ----------
    model : CurveModel
        Fitted model.
    result : xarray.Dataset
        Result of :func:`run_curve_test_fit`. Not modified.

    Returns
    -------
    str
        The fitted value with its unit and, for T2, whether it lies at the
        upper bound, with a hint to raise the bound.
    """
    value = float(np.asarray(result[model.result_variable].values).ravel()[0])
    if not np.isfinite(value):
        return f"Test fit {model.label}: the selected voxel could not be fitted."
    note = (
        f"Test fit {model.label}: {model.result_variable} = {value:.4g} "
        f"{model.result_unit} in the selected voxel."
    )
    maximum_ms = _maximum_t2_ms(model, result)
    if maximum_ms is not None and _at_upper_bound(np.array(value), maximum_ms):
        note += f" It lies at the upper bound {maximum_ms:.4g} ms; raise max T2."
    return note


def curve_fit_table(
    model: CurveModel,
    result: xr.Dataset,
    indices: dict[str, int],
    *,
    test_fit: bool = False,
) -> dict[str, Any]:
    """Return the fitted values of one voxel as a small table.

    The browser shows this table in the quantitative fit tool for the selected
    voxel, like the result table of the spectral fit tool.

    Parameters
    ----------
    model : CurveModel
        Fitted model.
    result : xarray.Dataset
        Fit result of :func:`run_curve_fit` or :func:`run_curve_test_fit`.
        Not modified.
    indices : dict
        Position of the voxel per dimension of ``result``; dimensions not
        named use 0.
    test_fit : bool, optional
        The result is a test fit of this voxel; only changes the row label.

    Returns
    -------
    dict
        ``{"columns": [...], "row": {...}}``. ``columns`` lists
        ``{"name", "label"}`` of each fit parameter (for example ``t2`` with
        label ``"T2 ms"``); ``row`` holds ``label`` (``"test fit"`` or
        ``"map"``), ``values`` (one float or None per column, None for a
        failed fit) and ``status`` (one per column). A status is
        ``"at_upper_bound"`` for a T2 at ``attrs["maximum_t2_s"]``,
        ``"estimated"`` for the other T2 values, ``"at_lower_bound"`` for
        S0 = 0 of a T2 fit and ``""`` where the model reports no bound. The
        result can be sent as JSON.
    """
    parameters = voxel_parameters(result, indices)
    maximum_ms = _maximum_t2_ms(model, result)
    columns, values, status = [], [], []
    for name, label in _TABLE_COLUMNS[model.key]:
        if name not in parameters:
            continue
        value = float(np.real(parameters[name]))
        finite = np.isfinite(value)
        columns.append({"name": name, "label": label})
        values.append(value if finite else None)
        if maximum_ms is None or not finite:
            status.append("")
        elif name == "t2":
            at_bound = bool(_at_upper_bound(np.array(value), maximum_ms))
            status.append("at_upper_bound" if at_bound else "estimated")
        elif name == "s0":
            status.append("at_lower_bound" if value <= 0 else "estimated")
        else:
            status.append("")
    return {
        "columns": columns,
        "row": {
            "label": "test fit" if test_fit else "map",
            "values": values,
            "status": status,
        },
    }


def _maximum_t2_ms(model: CurveModel, result: xr.Dataset) -> float | None:
    """Return the upper T2 bound of a T2 result in ms, or None."""
    if model.key != "t2" or "maximum_t2_s" not in result.attrs:
        return None
    return float(result.attrs["maximum_t2_s"]) * 1000.0


def _at_upper_bound(t2_ms: np.ndarray, maximum_ms: float) -> np.ndarray:
    """Return where a T2 in ms lies at the upper bound."""
    return np.asarray(t2_ms) >= maximum_ms * (1.0 - _BOUND_TOLERANCE)


def curve_fit_settings(
    state: CurveFitState, model: CurveModel | None
) -> dict[str, Any]:
    """Return the tool state as the browser shows it.

    Parameters
    ----------
    state : CurveFitState
        Tool state. Not modified.
    model : CurveModel or None
        Model of the current curve axis; None when the tool is not offered.

    Returns
    -------
    dict
        The settings of :class:`CurveFitState` and ``offered``, ``model``
        (key), ``label``, ``axis_unit`` and ``result_unit`` of the model.
    """
    settings = asdict(state)
    settings["offered"] = model is not None
    if model is not None:
        settings.update(
            model=model.key,
            label=model.label,
            axis_unit=model.axis_unit,
            result_unit=model.result_unit,
        )
    return settings


def _finite_list(values: Any) -> list[float | None]:
    """Return values as a JSON list with None for non-finite samples."""
    array = np.asarray(values, dtype=float).ravel()
    return [float(v) if np.isfinite(v) else None for v in array]
