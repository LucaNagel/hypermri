"""State and steps of the "curve fit" tool of the browser viewer.

The quantitative fit tool fits a relaxation or diffusion model along the curve axis
of the viewer, for every voxel at once:

======================  ==============  ===================  ====================
curve axis              model           axis unit            result map
======================  ==============  ===================  ====================
``bvalue_idx``          ADC             b-value, s/mm2       ``adc`` in mm²/s
``bvalue_idx``          ADC biexp.      b-value, s/mm2       ``adc_slow`` in mm²/s
``echo_idx``            T2              echo time, s         ``t2`` in ms
``inversion_idx``       T1              inversion time, ms   ``t1`` in ms
======================  ==============  ===================  ====================

Along b-values the setting ``adc_model`` of :class:`CurveFitState` chooses
the monoexponential or the biexponential ADC model. The fits themselves are
:func:`~hypermri.analysis.quantitative.fit_adc`,
:func:`~hypermri.analysis.quantitative.fit_adc_biexponential`,
:func:`~hypermri.analysis.quantitative.fit_t2` and
:func:`~hypermri.analysis.quantitative.fit_t1`; the fitted curves come from
the model equations of those fits, and every :class:`CurveModel` carries its
equation as text for the browser. The tool settings bound the fitted
parameters (ADC and T2 ranges, the T1 search grid), set the signal
threshold and choose a window of samples along the curve axis. A test fit
(:func:`run_curve_test_fit`) fits only the selected voxel, for example to
choose the T2 range before fitting all voxels. Every fit of all voxels is kept as a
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
from hypermri.analysis.fitting.models.quantitative.adc_biexponential import (
    DEFAULT_ADC_FAST_BOUNDS_MM2_PER_S,
    DEFAULT_ADC_SLOW_BOUNDS_MM2_PER_S,
    biexponential_adc_model,
)
from hypermri.analysis.fitting.models.quantitative.t1 import inversion_recovery_model
from hypermri.analysis.fitting.models.quantitative.t2 import (
    monoexponential_t2_model,
)
from hypermri.analysis.quantitative import (
    ADCBiexponentialFitOptions,
    ADCFitOptions,
    T1FitOptions,
    T2FitOptions,
    fit_adc,
    fit_adc_biexponential,
    fit_t1,
    fit_t2,
)
from hypermri.utils.mathematics.calculations import (
    orient_positive_sign,
    orient_recovery_sign,
    rephase_complex_signal,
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
    "ADC_BIEXPONENTIAL_MODEL",
    "ADC_MODELS",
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
# T1 search grid of the tool: 500 values from 10 ms to 10 s, the default grid
# of the T1 fit (numpy.linspace(0.01, 10, 500) s).
_DEFAULT_T1_GRID = (10.0, 10000.0, 500)
# A value within this fraction of its range (or of itself for a one-sided
# range) from a bound counts as at the bound.
_BOUND_TOLERANCE = 1e-6
# Short model names of the history buttons.
_SHORT_NAMES = {"adc": "ADC", "adc_biexp": "ADC bi", "t2": "T2", "t1": "T1"}
# Fit parameters of each model in the result table: (variable, label).
_TABLE_COLUMNS = {
    "adc": (("adc", "ADC mm²/s"), ("s0", "S0"), ("rss_adc", "RSS")),
    "adc_biexp": (
        ("adc_slow", "ADC slow mm²/s"),
        ("adc_fast", "ADC fast mm²/s"),
        ("f_fast", "f fast"),
        ("s0", "S0"),
        ("rss_adc_biexp", "RSS"),
    ),
    "t2": (("t2", "T2 ms"), ("s0", "S0"), ("rss_t2", "RSS")),
    "t1": (("t1", "T1 ms"), ("A", "A"), ("B", "B"), ("rss_t1", "RSS")),
}


@dataclass(frozen=True)
class CurveModel:
    """One model of the quantitative fit tool.

    Attributes
    ----------
    model : str
        Name of the model, also the ``model`` of a saved fit
        (:class:`~hypermri.visualization.saved_fits.SavedFit`): ``"adc"``,
        ``"adc_biexp"``, ``"t2"`` or ``"t1"``.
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
    formula : str
        Fitted model equation as plain text, in the names of the result
        table, for example ``"S(TE) = S0 · exp(−TE / T2)"``.
    method : str
        One sentence on how the fit finds the parameters.
    """

    model: str
    label: str
    dim: str
    axis_unit: str
    result_variable: str
    result_unit: str
    min_points: int
    formula: str = ""
    method: str = ""


CURVE_MODELS: dict[str, CurveModel] = {
    curve_model.dim: curve_model
    for curve_model in (
        CurveModel(
            "adc",
            "ADC (diffusion)",
            "bvalue_idx",
            "s/mm2",
            "adc",
            "mm²/s",
            2,
            "S(b) = S0 · exp(−b · ADC)",
            "Linear least squares of ln S against b; with an ADC range, "
            "bounded linear least squares.",
        ),
        CurveModel(
            "t2",
            "T2 (echo decay)",
            "echo_idx",
            "s",
            "t2",
            "ms",
            2,
            "S(TE) = S0 · exp(−TE / T2)",
            "Nonlinear least squares of the magnitude, with T2 between min and max T2.",
        ),
        CurveModel(
            "t1",
            "T1 (inversion recovery)",
            "inversion_idx",
            "ms",
            "t1",
            "ms",
            3,
            "S(TI) = A · (1 − 2 · exp(−TI / T1)) + B",
            "Grid search over T1 with A and B by linear least squares at every "
            "grid value; B = 0 unless the baseline is fitted.",
        ),
    )
}
"""Curve-fit model of each curve dimension (monoexponential ADC along b-values)."""

ADC_BIEXPONENTIAL_MODEL = CurveModel(
    "adc_biexp",
    "ADC biexponential (diffusion)",
    "bvalue_idx",
    "s/mm2",
    "adc_slow",
    "mm²/s",
    4,
    "S(b) = S0 · [f_fast · exp(−b · ADC_fast) + (1 − f_fast) · exp(−b · ADC_slow)]",
    "Nonlinear least squares of the magnitude within the two ADC ranges, "
    "started from a grid search.",
)
"""Biexponential ADC model, chosen with ``CurveFitState.adc_model``."""

ADC_MODELS: dict[str, CurveModel] = {
    "monoexponential": CURVE_MODELS["bvalue_idx"],
    "biexponential": ADC_BIEXPONENTIAL_MODEL,
}
"""ADC model of each value of ``CurveFitState.adc_model``."""


@dataclass
class CurveFitState:
    """Settings and last note of the quantitative fit tool.

    The object is changed in place by the functions of this module.

    The defaults fit as the analysis functions do without options. Ranges
    are checked by the fit itself, which names the wrong setting.

    Attributes
    ----------
    fit_baseline : bool
        T1 only: fit a constant offset ``B`` besides the amplitude ``A``
        (:class:`~hypermri.analysis.quantitative.T1FitOptions`).
    maximum_t2_ms : float
        T2 only: upper bound of the fitted T2 in ms
        (:class:`~hypermri.analysis.quantitative.T2FitOptions`), finite and
        positive. A voxel at the bound decays more slowly than it allows.
    minimum_t2_ms : float or None
        T2 only: lower bound of the fitted T2 in ms, below ``maximum_t2_ms``;
        None only keeps T2 positive.
    adc_model : str
        ``"monoexponential"`` or ``"biexponential"``: the ADC model fitted
        along b-values (:data:`ADC_MODELS`).
    minimum_adc_mm2_per_s, maximum_adc_mm2_per_s : float or None
        Monoexponential ADC only: range of the ADC in mm²/s. None for both
        fits without bounds (a negative ADC is then NaN).
    minimum_adc_slow_mm2_per_s, maximum_adc_slow_mm2_per_s : float
        Biexponential ADC only: range of the slow ADC in mm²/s, by default
        0 to 0.003.
    minimum_adc_fast_mm2_per_s, maximum_adc_fast_mm2_per_s : float
        Biexponential ADC only: range of the fast ADC in mm²/s, by default
        0.003 to 0.2.
    minimum_t1_ms, maximum_t1_ms : float
        T1 only: smallest and largest T1 of the search grid in ms, by
        default 10 and 10000. A voxel at the grid edge recovers faster or
        slower than the grid allows.
    t1_steps : int
        T1 only: number of evenly spaced grid values, at least 2; 500 by
        default.
    signal_threshold : float or None
        Samples with a magnitude at or below this value (input signal
        units) are left out of every model; None uses the default of the
        fit (0 for ADC and T2, which leaves out only zeros; every
        sample for T1).
    axis_minimum, axis_maximum : float or None
        Window of samples along the curve axis, in the axis unit of the
        model (s/mm² for b-values, s for echo times, ms for inversion
        times), both ends included. None leaves that end open.
    solver : str
        T1 and T2 only, shared by both models: ``"grid_search"`` or
        ``"golden_section"`` for T1
        (:class:`~hypermri.analysis.quantitative.T1FitOptions`),
        ``"least_squares"`` or ``"golden_section"`` for T2
        (:class:`~hypermri.analysis.quantitative.T2FitOptions`). A value left
        over from the other model maps to this model's own default solver
        (see :func:`_effective_solver`). For T1, golden section always fits
        A and B freely, ignoring ``fit_baseline``.
    message : str
        Last note or error shown below the tool.
    """

    fit_baseline: bool = False
    maximum_t2_ms: float = _DEFAULT_MAXIMUM_T2_MS
    minimum_t2_ms: float | None = None
    adc_model: str = "monoexponential"
    minimum_adc_mm2_per_s: float | None = None
    maximum_adc_mm2_per_s: float | None = None
    minimum_adc_slow_mm2_per_s: float = DEFAULT_ADC_SLOW_BOUNDS_MM2_PER_S[0]
    maximum_adc_slow_mm2_per_s: float = DEFAULT_ADC_SLOW_BOUNDS_MM2_PER_S[1]
    minimum_adc_fast_mm2_per_s: float = DEFAULT_ADC_FAST_BOUNDS_MM2_PER_S[0]
    maximum_adc_fast_mm2_per_s: float = DEFAULT_ADC_FAST_BOUNDS_MM2_PER_S[1]
    minimum_t1_ms: float = _DEFAULT_T1_GRID[0]
    maximum_t1_ms: float = _DEFAULT_T1_GRID[1]
    t1_steps: int = _DEFAULT_T1_GRID[2]
    signal_threshold: float | None = None
    axis_minimum: float | None = None
    axis_maximum: float | None = None
    solver: str = "least_squares"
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
    curve_model : CurveModel
        Fitted model.
    settings : CurveFitState
        Copy of the tool settings the run used, with an empty ``message``.
    result : xarray.Dataset
        Fit result of :func:`run_curve_fit`. Kept, not copied; every fit
        returns a new Dataset.
    """

    number: int
    curve_model: CurveModel
    settings: CurveFitState
    result: xr.Dataset

    @property
    def label(self) -> str:
        """Short button text: number, model and the settings that bound it."""
        settings = self.settings
        details = []
        if self.curve_model.model == "t2":
            if settings.minimum_t2_ms is not None:
                details.append(f"min {settings.minimum_t2_ms:g} ms")
            details.append(f"max {settings.maximum_t2_ms:g} ms")
            if settings.solver == "golden_section":
                details.append("golden section")
        elif self.curve_model.model == "adc" and (
            settings.minimum_adc_mm2_per_s is not None
            or settings.maximum_adc_mm2_per_s is not None
        ):
            details.append(
                "ADC "
                + _range_text(
                    settings.minimum_adc_mm2_per_s, settings.maximum_adc_mm2_per_s
                )
            )
        elif self.curve_model.model == "t1":
            if settings.solver == "golden_section":
                details.append("golden section")
            elif settings.fit_baseline:
                details.append("baseline")
        if settings.signal_threshold is not None:
            details.append(f"threshold {settings.signal_threshold:g}")
        if settings.axis_minimum is not None or settings.axis_maximum is not None:
            details.append(
                _range_text(settings.axis_minimum, settings.axis_maximum)
                + f" {self.curve_model.axis_unit}"
            )
        detail = "".join(f" · {text}" for text in details)
        return f"{self.number} {_SHORT_NAMES[self.curve_model.model]}{detail}"

    @property
    def description(self) -> str:
        """Longer text for a tooltip: number and summary of the fit."""
        return f"Fit {self.number}: {curve_fit_summary(self.curve_model, self.result)}"


def curve_fit_run(
    state: CurveFitState, number: int, curve_model: CurveModel, result: xr.Dataset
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
    curve_model : CurveModel
        Fitted model.
    result : xarray.Dataset
        Fit result of :func:`run_curve_fit`. Kept, not copied.

    Returns
    -------
    CurveFitRun
        The new history entry.
    """
    return CurveFitRun(number, curve_model, kept_settings(state), result)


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
        f"Showing fit {run.number} ({run.curve_model.label}); its settings are back.",
    )


def curve_model(
    data: xr.DataArray, curve_dim: str | None, state: CurveFitState | None = None
) -> CurveModel | None:
    """Return the model fitted along a curve dimension.

    Parameters
    ----------
    data : xarray.DataArray
        Data shown by the viewer. Not modified.
    curve_dim : str or None
        Dimension shown on the curve axis.
    state : CurveFitState or None, optional
        Tool settings; along b-values ``state.adc_model`` chooses the ADC
        model from :data:`ADC_MODELS`. None uses the monoexponential model.

    Returns
    -------
    CurveModel or None
        The model of ``curve_dim`` from :data:`CURVE_MODELS` (or
        :data:`ADC_MODELS`), or None when no model belongs to it or
        ``data`` lacks the dimension. The axis is not checked; see
        :func:`check_curve_axis`.
    """
    curve_model = CURVE_MODELS.get(curve_dim) if curve_dim else None
    if curve_model is None or curve_model.dim not in data.dims:
        return None
    if curve_model.model == "adc" and state is not None:
        return ADC_MODELS[state.adc_model]
    return curve_model


def check_curve_axis(data: xr.DataArray, curve_model: CurveModel) -> np.ndarray:
    """Return the axis values of a curve fit after checking them.

    Parameters
    ----------
    data : xarray.DataArray
        Data to fit. Not modified.
    curve_model : CurveModel
        Model to fit along ``curve_model.dim``.

    Returns
    -------
    numpy.ndarray
        Float axis values in ``curve_model.axis_unit``, in data order, with the
        dimensions of the coordinate. A coordinate may depend on voxel
        dimensions besides ``curve_model.dim``, such as the slice-dependent
        inversion times ``(slice_idx, inversion_idx)`` of a multi-slice FAIR
        scan; the fit then uses the axis of each voxel's slice.

    Raises
    ------
    ValueError
        If the coordinate of ``curve_model.dim`` is missing, does not run along
        ``curve_model.dim``, has another ``unit`` attribute, has non-finite or negative values or fewer than
        ``curve_model.min_points`` distinct values in some curve.
    """
    dim = curve_model.dim
    what = f"Curve fit {curve_model.label}"
    if dim not in data.coords:
        raise ValueError(
            f"{what}: the data have no coordinate {dim!r}; it must hold the "
            f"axis values in {curve_model.axis_unit}."
        )
    coord = data.coords[dim]
    unit = coord.attrs.get("unit", coord.attrs.get("units"))
    if dim not in coord.dims:
        raise ValueError(
            f"{what}: coordinate {dim!r} must run along {dim!r}; it has dims "
            f"{coord.dims}."
        )
    if unit != curve_model.axis_unit:
        raise ValueError(
            f"{what}: coordinate {dim!r} has unit {unit!r}, but "
            f"{curve_model.axis_unit!r} is needed. Assign the axis values in "
            f"{curve_model.axis_unit} with attrs={{'unit': {curve_model.axis_unit!r}}}."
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
    if distinct < curve_model.min_points:
        raise ValueError(
            f"{what}: {dim!r} needs at least {curve_model.min_points} distinct values; "
            f"it has {distinct}."
        )
    return values


# Kind and browser label of every tool setting the browser may change. Kinds:
# "bool", "positive" (finite > 0), "not_negative" (finite >= 0), "optional"
# (None or finite >= 0), "count" (integer >= 2), "axis" (None or finite) or a
# tuple of choices.
_OPTION_KINDS: dict[str, tuple[str | tuple[str, ...], str]] = {
    "fit_baseline": ("bool", "baseline"),
    "maximum_t2_ms": ("positive", "max T2"),
    "minimum_t2_ms": ("optional", "min T2"),
    "adc_model": (tuple(ADC_MODELS), "ADC model"),
    "minimum_adc_mm2_per_s": ("optional", "min ADC"),
    "maximum_adc_mm2_per_s": ("optional", "max ADC"),
    "minimum_adc_slow_mm2_per_s": ("not_negative", "slow ADC min"),
    "maximum_adc_slow_mm2_per_s": ("positive", "slow ADC max"),
    "minimum_adc_fast_mm2_per_s": ("not_negative", "fast ADC min"),
    "maximum_adc_fast_mm2_per_s": ("positive", "fast ADC max"),
    "minimum_t1_ms": ("positive", "min T1"),
    "maximum_t1_ms": ("positive", "max T1"),
    "t1_steps": ("count", "T1 steps"),
    "signal_threshold": ("optional", "threshold"),
    "axis_minimum": ("axis", "sample window start"),
    "axis_maximum": ("axis", "sample window end"),
    "solver": (("least_squares", "grid_search", "golden_section"), "solver"),
}

# Own solvers of each model that shares the one CurveFitState.solver field.
_T1_SOLVERS = ("grid_search", "golden_section")
_T2_SOLVERS = ("least_squares", "golden_section")


def _effective_solver(solver: str, valid: tuple[str, ...], default: str) -> str:
    """Return ``solver`` if one of ``valid``, else ``default``.

    One ``CurveFitState.solver`` field is shared by T1 and T2; this maps a
    choice left over from switching from the other model to this model's own
    default, instead of an invalid value reaching its fit or its dropdown.
    """
    return solver if solver in valid else default


def set_curve_fit_option(state: CurveFitState, name: str, value: Any) -> None:
    """Change one setting of the quantitative fit tool.

    Parameters
    ----------
    state : CurveFitState
        Tool state; the attribute ``name`` is replaced.
    name : str
        Name of a setting of :class:`CurveFitState` other than ``message``.
    value : Any
        New value, in the unit of the setting: converted to bool for
        ``fit_baseline``, to an int for ``t1_steps``, kept as text for
        ``adc_model`` and ``solver`` and converted to float otherwise. None
        or an empty text clears an optional setting (a bound, the threshold
        or an end of the sample window).

    Raises
    ------
    ValueError
        If the setting does not exist or the value does not suit it: not a
        finite number, negative where a bound or threshold must not be,
        not positive for an upper bound, fewer than 2 T1 grid values, or an
        unknown ADC model or solver.
    """
    if name not in _OPTION_KINDS:
        raise ValueError(
            f"Curve fit: unknown setting {name!r}; choose one of "
            f"{', '.join(map(repr, _OPTION_KINDS))}."
        )
    kind, label = _OPTION_KINDS[name]
    what = f"Curve fit: {label} ({name})"
    if kind == "bool":
        setattr(state, name, bool(value))
        return
    if isinstance(kind, tuple):
        if value not in kind:
            raise ValueError(f"{what} must be one of {', '.join(kind)}; got {value!r}.")
        setattr(state, name, value)
        return
    if kind in ("optional", "axis") and (value is None or str(value).strip() == ""):
        setattr(state, name, None)
        return
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = float("nan")
    if kind == "count":
        if not (np.isfinite(number) and number == int(number) and number >= 2):
            raise ValueError(
                f"{what} must be a whole number of at least 2; got {value!r}."
            )
        setattr(state, name, int(number))
        return
    valid = (
        np.isfinite(number)
        and {
            "positive": number > 0,
            "not_negative": number >= 0,
            "optional": number >= 0,
            "axis": True,
        }[kind]
    )
    if not valid:
        need = {
            "positive": "a positive number",
            "not_negative": "a number not below 0",
            "optional": "empty or a number not below 0",
            "axis": "empty or a finite number",
        }[kind]
        raise ValueError(f"{what} must be {need}; got {value!r}.")
    setattr(state, name, number)


def _range_text(lower: float | None, upper: float | None) -> str:
    """Return ``"lower–upper"`` with an open end shown as nothing."""
    low = "" if lower is None else f"{lower:g}"
    high = "" if upper is None else f"{upper:g}"
    return f"{low}–{high}"


def _sample_window(
    data: xr.DataArray, curve_model: CurveModel, state: CurveFitState
) -> xr.DataArray:
    """Return the samples of ``data`` inside the window of the tool settings."""
    lower, upper = state.axis_minimum, state.axis_maximum
    if lower is None and upper is None:
        return data
    what = f"Curve fit {curve_model.label}"
    if lower is not None and upper is not None and lower >= upper:
        raise ValueError(
            f"{what}: the sample window must start below its end; got "
            f"{lower:g} to {upper:g} {curve_model.axis_unit}."
        )
    coord = data.coords[curve_model.dim]
    if coord.dims != (curve_model.dim,):
        raise ValueError(
            f"{what}: a sample window needs axis values that are the same in "
            f"every voxel; {curve_model.dim!r} has dims {coord.dims}. Clear the window."
        )
    values = np.asarray(coord.values, dtype=float)
    keep = np.ones(values.shape, dtype=bool)
    if lower is not None:
        keep &= values >= lower
    if upper is not None:
        keep &= values <= upper
    return data.isel({curve_model.dim: np.flatnonzero(keep)})


def _t1_grid_s(
    state: CurveFitState, curve_model: CurveModel
) -> tuple[float, ...] | None:
    """Return the T1 search grid in s, or None for the default grid of the fit."""
    grid = (state.minimum_t1_ms, state.maximum_t1_ms, state.t1_steps)
    if grid == _DEFAULT_T1_GRID:
        return None
    if state.minimum_t1_ms >= state.maximum_t1_ms:
        raise ValueError(
            f"Curve fit {curve_model.label}: min T1 ({state.minimum_t1_ms:g} ms) must "
            f"lie below max T1 ({state.maximum_t1_ms:g} ms)."
        )
    grid_ms = np.linspace(state.minimum_t1_ms, state.maximum_t1_ms, state.t1_steps)
    return tuple(float(value) for value in grid_ms / 1000.0)


def run_curve_fit(
    data: xr.DataArray,
    curve_model: CurveModel,
    state: CurveFitState,
    execution: ExecutionConfig | None = None,
) -> xr.Dataset:
    """Fit the model along the curve axis in every voxel.

    Parameters
    ----------
    data : xarray.DataArray
        Signal with dimension ``curve_model.dim``; all other dimensions are voxels.
        Not modified. ADC and T2 fit the magnitude; T1 fits the values as
        given (real or complex).
    curve_model : CurveModel
        Model to fit.
    state : CurveFitState
        Tool settings: the sample window and the threshold for every
        model, the ranges of the model, ``fit_baseline`` and the search
        grid for T1. Not modified.
    execution : ExecutionConfig or None, optional
        Parallel execution of the fit; None uses the default of the fit
        options (all CPU cores).

    Returns
    -------
    xarray.Dataset
        The result of :func:`~hypermri.analysis.quantitative.fit_adc`,
        :func:`~hypermri.analysis.quantitative.fit_adc_biexponential`,
        :func:`~hypermri.analysis.quantitative.fit_t2` or
        :func:`~hypermri.analysis.quantitative.fit_t1` on the samples inside
        the window, with the voxel dimensions of ``data``. Failed voxels are
        NaN. The bounds are recorded in the attributes (for T2
        ``attrs["maximum_t2_s"]``, otherwise in
        ``attrs["fit_prepared_options"]``).

    Raises
    ------
    ValueError
        If the axis fails :func:`check_curve_axis` before or after the
        sample window, the window or T1 grid is empty or reversed, or the
        fit rejects the data or a range.
    """
    check_curve_axis(data, curve_model)
    data = _sample_window(data, curve_model, state)
    check_curve_axis(data, curve_model)
    if curve_model.model == "adc":
        return fit_adc(
            data,
            ADCFitOptions(
                signal_threshold=state.signal_threshold,
                minimum_adc_mm2_per_s=state.minimum_adc_mm2_per_s,
                maximum_adc_mm2_per_s=state.maximum_adc_mm2_per_s,
                execution=execution,
            ),
        )
    if curve_model.model == "adc_biexp":
        return fit_adc_biexponential(
            data,
            ADCBiexponentialFitOptions(
                adc_slow_bounds_mm2_per_s=(
                    state.minimum_adc_slow_mm2_per_s,
                    state.maximum_adc_slow_mm2_per_s,
                ),
                adc_fast_bounds_mm2_per_s=(
                    state.minimum_adc_fast_mm2_per_s,
                    state.maximum_adc_fast_mm2_per_s,
                ),
                signal_threshold=state.signal_threshold,
                execution=execution,
            ),
        )
    if curve_model.model == "t2":
        return fit_t2(
            data,
            T2FitOptions(
                signal_threshold=state.signal_threshold,
                maximum_t2_ms=state.maximum_t2_ms,
                minimum_t2_ms=state.minimum_t2_ms,
                solver=_effective_solver(state.solver, _T2_SOLVERS, "least_squares"),
                execution=execution,
            ),
        )
    return fit_t1(
        data,
        T1FitOptions(
            t1_values_s=_t1_grid_s(state, curve_model),
            fit_baseline=state.fit_baseline,
            signal_threshold=state.signal_threshold,
            solver=_effective_solver(state.solver, _T1_SOLVERS, "grid_search"),
            execution=execution,
        ),
    )


def run_curve_test_fit(
    data: xr.DataArray,
    curve_model: CurveModel,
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
        Signal with dimension ``curve_model.dim``. Not modified.
    curve_model : CurveModel
        Model to fit.
    state : CurveFitState
        Tool settings, as for :func:`run_curve_fit`. Not modified.
    indices : dict
        Zero-based position of the voxel per dimension of ``data``;
        dimensions not named use 0, ``curve_model.dim`` is ignored, indices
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
        if dim != curve_model.dim
    }
    return run_curve_fit(
        data.isel(voxel), curve_model, state, ExecutionConfig(use_multiprocessing=False)
    )


def model_signal(
    curve_model: CurveModel, parameters: dict[str, Any], x: np.ndarray
) -> np.ndarray:
    """Return the fitted model signal of one voxel.

    Parameters
    ----------
    curve_model : CurveModel
        Fitted model.
    parameters : dict
        Fit result of the voxel: ``s0`` and ``adc`` (mm²/s) for ADC, ``s0``,
        ``adc_slow``, ``adc_fast`` (mm²/s) and ``f_fast`` for the
        biexponential ADC, ``s0`` and ``t2`` (ms) for T2, ``A``, ``B`` and
        ``t1`` (ms) for T1.
    x : numpy.ndarray
        One-dimensional axis values in ``curve_model.axis_unit``.

    Returns
    -------
    numpy.ndarray
        Model signal at ``x`` in the signal units of the fit; complex for a
        complex T1 fit.
    """
    x = np.asarray(x, dtype=float)
    if curve_model.model == "adc":
        signal = monoexponential_adc_model(
            x, np.float64(parameters["s0"]), np.float64(parameters["adc"])
        )
    elif curve_model.model == "adc_biexp":
        signal = biexponential_adc_model(
            x,
            float(parameters["s0"]),
            float(parameters["adc_slow"]),
            float(parameters["adc_fast"]),
            float(parameters["f_fast"]),
        )
    elif curve_model.model == "t2":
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


def _measured_rephase_choice(
    raw_measured: np.ndarray, x: np.ndarray, dim: str
) -> tuple[complex, float]:
    """Return the phase rotation and sign flip the measured voxel's Rephased display used.

    Reproduces :func:`~hypermri.utils.mathematics.calculations.rephase_complex_signal`
    and, by ``dim``,
    :func:`~hypermri.utils.mathematics.calculations.orient_recovery_sign` or
    :func:`~hypermri.utils.mathematics.calculations.orient_positive_sign` for
    one voxel's raw curve, so a fit curve can be rotated and signed by the
    exact same choice instead of estimating its own.
    """
    raw_measured = np.asarray(raw_measured)
    mean_angle = np.angle(np.mean(raw_measured**2)) / 2.0
    rotation = complex(np.exp(-1j * mean_angle))
    rephased = np.real(raw_measured * rotation)
    if dim == "inversion_idx":
        weights = np.asarray(x, dtype=float)
        weights = weights - np.mean(weights)
        trend = np.sum(weights * rephased)
        sign = -1.0 if trend < 0 else 1.0
    else:
        vote = np.sum(rephased * np.abs(rephased))
        sign = -1.0 if vote < 0 else 1.0
    return rotation, sign


def _fit_display_part(
    values: np.ndarray,
    part: str,
    x: np.ndarray,
    dim: str,
    rephase_choice: tuple[complex, float] | None,
) -> np.ndarray:
    """Return a fit curve's displayed part, matching the measured curve's Rephased convention.

    ``rephase_choice``, from :func:`_measured_rephase_choice` of the measured
    voxel, is applied as-is so the fit curve shares its exact phase and sign;
    None estimates both from the fit curve's own values instead, as a
    fallback when no measured curve is available. Any other part is
    unchanged.
    """
    if part != "Rephased":
        return select_complex_part(values, part)
    if rephase_choice is None:
        rephased = np.real(rephase_complex_signal(values, axis=-1))
        if dim == "inversion_idx":
            return orient_recovery_sign(rephased, x, axis=-1)
        return orient_positive_sign(rephased, axis=-1)
    rotation, sign = rephase_choice
    values = np.asarray(values)
    rephased = (
        np.real(values * rotation) if np.iscomplexobj(values) else np.real(values)
    )
    return sign * rephased


def curve_fit_curves(
    curve_model: CurveModel,
    parameters: dict[str, Any],
    x: np.ndarray,
    measured: np.ndarray,
    state: Any,
    raw_measured: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Return the fit curve and residual of one voxel for the curve panel.

    Parameters
    ----------
    curve_model : CurveModel
        Fitted model.
    parameters : dict
        Fit result of the voxel, see :func:`model_signal`.
    x : numpy.ndarray
        Axis values of the measured curve in ``curve_model.axis_unit``.
    measured : numpy.ndarray
        Displayed measured curve at ``x`` (already the shown complex part).
    state : PlotState
        Viewer state: ``state.spectral.spec_part`` chooses the complex part
        of the fit, ``state.spectral.show_fit_residual`` the residual.
    raw_measured : numpy.ndarray or None, optional
        Measured voxel curve before any complex-part transform, at the same
        points as ``x``. With ``spec_part`` ``"Rephased"`` it supplies the
        phase and sign the fit curve is shown with, so it matches
        ``measured`` exactly instead of estimating its own; None falls back
        to that estimate.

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
    rephase_choice = (
        _measured_rephase_choice(raw_measured, x, curve_model.dim)
        if part == "Rephased" and raw_measured is not None
        else None
    )
    dense_x = np.linspace(float(x.min()), float(x.max()), _FIT_CURVE_POINTS)
    dense_y = _fit_display_part(
        model_signal(curve_model, parameters, dense_x),
        part,
        dense_x,
        curve_model.dim,
        rephase_choice,
    )
    curves = [
        {
            "name": f"Fit {curve_model.label}",
            "x": dense_x.tolist(),
            "y": _finite_list(dense_y),
            "color": _FIT_COLOUR,
        }
    ]
    payload = RenderPayload(
        spectral_x=x,
        spectral_y=measured,
        overlays={
            "Fit": _fit_display_part(
                model_signal(curve_model, parameters, x),
                part,
                x,
                curve_model.dim,
                rephase_choice,
            )
        },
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


def curve_fit_summary(curve_model: CurveModel, result: xr.Dataset) -> str:
    """Return a one-line note on a finished curve fit.

    Parameters
    ----------
    curve_model : CurveModel
        Fitted model.
    result : xarray.Dataset
        Fit result of :func:`run_curve_fit`. Not modified.

    Returns
    -------
    str
        Number of voxels with a finite result, the median result with its
        unit (for the biexponential ADC also the fast ADC and its fraction)
        and how many results lie at a bound of their range.
    """
    values = np.asarray(result[curve_model.result_variable].values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return f"{curve_model.label}: no voxel could be fitted."
    summary = (
        f"{curve_model.label}: {finite.size} of {values.size} voxels fitted, median "
        f"{curve_model.result_variable} {np.median(finite):.4g} {curve_model.result_unit}"
    )
    if curve_model.model == "adc_biexp":
        fast = np.asarray(result["adc_fast"].values, dtype=float)
        fraction = np.asarray(result["f_fast"].values, dtype=float)
        summary += (
            f", adc_fast {np.nanmedian(fast):.4g} mm²/s, "
            f"f_fast {np.nanmedian(fraction):.3g}"
        )
    summary += "."
    bounds = _parameter_bounds(curve_model, result).get(curve_model.result_variable)
    if bounds is not None:
        for side, bound in zip(("lower", "upper"), bounds, strict=True):
            count = int(np.count_nonzero(_at_bound(finite, bounds, side)))
            if count:
                summary += f" {count} at the {side} bound {bound:.4g} {curve_model.result_unit}."
    return summary


def curve_test_fit_summary(curve_model: CurveModel, result: xr.Dataset) -> str:
    """Return a one-line note on a test fit of one voxel.

    Parameters
    ----------
    curve_model : CurveModel
        Fitted model.
    result : xarray.Dataset
        Result of :func:`run_curve_test_fit`. Not modified.

    Returns
    -------
    str
        The fitted value with its unit and whether it lies at a bound of its
        range, with a hint to widen the range.
    """
    value = float(np.asarray(result[curve_model.result_variable].values).ravel()[0])
    if not np.isfinite(value):
        return f"Test fit {curve_model.label}: the selected voxel could not be fitted."
    note = (
        f"Test fit {curve_model.label}: {curve_model.result_variable} = {value:.4g} "
        f"{curve_model.result_unit} in the selected voxel."
    )
    bounds = _parameter_bounds(curve_model, result).get(curve_model.result_variable)
    if bounds is not None:
        for side, bound in zip(("lower", "upper"), bounds, strict=True):
            if _at_bound(np.array(value), bounds, side):
                hint = (
                    "raise max T2"
                    if (curve_model.model, side) == ("t2", "upper")
                    else "widen the range"
                )
                note += (
                    f" It lies at the {side} bound {bound:.4g} "
                    f"{curve_model.result_unit}; {hint}."
                )
    return note


def curve_fit_table(
    curve_model: CurveModel,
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
    curve_model : CurveModel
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
        failed fit) and ``status`` (one per column). A parameter with a
        range in the fit (T2 between its bounds and S0 not below 0 for T2,
        the bounded ADC, both ADCs, ``f_fast`` and S0 of the biexponential
        ADC, T1 on its search grid) has status ``"at_lower_bound"``,
        ``"at_upper_bound"`` or ``"estimated"``; others and failed fits have
        ``""``. The result can be sent as JSON.
    """
    parameters = voxel_parameters(result, indices)
    bounds = _parameter_bounds(curve_model, result)
    columns, values, status = [], [], []
    for name, label in _TABLE_COLUMNS[curve_model.model]:
        if name not in parameters:
            continue
        value = float(np.real(parameters[name]))
        finite = np.isfinite(value)
        columns.append({"name": name, "label": label})
        values.append(value if finite else None)
        if name not in bounds or not finite:
            status.append("")
        elif _at_bound(np.array(value), bounds[name], "lower"):
            status.append("at_lower_bound")
        elif _at_bound(np.array(value), bounds[name], "upper"):
            status.append("at_upper_bound")
        else:
            status.append("estimated")
    return {
        "columns": columns,
        "row": {
            "label": "test fit" if test_fit else "map",
            "values": values,
            "status": status,
        },
    }


def _parameter_bounds(
    curve_model: CurveModel, result: xr.Dataset
) -> dict[str, tuple[float, float]]:
    """Return the range of every bounded fit parameter, in the table units.

    The ranges come from the attributes the fit records, so a result keeps
    the ranges it was fitted with. Parameters without a range are missing.
    """
    options = result.attrs.get("fit_prepared_options", {})
    if curve_model.model == "t2" and "maximum_t2_s" in result.attrs:
        lower_ms = float(result.attrs.get("minimum_t2_s", 0.0)) * 1000.0
        upper_ms = float(result.attrs["maximum_t2_s"]) * 1000.0
        return {"t2": (lower_ms, upper_ms), "s0": (0.0, np.inf)}
    if curve_model.model == "adc" and "maximum_adc_mm2_per_s" in options:
        return {
            "adc": (
                float(options["minimum_adc_mm2_per_s"]),
                float(options["maximum_adc_mm2_per_s"]),
            )
        }
    if curve_model.model == "adc_biexp" and "adc_slow_bounds_mm2_per_s" in options:
        return {
            "adc_slow": tuple(map(float, options["adc_slow_bounds_mm2_per_s"])),
            "adc_fast": tuple(map(float, options["adc_fast_bounds_mm2_per_s"])),
            "f_fast": (0.0, 1.0),
            "s0": (0.0, np.inf),
        }
    if curve_model.model == "t1" and "t1_values_ms" in options:
        grid = np.asarray(options["t1_values_ms"], dtype=float)
        return {"t1": (float(grid.min()), float(grid.max()))}
    return {}


def _at_bound(values: np.ndarray, bounds: tuple[float, float], side: str) -> np.ndarray:
    """Return where values lie at the lower or upper bound of a range."""
    lower, upper = bounds
    values = np.asarray(values, dtype=float)
    if np.isfinite(upper):
        scale = upper - lower
    else:
        scale = np.maximum(abs(lower), np.abs(values))
    margin = _BOUND_TOLERANCE * scale
    if side == "lower":
        return values <= lower + margin
    return np.isfinite(upper) & (values >= upper - margin)


def curve_fit_settings(
    state: CurveFitState, curve_model: CurveModel | None
) -> dict[str, Any]:
    """Return the tool state as the browser shows it.

    Parameters
    ----------
    state : CurveFitState
        Tool state. Not modified.
    curve_model : CurveModel or None
        Model of the current curve axis; None when the tool is not offered.

    Returns
    -------
    dict
        The settings of :class:`CurveFitState` and ``offered``, ``model``
        (name of the model), ``label``, ``axis_unit``, ``result_unit``, ``formula`` and
        ``method`` of the model.
    """
    settings = asdict(state)
    settings["offered"] = curve_model is not None
    if curve_model is not None:
        settings.update(
            model=curve_model.model,
            label=curve_model.label,
            axis_unit=curve_model.axis_unit,
            result_unit=curve_model.result_unit,
            formula=curve_model.formula,
            method=curve_model.method,
        )
        if curve_model.model == "t1":
            settings["solver"] = _effective_solver(
                state.solver, _T1_SOLVERS, "grid_search"
            )
        elif curve_model.model == "t2":
            settings["solver"] = _effective_solver(
                state.solver, _T2_SOLVERS, "least_squares"
            )
    return settings


def _finite_list(values: Any) -> list[float | None]:
    """Return values as a JSON list with None for non-finite samples."""
    array = np.asarray(values, dtype=float).ravel()
    return [float(v) if np.isfinite(v) else None for v in array]
