"""Monoexponential magnitude T2 model for quantitative echo images.

Unweighted nonlinear least squares fits signal space without an offset. Every
finite echo magnitude above threshold participates; at least three valid echoes
and two distinct echo times are required. Calculation uses float64 and seconds.
T2 is bounded above, by default at 5 seconds (option ``maximum_t2_ms``), and
may be bounded below (option ``minimum_t2_ms``, default no bound above 0).
Only the returned T2 map and those options use ms.
No fit uncertainty is estimated.
"""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np
import xarray as xr
from scipy.optimize import least_squares

from hypermri.analysis.fitting.execution import copy_execution_params
from hypermri.analysis.fitting.golden_section import fit_exponential_decay
from hypermri.analysis.fitting.result_metadata import attach_fit_metadata

MODEL_ID = "t2"
RESULT_MODEL_NAME = "monoexponential_t2"
MODEL_EQUATION = "s0 * exp(-echo_time_s / (t2 / 1000))"
OUTPUT_PARAM_NAMES = ["t2", "s0", "rss_t2"]
_MILLISECONDS_PER_SECOND = 1000.0
# Echoes are kept strictly above it, so 0 leaves out only exact zeros.
_DEFAULT_SIGNAL_THRESHOLD = 0.0
_MINIMUM_VALID_ECHOES = 3
_MAXIMUM_T2_S = 5.0
_SOLVERS = ("least_squares", "golden_section")


def _validate_options(params):
    allowed = {
        "signal_threshold",
        "maximum_t2_ms",
        "minimum_t2_ms",
        "dynamic_dim",
        "use_multiprocessing",
        "number_of_cpu_cores",
        "fit_type",
        "model_id",
        "model_name",
        "solver",
    }
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"Unknown T2 fit options: {sorted(unknown)}.")
    threshold = params.get("signal_threshold", _DEFAULT_SIGNAL_THRESHOLD)
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not np.isfinite(threshold)
        or threshold < 0
    ):
        raise ValueError("T2 signal_threshold must be finite and nonnegative.")
    maximum = params.get("maximum_t2_ms", _MAXIMUM_T2_S * _MILLISECONDS_PER_SECOND)
    if (
        isinstance(maximum, bool)
        or not isinstance(maximum, Real)
        or not np.isfinite(maximum)
        or maximum <= 0
    ):
        raise ValueError(
            f"T2 maximum_t2_ms must be a finite positive time in ms; got {maximum!r}."
        )
    minimum = params.get("minimum_t2_ms")
    if minimum is not None and (
        isinstance(minimum, bool)
        or not isinstance(minimum, Real)
        or not np.isfinite(minimum)
        or minimum < 0
        or minimum >= maximum
    ):
        raise ValueError(
            "T2 minimum_t2_ms must be a finite time in ms, not negative and below "
            f"maximum_t2_ms ({maximum!r} ms); got {minimum!r}."
        )
    dim = params.get("dynamic_dim", "echo_idx")
    if not isinstance(dim, str) or not dim:
        raise TypeError("T2 dynamic_dim must be a nonempty dimension name.")
    solver = params.get("solver") or "least_squares"
    if not isinstance(solver, str) or solver not in _SOLVERS:
        raise ValueError(f"T2 solver must be one of {_SOLVERS}; got {solver!r}.")
    if "use_multiprocessing" in params and not isinstance(
        params["use_multiprocessing"], bool
    ):
        raise TypeError("use_multiprocessing must be a boolean.")
    workers = params.get("number_of_cpu_cores", -1)
    if isinstance(workers, bool) or not isinstance(workers, Integral) or workers == 0:
        raise ValueError("number_of_cpu_cores must be a nonzero integer.")


def _echo_times(data, dim):
    if dim not in data.dims or dim not in data.coords:
        raise ValueError(
            f"T2 fitting requires the {dim!r} echo dimension and coordinate in seconds."
        )
    coord = data.coords[dim]
    if coord.dims != (dim,) or coord.attrs.get("unit", coord.attrs.get("units")) != "s":
        raise ValueError(
            f"T2 coordinate {dim!r} must be one-dimensional with unit='s'."
        )
    times = np.asarray(coord.values, dtype=float)
    if (
        times.size < _MINIMUM_VALID_ECHOES
        or not np.all(np.isfinite(times))
        or np.any(times < 0)
        or np.unique(times).size < 2
    ):
        raise ValueError(
            "T2 fitting requires at least three finite nonnegative echo times in seconds and two distinct times."
        )
    return times


def _validate_prepared(data, params):
    _validate_options(params)
    if not {"dynamic_dim", "signal_threshold"}.issubset(params):
        raise ValueError(
            "Prepared T2 settings require dynamic_dim and signal_threshold; use prepare_fit_params(data, 't2', options)."
        )
    if params.get("solver") == "golden_section" and not params.get("minimum_t2_ms"):
        raise ValueError(
            "Prepared T2 settings with solver='golden_section' require a positive "
            "minimum_t2_ms; use prepare_fit_params(data, 't2', options)."
        )
    _echo_times(data, params["dynamic_dim"])


def prepare_t2_fit_params_dataset(
    data: xr.DataArray,
    fit_params: dict | xr.Dataset | None = None,
    return_params_info: bool = False,
) -> xr.Dataset | None:
    """Validate T2 sampling and prepare the effective scientific settings.

    Parameters
    ----------
    data : xarray.DataArray
        Real/complex echo signal; selected dynamic coordinate must declare
        seconds, contain at least three finite nonnegative times and at least
        two distinct times. Remaining dimensions identify independent voxels.
    fit_params : dict or xarray.Dataset or None, optional
        Signal threshold, upper T2 bound ``maximum_t2_ms`` (ms), optional
        lower T2 bound ``minimum_t2_ms`` (ms), ``solver``
        (``"least_squares"`` or ``"golden_section"``), dynamic_dim and shared
        worker settings. None retains model defaults (threshold 0, maximum
        5000 ms, no lower bound, least_squares, echo_idx). The golden-section
        search needs a lower bound; without a positive ``minimum_t2_ms`` it is
        the first positive echo time. Prepared attributes are copied. Unknown
        settings fail explicitly. No input or option mutation occurs.
    return_params_info : bool, optional
        Return None after validation instead of preparing a Dataset.

    Returns
    -------
    xarray.Dataset or None
        Attributes with model identifiers and effective settings. No acquired
        samples are read or fitted; coordinates are inspected eagerly, with no
        cache. All echo times and numerical calculations remain in seconds.

    Raises
    ------
    TypeError, ValueError
        Invalid options, coordinate units or incompatible echo sampling.
    """
    params = dict(
        fit_params.attrs if isinstance(fit_params, xr.Dataset) else fit_params or {}
    )
    _validate_options(params)
    dim = params.get("dynamic_dim", "echo_idx")
    times = _echo_times(data, dim)
    solver = params.get("solver") or "least_squares"
    maximum_ms = float(
        params.get("maximum_t2_ms", _MAXIMUM_T2_S * _MILLISECONDS_PER_SECOND)
    )
    minimum_ms = params.get("minimum_t2_ms")
    if solver == "golden_section" and not minimum_ms:
        # The search needs a finite range of decay rates.
        minimum_ms = float(times[times > 0].min()) * _MILLISECONDS_PER_SECOND
        if minimum_ms >= maximum_ms:
            raise ValueError(
                "T2 solver 'golden_section' searches from the first echo time "
                f"({minimum_ms:g} ms), which is not below maximum_t2_ms "
                f"({maximum_ms:g} ms); raise maximum_t2_ms or set a smaller "
                "positive minimum_t2_ms."
            )
    if return_params_info:
        return None
    attrs = {
        # fit_type duplicates model_id and is to be replaced by it.
        "fit_type": MODEL_ID,
        "model_id": MODEL_ID,
        "model_name": RESULT_MODEL_NAME,
        "dynamic_dim": dim,
        "signal_threshold": params.get("signal_threshold", _DEFAULT_SIGNAL_THRESHOLD),
        "maximum_t2_ms": maximum_ms,
        "solver": solver,
    }
    if minimum_ms is not None:
        attrs["minimum_t2_ms"] = float(minimum_ms)
    copy_execution_params(params, attrs)
    return xr.Dataset(attrs=attrs)


def _fit_decay(
    signal, times_s, threshold, maximum_t2_s=_MAXIMUM_T2_S, minimum_t2_s=0.0
):
    """Fit float64 seconds; normalize signal scale only for solver conditioning.

    ``maximum_t2_s`` and ``minimum_t2_s`` are the upper and lower T2 bounds
    of the solver in seconds; a lower bound of 0 means T2 only stays positive.
    """
    magnitude = np.abs(np.asarray(signal)).astype(np.float64)
    valid = np.isfinite(magnitude) & (magnitude > threshold)
    failed = dict.fromkeys(OUTPUT_PARAM_NAMES, np.nan)
    times = np.asarray(times_s, dtype=np.float64)[valid]
    if times.size < _MINIMUM_VALID_ECHOES or np.unique(times).size < 2:
        return failed
    values = magnitude[valid]
    scale = np.max(values)
    normalized = values / scale
    # Log regression supplies initialization only; the objective is signal RSS.
    slope = np.linalg.lstsq(
        np.column_stack((np.ones(times.size), times)), np.log(normalized), rcond=None
    )[0][1]
    lowest_t2 = max(minimum_t2_s, np.finfo(float).tiny)
    fallback_t2 = min(max(np.ptp(times), np.max(times), 0.001, lowest_t2), maximum_t2_s)
    initial_t2 = (
        min(max(-1.0 / slope, lowest_t2), maximum_t2_s) if slope < 0 else fallback_t2
    )
    decay = np.exp(-times / initial_t2)
    if np.sum(decay**2) == 0:
        initial_t2 = fallback_t2
        decay = np.exp(-times / initial_t2)
    initial_s0 = np.dot(decay, normalized) / np.dot(decay, decay)
    try:
        result = least_squares(
            lambda params: params[0] * np.exp(-times / params[1]) - normalized,
            [initial_s0, initial_t2],
            bounds=([0.0, lowest_t2], [np.inf, maximum_t2_s]),
            x_scale="jac",
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
            max_nfev=2000,
        )
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return failed
    s0, t2_s = result.x
    if not result.success or not np.all(np.isfinite(result.x)) or t2_s <= 0:
        return failed
    s0 *= scale
    residuals = s0 * np.exp(-times / t2_s) - values
    return {
        "t2": t2_s * _MILLISECONDS_PER_SECOND,
        "s0": s0,
        "rss_t2": float(np.sum(residuals**2)),
    }


def fit_t2_golden_section_dataset(data: xr.DataArray, params: dict) -> xr.Dataset:
    """Fit T2 for every voxel at once via a vectorized golden-section search.

    Only finite magnitudes above the signal threshold are fitted, in float64
    and seconds. A voxel with fewer than three such echoes or without two
    distinct echo times is NaN. T2 is searched between
    ``minimum_t2_ms`` and ``maximum_t2_ms`` of the prepared settings. The
    search assumes one minimum of the squared residuals in that range. S0
    follows in closed form and is never negative, because magnitudes are not.

    Parameters
    ----------
    data : xarray.DataArray
        Real or complex echo signal.
    params : dict
        Prepared T2 settings, as returned by
        :func:`prepare_t2_fit_params_dataset`, with a positive
        ``minimum_t2_ms``.

    Returns
    -------
    xarray.Dataset
        t2 (ms), s0 (signal units) and rss_t2 per voxel with fit metadata.
        The input is not modified.

    Raises
    ------
    ValueError
        If the echo coordinate is missing, not in seconds or too short.
    """
    dim = params.get("dynamic_dim", "echo_idx")
    times_s = _echo_times(data, dim)
    threshold = params.get("signal_threshold", _DEFAULT_SIGNAL_THRESHOLD)

    axis = data.dims.index(dim)
    voxel_dims = [d for d in data.dims if d != dim]
    magnitude = np.abs(np.moveaxis(np.asarray(data.values), axis, -1)).astype(
        np.float64
    )
    mask = np.isfinite(magnitude) & (magnitude > threshold)
    # A zero weight does not remove NaN or infinity (0 * NaN is NaN).
    magnitude = np.where(mask, magnitude, 0.0)
    latest = np.where(mask, times_s, -np.inf).max(axis=-1)
    earliest = np.where(mask, times_s, np.inf).min(axis=-1)
    failed = (np.count_nonzero(mask, axis=-1) < _MINIMUM_VALID_ECHOES) | (
        latest <= earliest
    )

    decay, scale, rss = fit_exponential_decay(
        times_s,
        magnitude,
        bounds=(1.0 / maximum_t2_s(params), 1.0 / minimum_t2_s(params)),
        weights=mask.astype(np.float64),
    )
    t2_s = 1.0 / decay
    t2_ms = np.where(failed, np.nan, t2_s * _MILLISECONDS_PER_SECOND)
    s0 = np.where(failed, np.nan, np.real(scale))
    rss_t2 = np.where(failed, np.nan, rss)

    coords = {
        name: coord for name, coord in data.coords.items() if dim not in coord.dims
    }
    output = xr.Dataset(
        {
            "t2": (voxel_dims, t2_ms),
            "s0": (voxel_dims, s0),
            "rss_t2": (voxel_dims, rss_t2),
        },
        coords=coords,
    )
    return attach_fit_metadata(
        output_dataset=output,
        data=data,
        fit_type=MODEL_ID,
        fit_params=params,
        model_name=RESULT_MODEL_NAME,
        model_equation=MODEL_EQUATION,
        dynamic_dim=dim,
    )


def _attach_metadata(result, data, params):
    dim = params["dynamic_dim"]
    result["echo_times_s"] = data.coords[dim].copy(deep=True)
    result["echo_times_s"].attrs.update(unit="s", units="s")
    result["t2"].attrs.update(
        unit="ms", units="ms", long_name="transverse relaxation time"
    )
    signal_unit = data.attrs.get("unit", data.attrs.get("units", "input signal units"))
    result["s0"].attrs["unit"] = signal_unit
    result["rss_t2"].attrs.update(
        unit=f"({signal_unit})^2",
        definition="sum of squared magnitude signal residuals over included echoes",
    )
    result.attrs.update(
        t2_output_units="ms",
        echo_time_units="s",
        fit_uncertainty="not calculated",
        minimum_valid_echoes=_MINIMUM_VALID_ECHOES,
        maximum_t2_s=maximum_t2_s(params),
        **(
            {"minimum_t2_s": minimum_t2_s(params)}
            if params.get("minimum_t2_ms") is not None
            else {}
        ),
        fit_objective="unweighted magnitude signal RSS; no offset",
    )


def maximum_t2_s(params) -> float:
    """Return the upper T2 bound in seconds of prepared or supplied settings."""
    return (
        float(params.get("maximum_t2_ms", _MAXIMUM_T2_S * _MILLISECONDS_PER_SECOND))
        / _MILLISECONDS_PER_SECOND
    )


def minimum_t2_s(params) -> float:
    """Return the lower T2 bound in seconds of prepared or supplied settings.

    0 when ``minimum_t2_ms`` is missing or None (T2 only stays positive).
    """
    minimum = params.get("minimum_t2_ms")
    return 0.0 if minimum is None else float(minimum) / _MILLISECONDS_PER_SECOND


def monoexponential_t2_model(
    echo_times_s: xr.DataArray | np.ndarray,
    s0: xr.DataArray,
    t2: xr.DataArray,
    *,
    dynamic_dim: str = "echo_idx",
) -> xr.DataArray:
    """Reconstruct magnitude echo signals from S0 and a T2 map in milliseconds.

    Parameters
    ----------
    echo_times_s : xarray.DataArray or numpy.ndarray
        One-dimensional finite nonnegative echo times in seconds, in acquisition
        order. Labelled arrays retain coordinates; arrays use dynamic_dim.
    s0 : xarray.DataArray
        Initial magnitude in input signal units, with arbitrary voxel dimensions.
    t2 : xarray.DataArray
        Transverse relaxation time in ms, with coordinates compatible with s0.
        Invalid fits may contain NaN and produce NaN reconstructed signals.
    dynamic_dim : str, optional
        Dimension name for an unlabelled echo array; default echo_idx.

    Returns
    -------
    xarray.DataArray
        Float64 predicted magnitudes in signal units, with voxel dimensions
        followed by the echo dimension. Inputs, order and coordinates are kept.
        Calculation converts T2 ms to seconds centrally, eagerly, without cache.

    Raises
    ------
    ValueError
        Echo times are not a finite nonnegative one-dimensional array.

    Examples
    --------
    >>> prediction = monoexponential_t2_model(times_s, result.s0, result.t2)  # doctest: +SKIP
    """
    times = np.asarray(echo_times_s, dtype=float)
    if times.ndim != 1 or not np.all(np.isfinite(times)) or np.any(times < 0):
        raise ValueError(
            "T2 reconstruction requires finite nonnegative echo times in seconds."
        )
    axis = (
        echo_times_s
        if isinstance(echo_times_s, xr.DataArray)
        else xr.DataArray(times, dims=[dynamic_dim], coords={dynamic_dim: times})
    )
    return s0.astype(float) * np.exp(
        -axis / (t2.astype(float) / _MILLISECONDS_PER_SECOND)
    )


def get_t2_params_info() -> dict[str, object]:
    """Describe the options, results and equation of the T2 model.

    Returns
    -------
    dict
        ``required_fit_params`` and ``optional_fit_params`` map option names
        to descriptions with units, ``output_parameters`` maps result
        variables to descriptions with units, and ``model_equation`` is
        :data:`MODEL_EQUATION` (echo time in s, T2 in ms). A new dictionary
        is returned on every call; no data are read.

    Examples
    --------
    >>> get_t2_params_info()["model_equation"]
    's0 * exp(-echo_time_s / (t2 / 1000))'
    """
    return {
        "required_fit_params": {},
        "optional_fit_params": {
            "signal_threshold": "Include magnitudes strictly above this value in signal units (default 0: only zeros are left out).",
            "maximum_t2_ms": "Upper T2 bound in ms (default 5000 ms).",
            "minimum_t2_ms": (
                "Lower T2 bound in ms (default none: T2 > 0; golden_section: "
                "first positive echo time)."
            ),
            "solver": "'least_squares' (default) or the faster 'golden_section'.",
            "dynamic_dim": "Echo coordinate in seconds (default echo_idx).",
        },
        "output_parameters": {
            "t2": "T2 in ms, bounded above at maximum_t2_ms (default 5000 ms)",
            "s0": "initial magnitude in signal units",
            "rss_t2": "unweighted signal RSS",
        },
        "model_equation": MODEL_EQUATION,
    }
