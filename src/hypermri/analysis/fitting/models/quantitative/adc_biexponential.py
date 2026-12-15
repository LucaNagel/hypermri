"""Biexponential ADC model: a fast and a slow diffusion component.

The magnitude signal over the b-value ``b`` (s/mm²) is

    S(b) = s0 * (f_fast * exp(-b * adc_fast) + (1 - f_fast) * exp(-b * adc_slow))

with ``adc_slow`` and ``adc_fast`` in mm²/s and the dimensionless fraction
``f_fast`` of the fast component, for example perfusion in an IVIM
measurement. Each ADC is bounded by a range in mm²/s, ``f_fast`` lies in
[0, 1] and ``s0`` is not negative. With non-overlapping ranges (the
defaults) the fast component always diffuses faster.

The fit is an unweighted nonlinear least-squares fit in magnitude signal
space (:func:`scipy.optimize.least_squares`) of the samples whose magnitude
lies above the signal threshold; at least four valid samples with four
distinct b-values are needed. A grid of ADC pairs within the ranges, each
with non-negative component amplitudes, gives the start values. Signal is
normalized by its largest sample only for conditioning; the RSS is in
squared signal units. The fit is deterministic. No uncertainty is
calculated.
"""

from __future__ import annotations

from numbers import Real

import numpy as np
import xarray as xr
from scipy.optimize import least_squares, nnls

from hypermri.analysis.fitting.execution import copy_execution_params

MODEL_ID = "adc_biexp"
RESULT_MODEL_NAME = "biexponential_adc"
MODEL_EQUATION = (
    "s0 * (f_fast * exp(-b * adc_fast) + (1 - f_fast) * exp(-b * adc_slow))"
)
OUTPUT_PARAM_NAMES = ["adc_slow", "adc_fast", "f_fast", "s0", "rss_adc_biexp"]

#: Default range of the slow ADC in mm²/s (tissue diffusion).
DEFAULT_ADC_SLOW_BOUNDS_MM2_PER_S = (0.0, 3e-3)
#: Default range of the fast ADC in mm²/s (pseudo-diffusion, perfusion).
DEFAULT_ADC_FAST_BOUNDS_MM2_PER_S = (3e-3, 0.2)
# Samples are kept strictly above it, so 0 leaves out only exact zeros.
_DEFAULT_SIGNAL_THRESHOLD = 0.0
_MINIMUM_VALID_SAMPLES = 4
# Start-value grid points per ADC range.
_GRID_POINTS = 8
_ALLOWED_OPTIONS = {
    "adc_slow_bounds_mm2_per_s",
    "adc_fast_bounds_mm2_per_s",
    "signal_threshold",
    "dynamic_dim",
    "use_multiprocessing",
    "number_of_cpu_cores",
    "fit_type",
    "model_id",
    "model_name",
}


def get_adc_biexp_params_info() -> dict[str, object]:
    """Describe the options, results and equation of the biexponential ADC model.

    Returns
    -------
    dict
        ``required_fit_params``, ``optional_fit_params`` and
        ``output_parameters`` map names to descriptions with units;
        ``model_equation`` is :data:`MODEL_EQUATION`. A new dictionary is
        returned on every call.
    """
    return {
        "required_fit_params": {},
        "optional_fit_params": {
            "adc_slow_bounds_mm2_per_s": "(lower, upper) slow ADC in mm^2/s. Default: (0, 0.003)",
            "adc_fast_bounds_mm2_per_s": "(lower, upper) fast ADC in mm^2/s. Default: (0.003, 0.2)",
            "signal_threshold": "Include magnitudes strictly above this value (signal units). Default: 0, only zeros are left out",
            "dynamic_dim": "b-value dimension with a coordinate in s/mm^2. Default: bvalue_idx",
        },
        "output_parameters": {
            "adc_slow": "slow ADC in mm^2/s",
            "adc_fast": "fast ADC in mm^2/s",
            "f_fast": "fraction of the fast component, 0 to 1",
            "s0": "signal at b = 0 in signal units",
            "rss_adc_biexp": "unweighted magnitude signal RSS",
        },
        "model_equation": MODEL_EQUATION,
    }


def _checked_bounds(params: dict, name: str, default: tuple[float, float]):
    value = params.get(name)
    if value is None:
        return default
    try:
        lower, upper = (float(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(
            f"Biexponential ADC {name} must be (lower, upper) in mm²/s; got {value!r}."
        ) from None
    if not (np.isfinite(lower) and np.isfinite(upper) and 0 <= lower < upper):
        raise ValueError(
            f"Biexponential ADC {name} must be finite with 0 <= lower < upper "
            f"(mm²/s); got {value!r}."
        )
    return lower, upper


def adc_biexp_bounds(params: dict) -> dict[str, tuple[float, float]]:
    """Return the checked ADC ranges of supplied or prepared settings.

    Parameters
    ----------
    params : dict
        Settings; ``adc_slow_bounds_mm2_per_s`` and
        ``adc_fast_bounds_mm2_per_s`` are read, missing or None meaning the
        defaults. Not modified.

    Returns
    -------
    dict
        ``{"adc_slow": (lower, upper), "adc_fast": (lower, upper)}`` in mm²/s.

    Raises
    ------
    ValueError
        If a range is not two finite numbers with ``0 <= lower < upper``.
    """
    return {
        "adc_slow": _checked_bounds(
            params, "adc_slow_bounds_mm2_per_s", DEFAULT_ADC_SLOW_BOUNDS_MM2_PER_S
        ),
        "adc_fast": _checked_bounds(
            params, "adc_fast_bounds_mm2_per_s", DEFAULT_ADC_FAST_BOUNDS_MM2_PER_S
        ),
    }


def prepare_adc_biexp_fit_params_dataset(
    data: xr.DataArray,
    fit_params: dict | xr.Dataset | None = None,
    return_params_info: bool = False,
) -> xr.Dataset | None:
    """Check the settings of a biexponential ADC fit and prepare them.

    Parameters
    ----------
    data : xarray.DataArray
        Signal with the b-value dimension (``dynamic_dim``, default
        ``bvalue_idx``) and its coordinate in s/mm². Not modified.
    fit_params : dict or xarray.Dataset or None, optional
        ADC ranges, signal threshold, ``dynamic_dim`` and worker settings,
        or prepared attributes. Unknown settings fail.
    return_params_info : bool, optional
        Return None after checking instead of preparing a Dataset.

    Returns
    -------
    xarray.Dataset or None
        Attributes with model identifiers and the effective settings, both
        ranges included. No samples are read.

    Raises
    ------
    ValueError
        Unknown or invalid settings, a missing b-value coordinate or fewer
        than four distinct b-values.
    """
    params = dict(
        fit_params.attrs if isinstance(fit_params, xr.Dataset) else fit_params or {}
    )
    unknown = set(params) - _ALLOWED_OPTIONS
    if unknown:
        raise ValueError(f"Unknown biexponential ADC fit options: {sorted(unknown)}.")
    bounds = adc_biexp_bounds(params)
    threshold = params.get("signal_threshold", _DEFAULT_SIGNAL_THRESHOLD)
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not np.isfinite(threshold)
        or threshold < 0
    ):
        raise ValueError(
            "Biexponential ADC signal_threshold must be finite and not negative."
        )
    dim = params.get("dynamic_dim", "bvalue_idx")
    if dim not in data.dims or dim not in data.coords:
        raise ValueError(
            f"Biexponential ADC fit needs the dimension {dim!r} with its b-values "
            "in s/mm² as coordinate."
        )
    b_values = np.asarray(data.coords[dim].values, dtype=float)
    if np.unique(b_values[np.isfinite(b_values)]).size < _MINIMUM_VALID_SAMPLES:
        raise ValueError(
            f"Biexponential ADC fit needs at least {_MINIMUM_VALID_SAMPLES} distinct "
            f"b-values along {dim!r}."
        )
    if return_params_info:
        return None
    attrs = {
        # fit_type duplicates model_id and is to be replaced by it.
        "fit_type": MODEL_ID,
        "model_id": MODEL_ID,
        "model_name": RESULT_MODEL_NAME,
        "dynamic_dim": dim,
        "signal_threshold": float(threshold),
        "adc_slow_bounds_mm2_per_s": list(bounds["adc_slow"]),
        "adc_fast_bounds_mm2_per_s": list(bounds["adc_fast"]),
    }
    copy_execution_params(params, attrs)
    return xr.Dataset(attrs=attrs)


def _start_values(b, normalized, slow, fast):
    """Return [s0, f_fast, adc_fast, adc_slow] of the best grid point."""
    best, best_rss = None, np.inf
    for adc_slow in np.linspace(slow[0], slow[1], _GRID_POINTS):
        for adc_fast in np.linspace(fast[0], fast[1], _GRID_POINTS):
            design = np.column_stack((np.exp(-b * adc_fast), np.exp(-b * adc_slow)))
            amplitudes, rss = nnls(design, normalized)
            total = amplitudes.sum()
            if rss < best_rss and total > 0:
                best_rss = rss
                best = [total, amplitudes[0] / total, adc_fast, adc_slow]
    return best


def fit_adc_biexponential_voxel(
    signal: np.ndarray,
    b_values: np.ndarray,
    fit_params: dict,
) -> dict[str, float]:
    """Fit the biexponential ADC model to the magnitude signal of one voxel.

    Parameters
    ----------
    signal : numpy.ndarray
        Real or complex samples, shape ``(n_b,)``; the magnitude is fitted.
        Not modified.
    b_values : numpy.ndarray
        b-values in s/mm², shape ``(n_b,)``.
    fit_params : dict
        Prepared settings: ranges and ``signal_threshold``
        (:func:`prepare_adc_biexp_fit_params_dataset`).

    Returns
    -------
    dict
        Float ``adc_slow`` and ``adc_fast`` (mm²/s), ``f_fast``, ``s0`` (signal
        units) and ``rss_adc_biexp`` (squared signal units); all NaN when
        fewer than four valid samples remain or the solver fails.
    """
    bounds = adc_biexp_bounds(fit_params)
    slow, fast = bounds["adc_slow"], bounds["adc_fast"]
    threshold = fit_params.get("signal_threshold", _DEFAULT_SIGNAL_THRESHOLD)
    magnitude = np.abs(np.asarray(signal)).astype(np.float64)
    b = np.asarray(b_values, dtype=np.float64)
    valid = np.isfinite(magnitude) & np.isfinite(b) & (magnitude > threshold)
    failed = dict.fromkeys(OUTPUT_PARAM_NAMES, np.nan)
    b, values = b[valid], magnitude[valid]
    if np.unique(b).size < _MINIMUM_VALID_SAMPLES:
        return failed
    scale = np.max(values)
    normalized = values / scale
    start = _start_values(b, normalized, slow, fast)
    if start is None:
        return failed

    def residuals(params):
        s0, f_fast, adc_fast, adc_slow = params
        return (
            s0 * (f_fast * np.exp(-b * adc_fast) + (1 - f_fast) * np.exp(-b * adc_slow))
            - normalized
        )

    lower = [0.0, 0.0, fast[0], slow[0]]
    upper = [np.inf, 1.0, fast[1], slow[1]]
    start = np.clip(start, lower, upper)
    try:
        result = least_squares(
            residuals,
            start,
            bounds=(lower, upper),
            x_scale="jac",
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
            max_nfev=2000,
        )
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return failed
    if not result.success or not np.all(np.isfinite(result.x)):
        return failed
    s0, f_fast, adc_fast, adc_slow = (float(v) for v in result.x)
    return {
        "adc_slow": adc_slow,
        "adc_fast": adc_fast,
        "f_fast": f_fast,
        "s0": s0 * scale,
        "rss_adc_biexp": float(np.sum((result.fun * scale) ** 2)),
    }


def biexponential_adc_model(
    b_values: np.ndarray,
    s0: float | np.ndarray,
    adc_slow: float | np.ndarray,
    adc_fast: float | np.ndarray,
    f_fast: float | np.ndarray,
) -> np.ndarray:
    """Return the biexponential ADC signal at the given b-values.

    Parameters
    ----------
    b_values : numpy.ndarray
        b-values in s/mm².
    s0 : float or numpy.ndarray
        Signal at b = 0 in signal units.
    adc_slow, adc_fast : float or numpy.ndarray
        Slow and fast ADC in mm²/s.
    f_fast : float or numpy.ndarray
        Fraction of the fast component, 0 to 1.

    Returns
    -------
    numpy.ndarray
        Float64 signal of the model equation, broadcast over the inputs.
    """
    b = np.asarray(b_values, dtype=np.float64)
    return np.asarray(s0, dtype=np.float64) * (
        f_fast * np.exp(-b * np.asarray(adc_fast, dtype=np.float64))
        + (1 - f_fast) * np.exp(-b * np.asarray(adc_slow, dtype=np.float64))
    )


def attach_adc_biexp_metadata(result: xr.Dataset, data: xr.DataArray) -> None:
    """Add units of the biexponential ADC result variables in place.

    Parameters
    ----------
    result : xarray.Dataset
        Result of the voxel fits; its variable attributes are updated.
    data : xarray.DataArray
        Fitted signal; its ``unit`` attribute names the signal unit.
    """
    signal_unit = data.attrs.get("unit", data.attrs.get("units", "input signal units"))
    for name in ("adc_slow", "adc_fast"):
        result[name].attrs.update(unit="mm²/s", units="mm²/s")
    result["f_fast"].attrs["unit"] = "1"
    result["s0"].attrs["unit"] = signal_unit
    result["rss_adc_biexp"].attrs["unit"] = f"({signal_unit})^2"
    result.attrs["fit_uncertainty"] = "not calculated"
