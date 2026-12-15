"""Mono-exponential ADC fitting model.

The fit is a log-linear regression ``ln|S| = ln(s0) - b * adc`` of the
magnitude samples above the signal threshold. Without ADC bounds it is an
ordinary least-squares fit and a negative ADC is reported as NaN. With a
lower or upper ADC bound (``minimum_adc_mm2_per_s``,
``maximum_adc_mm2_per_s``) the same regression is solved with the ADC
bounded (:func:`scipy.optimize.lsq_linear`); a missing lower bound is then
0 and a missing upper bound infinite, so the ADC is never negative and a
voxel at a bound reports the bound.
"""

from __future__ import annotations

from numbers import Real

import numpy as np
import xarray as xr
from scipy.optimize import lsq_linear

from hypermri.analysis.fitting.execution import copy_execution_params

MODEL_ID = "adc"
RESULT_MODEL_NAME = "monoexponential_adc"
MODEL_EQUATION = "s0 * exp(-b * adc)"
OUTPUT_PARAM_NAMES = ["adc", "s0", "rss_adc"]
# Samples are kept strictly above it, so 0 leaves out only exact zeros (log(0)).
_DEFAULT_SIGNAL_THRESHOLD = 0.0
_MINIMUM_VALID_SAMPLES = 2


def get_adc_params_info() -> dict[str, object]:
    """Return the public parameter-info entry for the ADC model."""
    return {
        "required_fit_params": {
            "b_values": "Array of b-values (e.g., in s/mm^2) corresponding to the diffusion weighting",
        },
        "optional_fit_params": {
            "signal_threshold": "Include magnitudes strictly above this value (signal units). Default: 0, only zeros are left out (log(0))",
            "minimum_adc_mm2_per_s": "Lower ADC bound in mm^2/s; selects the bounded regression. Default: none",
            "maximum_adc_mm2_per_s": "Upper ADC bound in mm^2/s; selects the bounded regression. Default: none",
            "use_multiprocessing": "Enable parallel processing. Default: True",
            "number_of_cpu_cores": "Number of CPU cores for parallel processing (-1 uses all). Default: -1",
        },
        "output_parameters": {
            "adc": "Apparent diffusion coefficient (typically in mm^2/s)",
            "s0": "Signal at b=0 (baseline signal intensity)",
            "rss_adc": "Residual sum of squares for the fit (in log-space)",
        },
        "model_equation": MODEL_EQUATION,
    }


def prepare_adc_fit_params_dataset(
    data: xr.DataArray,
    fit_params: dict | None = None,
    return_params_info: bool = False,
    *,
    base_attrs: dict[str, object] | None = None,
) -> xr.Dataset | None:
    """Prepare the public quantitative fit-params dataset for ADC fitting."""
    if return_params_info:
        return None
    fit_params = fit_params or {}
    attrs = dict(base_attrs or {})
    dynamic_dim = fit_params.get("dynamic_dim", "bvalue_idx")
    attrs.update(
        {
            # fit_type duplicates model_id and is to be replaced by it.
            "fit_type": MODEL_ID,
            "model_id": MODEL_ID,
            "model_name": RESULT_MODEL_NAME,
            "dynamic_dim": dynamic_dim,
            "signal_threshold": fit_params.get(
                "signal_threshold", _DEFAULT_SIGNAL_THRESHOLD
            ),
            "b_values": fit_params.get("b_values", data.coords.get(dynamic_dim, None)),
        }
    )
    bounds = adc_bounds(fit_params)
    if bounds is not None:
        attrs["minimum_adc_mm2_per_s"], attrs["maximum_adc_mm2_per_s"] = bounds
    copy_execution_params(fit_params, attrs)
    return xr.Dataset(attrs=attrs)


def adc_bounds(fit_params: dict) -> tuple[float, float] | None:
    """Return the ADC bounds of supplied or prepared settings after checking them.

    Parameters
    ----------
    fit_params : dict
        Settings; ``minimum_adc_mm2_per_s`` and ``maximum_adc_mm2_per_s`` are
        read, None or missing meaning no bound. Not modified.

    Returns
    -------
    tuple of float or None
        ``(lower, upper)`` in mm²/s, with 0 for a missing lower and infinity
        for a missing upper bound; None when neither bound is given, which
        keeps the unbounded regression.

    Raises
    ------
    ValueError
        If a bound is not a number, the lower bound is negative or not
        finite, or the lower bound is not below the upper bound.
    """
    lower = fit_params.get("minimum_adc_mm2_per_s")
    upper = fit_params.get("maximum_adc_mm2_per_s")
    if lower is None and upper is None:
        return None
    for name, value in (
        ("minimum_adc_mm2_per_s", lower),
        ("maximum_adc_mm2_per_s", upper),
    ):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, Real)
        ):
            raise ValueError(f"ADC {name} must be a number in mm²/s; got {value!r}.")
    lower = 0.0 if lower is None else float(lower)
    upper = np.inf if upper is None else float(upper)
    if not (np.isfinite(lower) and lower >= 0):
        raise ValueError(
            f"ADC minimum_adc_mm2_per_s must be finite and not negative; got {lower!r}."
        )
    if not upper > lower:
        raise ValueError(
            "ADC maximum_adc_mm2_per_s must be larger than minimum_adc_mm2_per_s; "
            f"got {lower!r} and {upper!r} mm²/s."
        )
    return lower, upper


def fit_adc_monoexponential_helper(
    signal: np.ndarray = None,
    b_values: np.ndarray = None,
    signal_threshold: float = _DEFAULT_SIGNAL_THRESHOLD,
    fit_params: dict | None = None,
):
    """Fit ADC using a mono-exponential model via log-linear regression.

    ADC bounds in ``fit_params`` select the bounded regression, see the
    module docstring and :func:`adc_bounds`.
    """
    fit_params = fit_params or {}
    bounds = adc_bounds(fit_params)
    b_values = fit_params.get("b_values", b_values)
    signal_threshold = fit_params.get("signal_threshold", signal_threshold)
    signal = fit_params.get("signal", signal)

    magnitude_signal = np.abs(signal)
    valid_indices = (magnitude_signal > signal_threshold) & (b_values >= 0)

    if np.sum(valid_indices) < _MINIMUM_VALID_SAMPLES:
        return {"adc": np.nan, "s0": np.nan, "rss_adc": np.nan}

    b_values_filt = b_values[valid_indices]
    log_signal_filt = np.log(magnitude_signal[valid_indices])
    design = np.vstack(
        [np.ones_like(b_values_filt, dtype=float), -b_values_filt.astype(float)]
    ).T

    try:
        if bounds is not None:
            if np.linalg.matrix_rank(design) < 2:
                return {"adc": np.nan, "s0": np.nan, "rss_adc": np.nan}
            coeffs = lsq_linear(
                design,
                log_signal_filt,
                bounds=([-np.inf, bounds[0]], [np.inf, bounds[1]]),
                method="bvls",
            ).x
            predicted = design @ coeffs
            rss = np.sum((log_signal_filt - predicted) ** 2)
            return {"adc": coeffs[1], "s0": np.exp(coeffs[0]), "rss_adc": rss}

        coeffs, _, rank, _ = np.linalg.lstsq(design, log_signal_filt, rcond=None)

        if rank < 2:
            return {"adc": np.nan, "s0": np.nan, "rss_adc": np.nan}

        log_s0 = coeffs[0]
        adc_val = coeffs[1]
        s0_val = np.exp(log_s0)
        predicted_log_signals = design @ coeffs
        rss = np.sum((log_signal_filt - predicted_log_signals) ** 2)

        if adc_val < 0:
            adc_val = np.nan

        return {"adc": adc_val, "s0": s0_val, "rss_adc": rss}

    except (np.linalg.LinAlgError, ValueError):
        return {"adc": np.nan, "s0": np.nan, "rss_adc": np.nan}


def monoexponential_adc_model(
    b_values: np.ndarray,
    s0: xr.DataArray,
    adc: xr.DataArray,
    db_mode: bool = False,
) -> xr.DataArray:
    """Reconstruct the signal for the mono-exponential ADC model."""
    if db_mode:
        print("Calculating mono-exponential ADC model:")
        print(f"  - b_values: {b_values}")
        print(f"  - s0: {s0}")
        print(f"  - adc: {adc}")

    b_da = xr.DataArray(b_values, dims=["bvalue_idx"], coords={"bvalue_idx": b_values})
    if db_mode:
        print(f"  - b_da: {b_da}")
    return s0 * np.exp(-b_da * adc)
