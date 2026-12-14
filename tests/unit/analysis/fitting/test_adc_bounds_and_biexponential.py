"""Bounded ADC, the biexponential ADC, the lower T2 bound and the T1 threshold.

All signals are invented and noise-free. Recovered parameters use rtol=1e-6
(the fits converge to rounding on exact model data); values pinned at a bound
use rtol=1e-9. Unchanged default behaviour is compared with rtol=1e-12.
"""

import numpy as np
import pytest
import xarray as xr

from hypermri.analysis.fitting.execution import ExecutionConfig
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

SERIAL = ExecutionConfig(use_multiprocessing=False)
B_VALUES = np.array([0, 10, 20, 50, 100, 200, 400, 600, 800, 1000.0])


def _b_signal(signal):
    return xr.DataArray(
        np.stack([signal, 2 * signal]),
        dims=("x", "bvalue_idx"),
        coords={"bvalue_idx": B_VALUES},
    )


def _biexp(slow=1e-3, fast=2e-2, fraction=0.3, s0=100.0):
    return s0 * (
        fraction * np.exp(-B_VALUES * fast) + (1 - fraction) * np.exp(-B_VALUES * slow)
    )


def test_biexponential_fit_recovers_both_components():
    result = fit_adc_biexponential(
        _b_signal(_biexp()), ADCBiexponentialFitOptions(execution=SERIAL)
    )
    np.testing.assert_allclose(result["adc_slow"], 1e-3, rtol=1e-6)
    np.testing.assert_allclose(result["adc_fast"], 2e-2, rtol=1e-6)
    np.testing.assert_allclose(result["f_fast"], 0.3, rtol=1e-6)
    np.testing.assert_allclose(result["s0"], [100.0, 200.0], rtol=1e-6)
    assert result.attrs["model_name"] == "biexponential_adc"
    options = result.attrs["fit_prepared_options"]
    assert options["adc_slow_bounds_mm2_per_s"] == [0.0, 3e-3]
    assert options["adc_fast_bounds_mm2_per_s"] == [3e-3, 0.2]


def test_biexponential_ranges_bound_the_fit_and_are_validated():
    options = ADCBiexponentialFitOptions(
        adc_slow_bounds_mm2_per_s=(0.0, 5e-4), execution=SERIAL
    )
    result = fit_adc_biexponential(_b_signal(_biexp()), options)
    np.testing.assert_allclose(result["adc_slow"], 5e-4, rtol=1e-9)
    with pytest.raises(ValueError, match="adc_slow_bounds_mm2_per_s"):
        fit_adc_biexponential(
            _b_signal(_biexp()), {"adc_slow_bounds_mm2_per_s": (2e-3, 1e-3)}
        )
    with pytest.raises(ValueError):
        fit_adc_biexponential(_b_signal(_biexp()), {"unknown": 1})


def test_biexponential_fit_needs_four_b_values():
    data = _b_signal(_biexp()).isel(bvalue_idx=[0, 4, 9])
    with pytest.raises(ValueError, match="4"):
        fit_adc_biexponential(data)


def test_adc_without_bounds_is_unchanged_and_bounds_clip_the_adc():
    data = _b_signal(100 * np.exp(-B_VALUES * 2e-3))
    default = fit_adc(data, ADCFitOptions(execution=SERIAL))
    assert "maximum_adc_mm2_per_s" not in default.attrs["fit_prepared_options"]
    np.testing.assert_allclose(default["adc"], 2e-3, rtol=1e-12)
    inside = fit_adc(data, ADCFitOptions(maximum_adc_mm2_per_s=5e-3, execution=SERIAL))
    np.testing.assert_allclose(inside["adc"], 2e-3, rtol=1e-6)
    clipped = fit_adc(data, ADCFitOptions(maximum_adc_mm2_per_s=1e-3, execution=SERIAL))
    np.testing.assert_allclose(clipped["adc"], 1e-3, rtol=1e-9)
    options = clipped.attrs["fit_prepared_options"]
    assert options["minimum_adc_mm2_per_s"] == 0.0
    assert options["maximum_adc_mm2_per_s"] == 1e-3


def test_bounded_adc_reports_zero_for_a_rising_signal():
    data = _b_signal(100 * np.exp(B_VALUES * 1e-4))
    unbounded = fit_adc(data, ADCFitOptions(execution=SERIAL))
    assert np.all(np.isnan(unbounded["adc"]))
    bounded = fit_adc(data, ADCFitOptions(minimum_adc_mm2_per_s=0, execution=SERIAL))
    np.testing.assert_allclose(bounded["adc"], 0.0, atol=1e-15)


@pytest.mark.parametrize(
    "options",
    [
        {"minimum_adc_mm2_per_s": -1e-3},
        {"minimum_adc_mm2_per_s": 2e-3, "maximum_adc_mm2_per_s": 1e-3},
        {"maximum_adc_mm2_per_s": "high"},
    ],
)
def test_invalid_adc_bounds_are_rejected(options):
    with pytest.raises((TypeError, ValueError), match="adc"):
        fit_adc(_b_signal(_biexp()), options)


def _echo_signal(t2_ms):
    echo_s = np.array([0.01, 0.02, 0.04, 0.08])
    return xr.DataArray(
        np.stack([np.exp(-echo_s / (t2_ms / 1000))] * 2),
        dims=("x", "echo_idx"),
        coords={"echo_idx": ("echo_idx", echo_s, {"unit": "s"})},
    )


def test_minimum_t2_bounds_the_fit_and_is_recorded():
    data = _echo_signal(20.0)
    default = fit_t2(data, T2FitOptions(execution=SERIAL))
    np.testing.assert_allclose(default["t2"], 20.0, rtol=1e-6)
    assert "minimum_t2_s" not in default.attrs
    bounded = fit_t2(data, T2FitOptions(minimum_t2_ms=50.0, execution=SERIAL))
    np.testing.assert_allclose(bounded["t2"], 50.0, rtol=1e-9)
    assert bounded.attrs["minimum_t2_s"] == pytest.approx(0.05)
    with pytest.raises(ValueError, match="minimum_t2_ms"):
        fit_t2(data, {"minimum_t2_ms": 6000.0})


def _inversion_signal():
    inversion_ms = np.array([50.0, 200.0, 485.0, 600.0, 1500.0, 3000.0])
    signal = 1 - 2 * np.exp(-inversion_ms / 700.0)
    return xr.DataArray(
        np.stack([signal, 2 * signal]),
        dims=("x", "inversion_idx"),
        coords={"inversion_idx": inversion_ms},
    )


def test_t1_signal_threshold_leaves_out_small_samples():
    data = _inversion_signal()
    grid = tuple(np.arange(0.5, 0.9, 0.001))
    default = fit_t1(data, T1FitOptions(t1_values_s=grid, execution=SERIAL))
    assert "signal_threshold" not in default.attrs["fit_prepared_options"]
    # Corrupt the sample next to the null; the threshold leaves it out.
    corrupted = data.copy()
    corrupted[:, 2] = 0.01
    biased = fit_t1(corrupted, T1FitOptions(t1_values_s=grid, execution=SERIAL))
    assert np.all(np.abs(biased["t1"] - 700.0) > 1.0)
    result = fit_t1(
        corrupted,
        T1FitOptions(t1_values_s=grid, signal_threshold=0.05, execution=SERIAL),
    )
    np.testing.assert_allclose(result["t1"], 700.0, rtol=1e-6)
    np.testing.assert_allclose(result["A"], [1.0, 2.0], rtol=1e-6)
    empty = fit_t1(
        data, T1FitOptions(t1_values_s=grid, signal_threshold=10.0, execution=SERIAL)
    )
    assert np.all(np.isnan(empty["t1"]))
    with pytest.raises(ValueError, match="T1 signal_threshold"):
        fit_t1(data, {"t1_values_s": grid, "signal_threshold": -1.0})


@pytest.mark.parametrize("kind", ["adc", "adc_biexp", "t2"])
def test_default_threshold_keeps_small_signals_and_leaves_out_zeros(kind):
    # Signal units are arbitrary: magnitudes far below 1 are ordinary data.
    if kind == "t2":
        times = np.array([0.01, 0.02, 0.04, 0.08, 0.16])
        curve, coord = np.exp(-times / 0.08), ("echo_idx", times, {"unit": "s"})
        fit, options, name, expected = fit_t2, T2FitOptions, "t2", 80.0
    elif kind == "adc":
        curve, coord = np.exp(-B_VALUES * 1e-3), ("bvalue_idx", B_VALUES)
        fit, options, name, expected = fit_adc, ADCFitOptions, "adc", 1e-3
    else:
        curve, coord = _biexp(s0=1.0), ("bvalue_idx", B_VALUES)
        fit, options = fit_adc_biexponential, ADCBiexponentialFitOptions
        name, expected = "adc_slow", 1e-3
    dim = coord[0]
    small = 1e-7 * curve
    with_zero = small.copy()
    with_zero[-1] = 0.0
    data = xr.DataArray(
        np.stack([small, with_zero, np.zeros_like(small)]),
        dims=("x", dim),
        coords={dim: coord},
    )
    result = fit(data, options(execution=SERIAL))
    np.testing.assert_allclose(result[name][:2], expected, rtol=1e-6)
    assert np.isnan(result[name][2])
    # The former default can still be set and leaves out every sample here.
    former = fit(data, options(signal_threshold=1e-5, execution=SERIAL))
    assert np.isnan(former[name]).all()
