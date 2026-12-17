"""Golden-section T2 solver compared with bounded least squares.

Synthetic decays at TE = 10..160 ms. The search resolves 1/T2 to 1e-6 1/s;
rtol=1e-3 against the default solver also covers its own stopping tolerance.
"""

import numpy as np
import pytest
import xarray as xr

from hypermri.analysis.quantitative import T2FitOptions, fit_t2

TIMES_S = np.arange(1, 17) * 0.01


def _echoes(values, times_s=TIMES_S):
    return xr.DataArray(
        np.atleast_2d(values),
        dims=("x", "echo_idx"),
        coords={"echo_idx": ("echo_idx", times_s, {"unit": "s"})},
    )


def _golden(data, **options):
    return fit_t2(data, T2FitOptions(solver="golden_section", **options))


def test_matches_least_squares_with_noise_in_any_dimension_order():
    rng = np.random.default_rng(0)
    t2_s = rng.uniform(0.02, 0.2, (20, 1))
    signal = 1000 * np.exp(-TIMES_S / t2_s) + rng.normal(0, 5, (20, 16))
    data = _echoes(np.abs(signal))
    before = data.copy(deep=True)
    expected = fit_t2(data, T2FitOptions())
    for result in (_golden(data), _golden(data.transpose("echo_idx", "x"))):
        for name in ("t2", "s0", "rss_t2"):
            assert result[name].dims == expected[name].dims
            np.testing.assert_allclose(result[name], expected[name], rtol=1e-3)
        assert result.t2.attrs["unit"] == "ms"
        assert result.attrs["fit_prepared_options"]["solver"] == "golden_section"
    xr.testing.assert_identical(data, before)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_echo_is_left_out(bad):
    signal = 100 * np.exp(-TIMES_S / 0.05)
    signal[3] = bad
    result = _golden(_echoes(signal))
    np.testing.assert_allclose(result.t2, 50.0, rtol=1e-4)
    np.testing.assert_allclose(result.s0, 100.0, rtol=1e-4)


def test_voxel_without_enough_echoes_is_nan():
    result = _golden(_echoes(100 * np.exp(-TIMES_S / 0.05)), signal_threshold=80.0)
    for name in ("t2", "s0", "rss_t2"):
        assert np.isnan(result[name]).all()


@pytest.mark.parametrize("solver", ["least_squares", "golden_section"])
def test_two_echoes_are_enough_and_fitted_exactly(solver):
    # Two parameters through two points: the decay is determined, RSS is 0.
    times = np.array([0.01, 0.03])
    data = _echoes(100 * np.exp(-times / 0.05), times)
    result = fit_t2(data, T2FitOptions(solver=solver, minimum_t2_ms=5.0))
    np.testing.assert_allclose(result.t2, 50.0, rtol=1e-4)
    np.testing.assert_allclose(result.s0, 100.0, rtol=1e-4)
    np.testing.assert_allclose(result.rss_t2, 0.0, atol=1e-6)


def test_voxel_without_two_distinct_echo_times_is_nan():
    times = np.array([0.01, 0.01, 0.01, 0.05])
    data = _echoes([10.0, 10.0, 10.0, 1.0], times)
    assert np.isnan(_golden(data, signal_threshold=5.0).t2).all()


def test_lower_bound_is_the_first_echo_time_unless_set():
    data = _echoes(100 * np.exp(-TIMES_S / 0.005))
    bounded = _golden(data)
    np.testing.assert_allclose(bounded.t2, 10.0, rtol=1e-3)
    assert bounded.attrs["minimum_t2_s"] == pytest.approx(0.01)
    free = _golden(data, minimum_t2_ms=2.0, signal_threshold=0.0)
    np.testing.assert_allclose(free.t2, 5.0, rtol=1e-3)


def test_upper_bound_limits_the_fit():
    result = _golden(_echoes(100 * np.exp(-TIMES_S / 0.5)), maximum_t2_ms=100.0)
    np.testing.assert_allclose(result.t2, 100.0, rtol=1e-3)


@pytest.mark.parametrize("maximum_t2_ms", [8.0, 10.0])
def test_maximum_not_above_the_first_echo_is_rejected(maximum_t2_ms):
    data = _echoes(100 * np.exp(-TIMES_S / 0.05))
    with pytest.raises(ValueError, match="first echo time"):
        _golden(data, maximum_t2_ms=maximum_t2_ms)


def test_unknown_solver_is_rejected():
    data = _echoes(100 * np.exp(-TIMES_S / 0.05))
    with pytest.raises(ValueError, match="solver must be one of"):
        fit_t2(data, T2FitOptions(solver="newton"))
