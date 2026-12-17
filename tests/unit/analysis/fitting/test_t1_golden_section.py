"""Golden-section T1 solver for inversion recovery.

Synthetic curves ``A * (1 - 2*exp(-TI/T1)) + B`` at seven inversion times
from 80 to 3000 ms. The solver searches the decay rate 1/T1 in 1/ms with the
default absolute tolerance of 1e-6 1/ms, so recovered rates are compared to
the truth with ``atol=1e-6`` (0.1 % of T1 at 1 s). The grid-search reference
uses a 5 ms trial grid, so both solvers agree within one grid step.
"""

import numpy as np
import pytest
import xarray as xr

from hypermri.analysis.fitting.golden_section import (
    fit_exponential_decay_with_offset,
)
from hypermri.analysis.quantitative import T1FitOptions, fit_t1

INVERSION_TIMES_MS = np.array([80.0, 180.0, 350.0, 650.0, 1100.0, 1800.0, 3000.0])
TRUE_T1_MS = np.array([300.0, 900.0, 1500.0, 2500.0])
T1_GRID_S = tuple(np.arange(0.1, 4.0, 0.005))
RATE_TOLERANCE_PER_MS = 1e-6


def _recovery(t1_ms, a=1000.0, b=0.0, times_ms=INVERSION_TIMES_MS):
    t1_ms = np.asarray(t1_ms, dtype=float)[..., None]
    return a * (1 - 2 * np.exp(-times_ms / t1_ms)) + b


def _inversions(values, times_ms=INVERSION_TIMES_MS):
    return xr.DataArray(
        np.atleast_2d(values),
        dims=("x", "inversion_idx"),
        coords={"inversion_idx": ("inversion_idx", times_ms, {"unit": "ms"})},
    )


def _golden(data, **options):
    options.setdefault("t1_values_s", T1_GRID_S)
    return fit_t1(data, T1FitOptions(solver="golden_section", **options))


@pytest.mark.parametrize("phase", [None, 0.7])
def test_recovers_t1_a_and_b_in_any_dimension_order(phase):
    signal = _recovery(TRUE_T1_MS, a=1000.0, b=50.0)
    a, b = 1000.0, 50.0
    if phase is not None:
        signal = signal * np.exp(1j * phase)
        a, b = a * np.exp(1j * phase), b * np.exp(1j * phase)
    data = _inversions(signal)
    before = data.copy(deep=True)
    for result in (_golden(data), _golden(data.transpose("inversion_idx", "x"))):
        assert result.t1.dims == ("x",)
        np.testing.assert_allclose(
            1 / result.t1, 1 / TRUE_T1_MS, rtol=0, atol=RATE_TOLERANCE_PER_MS
        )
        # A and B follow from the rate in closed form; a rate error at the
        # search tolerance moves them by well under 1 % of A.
        np.testing.assert_allclose(result.A, a, rtol=1e-2)
        np.testing.assert_allclose(result.B, b, atol=10.0)
        assert np.iscomplexobj(result.A) == (phase is not None)
        np.testing.assert_allclose(result.rss_t1, 0.0, atol=1e-2)
        assert result.attrs["model"] == "t1"
        assert result.attrs["fit_prepared_options"]["solver"] == "golden_section"
    xr.testing.assert_identical(data, before)


def test_agrees_with_grid_search_with_baseline_within_one_grid_step():
    rng = np.random.default_rng(0)
    t1_ms = rng.uniform(300.0, 2500.0, 20)
    signal = _recovery(t1_ms, b=30.0) + rng.normal(0.0, 5.0, (20, 7))
    data = _inversions(signal)
    grid = fit_t1(data, T1FitOptions(t1_values_s=T1_GRID_S, fit_baseline=True))
    golden = _golden(data)
    np.testing.assert_allclose(golden.t1, grid.t1, rtol=0, atol=5.0)
    # Both minimize the same squared residuals. Golden section is not limited
    # to the grid but stops within its rate tolerance, which can leave its
    # RSS a little above a grid point that happens to lie closer.
    assert np.all(golden.rss_t1.values <= grid.rss_t1.values * (1 + 1e-3))
    assert golden.rss_t1.sum() < grid.rss_t1.sum()


def test_t1_stays_within_the_trial_range():
    data = _inversions(_recovery([60.0, 9000.0]))
    result = _golden(data, t1_values_s=(0.1, 3.0))
    np.testing.assert_allclose(result.t1, [100.0, 3000.0], rtol=1e-3)


def test_voxel_with_fewer_than_three_samples_above_threshold_is_nan():
    # |signal| drops below the threshold near the zero crossing at TI ~ 0.69 T1.
    data = _inversions(np.vstack([_recovery(900.0), [5.0] * 5 + [900.0, 950.0]]))
    result = _golden(data, signal_threshold=100.0)
    assert np.isfinite(result.t1[0])
    for name in ("t1", "A", "B", "rss_t1"):
        assert np.isnan(result[name][1])


def test_inversion_times_per_slice_are_rejected():
    times_ms = INVERSION_TIMES_MS[None, :] + np.array([0.0, 150.0])[:, None]
    data = xr.DataArray(
        _recovery(900.0, times_ms=times_ms)[None],
        dims=("x", "slice_idx", "inversion_idx"),
        coords={
            "inversion_idx": (("slice_idx", "inversion_idx"), times_ms, {"unit": "ms"})
        },
    )
    with pytest.raises(ValueError, match="grid_search"):
        _golden(data)


@pytest.mark.parametrize("phase", [None, -1.2])
def test_exponential_with_offset_recovers_all_parameters(phase):
    x = np.linspace(0.0, 5.0, 12)
    decay = np.array([0.3, 1.0, 2.5])
    scale, offset = -4.0, 3.0
    if phase is not None:
        scale, offset = scale * np.exp(1j * phase), offset * np.exp(1j * phase)
    y = offset + scale * np.exp(-decay[:, None] * x)
    fitted_decay, fitted_scale, fitted_offset, sse = fit_exponential_decay_with_offset(
        x, y, bounds=(0.01, 10.0), tol=1e-9
    )
    np.testing.assert_allclose(fitted_decay, decay, rtol=1e-7)
    np.testing.assert_allclose(fitted_scale, scale, rtol=1e-6)
    np.testing.assert_allclose(fitted_offset, offset, rtol=1e-6)
    np.testing.assert_allclose(sse, 0.0, atol=1e-10)
    assert fitted_decay.shape == sse.shape == (3,)


def test_exponential_with_offset_ignores_samples_of_zero_weight():
    x = np.linspace(0.0, 5.0, 12)
    y = 3.0 - 4.0 * np.exp(-x)
    corrupted = y.copy()
    corrupted[4] = 1e3
    weights = np.ones_like(x)
    weights[4] = 0.0
    decay, scale, offset, _ = fit_exponential_decay_with_offset(
        x, corrupted, bounds=(0.01, 10.0), tol=1e-9, weights=weights
    )
    np.testing.assert_allclose([decay, scale, offset], [1.0, -4.0, 3.0], rtol=1e-6)


def test_unknown_solver_is_rejected():
    with pytest.raises(ValueError, match="T1 solver must be one of"):
        fit_t1(_inversions(_recovery(900.0)), T1FitOptions(solver="newton"))


@pytest.mark.parametrize("t1_values_s", [(0.5,), (0.0, 1.0)])
def test_golden_section_needs_a_positive_trial_range(t1_values_s):
    with pytest.raises(ValueError, match="positive minimum below its maximum"):
        _golden(_inversions(_recovery(900.0)), t1_values_s=t1_values_s)
