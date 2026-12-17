"""Rephasing complex curves onto the real axis for the "Rephased" display.

Synthetic inversion-recovery curves with a sign crossing and decays without
one, each rotated by its own constant phase per voxel. Rephasing is exact up
to floating-point rounding, so results are compared with ``atol=1e-9`` of a
unit-scale signal.
"""

import numpy as np
import pytest
import xarray as xr

from hypermri.utils.mathematics.calculations import (
    orient_positive_sign,
    orient_recovery_sign,
    rephase_complex_signal,
)
from hypermri.utils.plot.data_preprocessor import DataPreprocessor

TIMES_MS = np.array([50.0, 200.0, 500.0, 1000.0, 2000.0, 4000.0])
PHASES = np.array([0.0, 0.8, -2.0, np.pi / 2])


def _recovery():
    """Return a (4, 6) real inversion recovery, T1 = 400..1600 ms."""
    t1_ms = np.array([400.0, 800.0, 1200.0, 1600.0])[:, None]
    return 1 - 2 * np.exp(-TIMES_MS / t1_ms)


def _decay():
    """Return a (4, 6) real decay without sign crossing."""
    return np.exp(-TIMES_MS / np.array([300.0, 600.0, 900.0, 1200.0])[:, None])


def test_rephasing_puts_each_voxel_on_the_real_axis_up_to_its_sign():
    real = _recovery()
    rephased = rephase_complex_signal(real * np.exp(1j * PHASES[:, None]))
    np.testing.assert_allclose(rephased.imag, 0.0, atol=1e-9)
    np.testing.assert_allclose(np.abs(rephased.real), np.abs(real), atol=1e-9)


def test_rephasing_averages_the_phase_over_the_given_axis():
    real = _recovery()
    signal = (real * np.exp(1j * PHASES[:, None])).T
    rephased = rephase_complex_signal(signal, axis=0)
    np.testing.assert_allclose(rephased.imag, 0.0, atol=1e-9)


def test_recovery_sign_makes_every_curve_increase_with_inversion_time():
    real = _recovery()
    flipped = real * np.array([1.0, -1.0, 1.0, -1.0])[:, None]
    np.testing.assert_allclose(orient_recovery_sign(flipped, TIMES_MS), real)
    oriented = orient_recovery_sign(flipped.T, TIMES_MS, axis=0)
    np.testing.assert_allclose(oriented, real.T)


def test_positive_sign_makes_every_curve_net_positive():
    real = _decay()
    flipped = real * np.array([-1.0, 1.0, -1.0, 1.0])[:, None]
    np.testing.assert_allclose(orient_positive_sign(flipped), real)


def _scan_data(values, dim):
    return xr.DataArray(
        values,
        dims=("x", dim),
        coords={dim: (dim, TIMES_MS, {"unit": "ms"})},
        attrs={"source": "synthetic"},
    )


def test_rephased_inversion_recovery_keeps_its_sign_crossing():
    real = _recovery()
    data = _scan_data(real * np.exp(1j * PHASES[:, None]), "inversion_idx")
    before = data.copy(deep=True)
    shown = DataPreprocessor().apply_data_part_transform(
        data, "Rephased", curve_dim="inversion_idx"
    )
    assert not np.iscomplexobj(shown)
    np.testing.assert_allclose(shown.values, real, atol=1e-9)
    assert shown.dims == data.dims
    assert shown.attrs["spec_part_applied"] == "Rephased"
    xr.testing.assert_identical(data, before)


def test_rephased_curve_without_expected_trend_is_net_positive():
    real = _decay()
    data = _scan_data(-real * np.exp(1j * PHASES[:, None]), "echo_idx")
    shown = DataPreprocessor().apply_data_part_transform(
        data, "Rephased", curve_dim="echo_idx"
    )
    np.testing.assert_allclose(shown.values, real, atol=1e-9)


@pytest.mark.parametrize("curve_dim", [None, "missing_idx"])
def test_rephased_without_a_curve_axis_shows_the_magnitude(curve_dim):
    data = _scan_data(_recovery() * np.exp(1j * PHASES[:, None]), "inversion_idx")
    shown = DataPreprocessor().apply_data_part_transform(
        data, "Rephased", curve_dim=curve_dim
    )
    np.testing.assert_allclose(shown.values, np.abs(_recovery()), atol=1e-12)
