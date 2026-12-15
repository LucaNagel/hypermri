"""Regression tests for DCE input checks and quality-map sample counting.

All inputs are invented concentrations in mM and times in seconds. Masks and
raised errors are exact discrete outcomes; statistics use relative tolerance
1e-12, far above float64 rounding for a few samples.
"""

import numpy as np
import pytest
import xarray as xr
from scipy.integrate import cumulative_trapezoid

from hypermri.analysis.dce.fit_metrics import _residual_statistics
from hypermri.analysis.dce.fitting_support import select_fit_window
from hypermri.analysis.dce.models.patlak import (
    fit_single_voxel_patlak_helper,
    prepare_patlak_fit_params_dataset,
)
from hypermri.analysis.dce.models.sourbron import (
    fit_sourbron_separable_compartment_curve,
)
from hypermri.analysis.dce.models.tofts import fit_single_voxel_tofts_helper

TIMES_S = np.array([0.0, 2.0, 5.0, 9.0, 14.0, 20.0])


def _patlak_curve(times_s):
    aif = 1.0 + 4.0 * np.exp(-times_s / 3.0)
    integral = cumulative_trapezoid(aif, times_s, initial=0)
    return 0.02 * integral + 0.1 * aif, aif


def test_patlak_accepts_one_second_sampling_from_zero():
    times_s = np.arange(8, dtype=np.float64)
    tissue, aif = _patlak_curve(times_s)
    result = fit_single_voxel_patlak_helper(tissue, aif, times_s)
    assert result["K_trans"] == pytest.approx(0.02, rel=1e-6)
    assert result["Vp"] == pytest.approx(0.1, rel=1e-6)


def test_patlak_rejects_index_coordinate_without_time_points():
    data = xr.DataArray(
        np.ones((2, 5)),
        dims=("read_idx", "repetition_idx"),
        coords={"repetition_idx": np.arange(5)},
    )
    with pytest.raises(ValueError, match="time_points_s"):
        prepare_patlak_fit_params_dataset(data, {"aif_signal": np.ones(5)})
    prepared = prepare_patlak_fit_params_dataset(
        data, {"aif_signal": np.ones(5), "time_points_s": np.arange(5.0)}
    )
    np.testing.assert_array_equal(prepared.attrs["time_points_s"], np.arange(5.0))


@pytest.mark.parametrize(("model_type", "n_params"), [("1comp", 2), ("2comp", 3)])
def test_tofts_non_positive_curve_returns_zero_array(model_type, n_params):
    curve = np.array([0.0, -0.1, 0.0, -0.2, 0.0, 0.0])
    params, rss = fit_single_voxel_tofts_helper(
        TIMES_S, curve, np.ones_like, model_type
    )
    assert isinstance(params, np.ndarray)
    np.testing.assert_array_equal(params, np.zeros(n_params))
    assert rss == pytest.approx(0.05, rel=1e-12)


def test_tofts_rejects_unknown_model_type_before_shortcuts():
    with pytest.raises(ValueError, match="model_type"):
        fit_single_voxel_tofts_helper(TIMES_S, np.zeros(6), np.ones_like, "3comp")


@pytest.mark.parametrize("requested_s", [-1.5, 23.5])
def test_fit_times_outside_acquisition_are_rejected(requested_s):
    with pytest.raises(ValueError, match="outside the acquired times"):
        select_fit_window(TIMES_S, {"fit_times_s": [requested_s]})


@pytest.mark.parametrize(("requested_s", "index"), [(-1.0, 0), (23.0, 5)])
def test_fit_times_within_half_spacing_of_edges_are_kept(requested_s, index):
    mask = select_fit_window(TIMES_S, {"fit_times_s": [requested_s]})
    np.testing.assert_array_equal(np.flatnonzero(mask.values), [index])


def test_map_statistics_use_samples_with_observation_and_prediction():
    observed = xr.DataArray(
        [[1.0, 2.0, 4.0, 3.0], [1.0, 2.0, 3.0, 4.0]],
        dims=("voxel", "repetition_idx"),
    )
    predicted = xr.DataArray(
        [[1.5, 2.0, np.nan, 3.5], [np.nan] * 4],
        dims=("voxel", "repetition_idx"),
    )
    statistics = _residual_statistics(observed, predicted, sample_dim="repetition_idx")
    paired_observed = np.array([1.0, 2.0, 3.0])
    rss = 0.5
    tss = np.sum((paired_observed - paired_observed.mean()) ** 2)
    assert int(statistics["n_observations"][0]) == 3
    assert float(statistics["rss"][0]) == pytest.approx(rss, rel=1e-12)
    assert float(statistics["rmse"][0]) == pytest.approx(np.sqrt(rss / 3), rel=1e-12)
    assert float(statistics["r_squared"][0]) == pytest.approx(1 - rss / tss, rel=1e-12)
    assert int(statistics["n_observations"][1]) == 0
    assert float(statistics["rss"][1]) == 0.0
    assert np.isnan(statistics["rmse"][1])
    assert np.isnan(statistics["r_squared"][1])


@pytest.mark.parametrize(
    "fit_params",
    [
        {"lower_bounds": [0.0, 0.0, 0.0]},
        {"estimate_tp": True, "lower_bounds": [0.0, 0.0, 1.0, 0.0]},
    ],
)
def test_sourbron_rejects_non_positive_transit_lower_bound(fit_params):
    tissue, aif = _patlak_curve(TIMES_S)
    with pytest.raises(ValueError, match="transit times"):
        fit_sourbron_separable_compartment_curve(
            tissue, aif_concentration=aif, time_s=TIMES_S, fit_params=fit_params
        )
