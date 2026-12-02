"""Synthetic recovery tests for the noise-corrected ROI area ratio.

Fixtures: gamma-variate-like pyruvate (peak at 20 + 12 s) and lactate (peak at
24 + 24 s) curves on 60 frames of 2 s, true lactate/pyruvate area ratio 0.197.
Each voxel has a random but time-constant phase; complex Gaussian noise of
sigma 1 per quadrature. The tolerances are about three standard deviations of
the estimator over 300 repeated noise draws, measured when the tests were
written (phase_aligned: 0.009 at pyruvate/lactate peak SNR 8/0.8; magnitude:
0.007 at SNR 20/2; 100 voxels).
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import xarray as xr

from hypermri.analysis.spectroscopy import (
    calculate_auc_ratio,
    compute_phase_aligned_data,
    invert_rice_mean,
    plot_auc_ratio,
    rice_mean,
)

FRAME_COUNT = 60
FRAME_INTERVAL_S = 2.0
GRID = (10, 10)


def _curve(start_s: float, decay_s: float, peak: float) -> np.ndarray:
    time = np.arange(FRAME_COUNT) * FRAME_INTERVAL_S
    shifted = np.clip(time - start_s, 0.0, None)
    curve = shifted**2 * np.exp(-shifted / decay_s)
    return peak * curve / curve.max()


def _series(curve, rng, *, sigma=1.0, offset_s=0.0, voxel_scale=None):
    phase = rng.uniform(0.0, 2.0 * np.pi, GRID)
    scale = np.ones(GRID) if voxel_scale is None else voxel_scale
    signal = curve[:, None, None] * scale[None] * np.exp(1j * phase)[None]
    noise = sigma * (rng.normal(size=signal.shape) + 1j * rng.normal(size=signal.shape))
    time = np.arange(FRAME_COUNT) * FRAME_INTERVAL_S + offset_s
    return xr.DataArray(
        signal + noise,
        dims=("repetition_idx", "read_idx", "phase_idx"),
        coords={
            "repetition_idx": np.arange(FRAME_COUNT),
            "time": ("repetition_idx", time, {"units": "s"}),
        },
    )


def _mask(values=None):
    return xr.DataArray(
        np.ones(GRID) if values is None else values,
        dims=("read_idx", "phase_idx"),
        name="roi",
    )


def _truth(pyruvate_curve, lactate_curve):
    return lactate_curve.sum() / pyruvate_curve.sum()


def test_rice_mean_inverse_round_trip():
    snr = np.array([0.0, 0.5, 1.0, 3.0, 10.0, 39.0, 80.0])
    np.testing.assert_allclose(invert_rice_mean(rice_mean(snr)), snr, atol=1e-5)
    assert float(invert_rice_mean(1.0)) == 0.0
    assert rice_mean(0.0) == pytest.approx(np.sqrt(np.pi / 2.0))


@pytest.mark.parametrize("method", ["phase_aligned", "magnitude"])
def test_noise_free_recovery_is_exact(method):
    rng = np.random.default_rng(0)
    pyruvate_curve = _curve(20.0, 6.0, 1000.0)
    lactate_curve = _curve(24.0, 12.0, 100.0)
    pyruvate = _series(pyruvate_curve, rng, sigma=0.0)
    lactate = _series(lactate_curve, rng, sigma=0.0)
    result = calculate_auc_ratio(pyruvate, lactate, _mask(), 1e-9, method=method)
    np.testing.assert_allclose(
        result["auc"].values,
        [pyruvate_curve.sum(), lactate_curve.sum()],
        rtol=1e-6,
    )
    assert float(result["auc_ratio"]) == pytest.approx(
        _truth(pyruvate_curve, lactate_curve), rel=1e-6
    )


def test_phase_aligned_removes_bias_at_low_lactate_snr():
    rng = np.random.default_rng(1)
    pyruvate_curve = _curve(20.0, 6.0, 8.0)
    lactate_curve = _curve(24.0, 12.0, 0.8)
    result = calculate_auc_ratio(
        _series(pyruvate_curve, rng),
        _series(lactate_curve, rng),
        _mask(),
        1.0,
    )
    truth = _truth(pyruvate_curve, lactate_curve)
    assert float(result["auc_ratio"]) == pytest.approx(truth, abs=0.03)
    # Without the correction the ratio is more than twice too high.
    assert float(result["uncorrected_auc_ratio"]) > 2.0 * truth
    assert result.attrs["method"] == "phase_aligned"


def test_magnitude_method_recovers_ratio_at_high_snr():
    rng = np.random.default_rng(2)
    pyruvate_curve = _curve(20.0, 6.0, 20.0)
    lactate_curve = _curve(24.0, 12.0, 2.0)
    pyruvate = abs(_series(pyruvate_curve, rng))
    lactate = abs(_series(lactate_curve, rng))
    result = calculate_auc_ratio(pyruvate, lactate, _mask(), 1.0, method="magnitude")
    assert float(result["auc_ratio"]) == pytest.approx(
        _truth(pyruvate_curve, lactate_curve), abs=0.025
    )
    np.testing.assert_allclose(
        result["signal_curve"].sum("repetition_idx").values, result["auc"].values
    )


def test_auc_std_matches_repeated_noise_draws():
    rng = np.random.default_rng(3)
    pyruvate_curve = _curve(20.0, 6.0, 20.0)
    lactate_curve = _curve(24.0, 12.0, 5.0)
    mask = _mask()
    areas = []
    for _ in range(150):
        result = calculate_auc_ratio(
            _series(pyruvate_curve, rng), _series(lactate_curve, rng), mask, 1.0
        )
        areas.append(result["auc"].values)
    empirical = np.std(areas, axis=0)
    np.testing.assert_allclose(result["auc_std"].values, empirical, rtol=0.2)


def test_fractional_weights_give_weighted_mean():
    rng = np.random.default_rng(4)
    weights = np.zeros(GRID)
    weights[2:8, 2:8] = 1.0
    weights[1, 2:8] = 0.25
    scale = np.where(weights == 0.25, 3.0, 1.0)
    pyruvate_curve = _curve(20.0, 6.0, 100.0)
    lactate_curve = _curve(24.0, 12.0, 10.0)
    result = calculate_auc_ratio(
        _series(pyruvate_curve, rng, sigma=0.0, voxel_scale=scale),
        _series(lactate_curve, rng, sigma=0.0, voxel_scale=scale),
        _mask(weights),
        1e-9,
    )
    mean_scale = (weights * scale).sum() / weights.sum()
    np.testing.assert_allclose(
        result["auc"].values,
        mean_scale * np.array([pyruvate_curve.sum(), lactate_curve.sum()]),
        rtol=1e-6,
    )
    expected_effective = weights.sum() ** 2 / (weights**2).sum()
    assert result.attrs["effective_voxel_count"] == pytest.approx(expected_effective)


def test_dimension_order_and_inputs_are_preserved():
    rng = np.random.default_rng(5)
    pyruvate = _series(_curve(20.0, 6.0, 8.0), rng)
    lactate = _series(_curve(24.0, 12.0, 0.8), rng, offset_s=1.0)
    pyruvate_copy, lactate_copy = pyruvate.copy(deep=True), lactate.copy(deep=True)
    result = calculate_auc_ratio(pyruvate, lactate, _mask(), 1.0)
    permuted = calculate_auc_ratio(
        pyruvate.transpose("phase_idx", "repetition_idx", "read_idx"),
        lactate.transpose("read_idx", "phase_idx", "repetition_idx"),
        _mask().transpose("phase_idx", "read_idx"),
        1.0,
    )
    xr.testing.assert_allclose(result, permuted)
    xr.testing.assert_identical(pyruvate, pyruvate_copy)
    xr.testing.assert_identical(lactate, lactate_copy)
    np.testing.assert_allclose(result["time"].values[1] - result["time"].values[0], 1.0)
    assert result["signal_curve"].dims == ("metabolite", "repetition_idx")


def test_invalid_inputs_raise_actionable_errors():
    rng = np.random.default_rng(6)
    pyruvate = _series(_curve(20.0, 6.0, 8.0), rng)
    lactate = _series(_curve(24.0, 12.0, 0.8), rng)
    mask = _mask()
    with pytest.raises(TypeError, match="method='magnitude'"):
        calculate_auc_ratio(abs(pyruvate), abs(lactate), mask, 1.0)
    with pytest.raises(ValueError, match="unsupported"):
        calculate_auc_ratio(pyruvate, lactate, mask, 1.0, method="constant")
    with pytest.raises(ValueError, match="noise_sigma"):
        calculate_auc_ratio(pyruvate, lactate, mask, 0.0)
    with pytest.raises(ValueError, match="same dimensions"):
        calculate_auc_ratio(pyruvate, lactate.isel(repetition_idx=slice(1)), mask, 1.0)
    with pytest.raises(ValueError, match="non-finite"):
        calculate_auc_ratio(pyruvate.where(pyruvate.read_idx > 0), lactate, mask, 1.0)
    with pytest.raises(ValueError, match="positive weight"):
        calculate_auc_ratio(pyruvate, lactate, _mask(np.zeros(GRID)), 1.0)
    channels = xr.concat([pyruvate, pyruvate], dim="channel_idx")
    with pytest.raises(ValueError, match="channel_idx"):
        calculate_auc_ratio(channels, channels, mask, 1.0)
    with pytest.raises(ValueError, match="time dimension"):
        calculate_auc_ratio(pyruvate, lactate, mask, 1.0, time_dim="time_idx")


def test_nan_outside_mask_is_allowed():
    rng = np.random.default_rng(7)
    weights = np.zeros(GRID)
    weights[3:7, 3:7] = 1.0
    pyruvate = _series(_curve(20.0, 6.0, 8.0), rng)
    lactate = _series(_curve(24.0, 12.0, 0.8), rng)
    outside = xr.DataArray(weights > 0, dims=("read_idx", "phase_idx"))
    result = calculate_auc_ratio(
        pyruvate.where(outside), lactate.where(outside), _mask(weights), 1.0
    )
    reference = calculate_auc_ratio(pyruvate, lactate, _mask(weights), 1.0)
    xr.testing.assert_allclose(result, reference)


def test_singleton_dims_and_squeezed_mask_are_accepted():
    rng = np.random.default_rng(9)
    pyruvate = _series(_curve(20.0, 6.0, 8.0), rng)
    lactate = _series(_curve(24.0, 12.0, 0.8), rng)
    reference = calculate_auc_ratio(pyruvate, lactate, _mask(), 1.0)
    expanded = {"echo_idx": [0], "channel_idx": [0]}
    full_mask = _mask().expand_dims(expanded)
    for mask in (full_mask, full_mask.squeeze()):
        result = calculate_auc_ratio(
            pyruvate.expand_dims(expanded), lactate.expand_dims(expanded), mask, 1.0
        )
        xr.testing.assert_allclose(result, reference)


def test_plot_auc_ratio_draws_two_panels():
    rng = np.random.default_rng(8)
    result = calculate_auc_ratio(
        _series(_curve(20.0, 6.0, 8.0), rng),
        _series(_curve(24.0, 12.0, 0.8), rng),
        _mask(),
        1.0,
    )
    figure = plot_auc_ratio(result)
    curve_ax, area_ax = figure.axes
    assert len(curve_ax.get_lines()) == 6  # 2 metabolites x 2 curves + 2 lines
    assert "AUCR" in area_ax.get_title()
    assert curve_ax.get_xlabel() == "Time (s)"
    import matplotlib.pyplot as plt

    plt.close(figure)


def test_phase_alignment_separates_interleaved_metabolites():
    rng = np.random.default_rng(10)
    pyruvate = _series(_curve(20.0, 6.0, 8.0), rng, sigma=0.0)
    # Opposite phases: one common phase would cancel signal.
    lactate = -0.5 * pyruvate
    values = np.empty((2 * FRAME_COUNT, *GRID), dtype=np.complex64)
    values[0::2], values[1::2] = pyruvate.values, lactate.values
    data = xr.DataArray(
        values,
        dims=("repetition_idx", "read_idx", "phase_idx"),
        coords={"time": ("repetition_idx", np.arange(2.0 * FRAME_COUNT))},
        attrs={"units": "a.u."},
    ).transpose("read_idx", "repetition_idx", "phase_idx")
    original = data.copy(deep=True)

    result = compute_phase_aligned_data(data, n_interleaved=2)
    aligned = result["aligned_data"]

    xr.testing.assert_identical(data, original)
    assert aligned.dims == data.dims
    assert aligned.dtype == np.complex64
    assert aligned.attrs == {
        "units": "a.u.",
        "phase_alignment": "time_integral",
        "phase_alignment_dim": "repetition_idx",
        "phase_alignment_n_interleaved": 2,
    }
    xr.testing.assert_equal(aligned["time"], data["time"])
    # complex64 rounding of signals up to 8.
    np.testing.assert_allclose(aligned.real, abs(data), atol=5e-6)
    np.testing.assert_allclose(aligned.imag, 0.0, atol=5e-6)
    common = compute_phase_aligned_data(data)["aligned_data"]
    assert float(common.isel(repetition_idx=slice(1, None, 2)).real.min()) < -1.0


def test_phase_alignment_is_the_auc_ratio_curve_and_repeatable():
    rng = np.random.default_rng(11)
    pyruvate = _series(_curve(20.0, 6.0, 8.0), rng)
    lactate = _series(_curve(24.0, 12.0, 0.8), rng)
    aligned = [
        compute_phase_aligned_data(data)["aligned_data"] for data in (pyruvate, lactate)
    ]
    result = calculate_auc_ratio(pyruvate, lactate, _mask(), 1.0)
    for index, data in enumerate(aligned):
        np.testing.assert_allclose(
            result["signal_curve"].values[index],
            data.real.mean(("read_idx", "phase_idx")).values,
            atol=1e-12,
        )
        again = compute_phase_aligned_data(data)
        xr.testing.assert_allclose(again["aligned_data"], data)
        np.testing.assert_allclose(again["phase_rad"], 0.0, atol=1e-12)
    # Already aligned data give the same areas, so the correction stays valid.
    xr.testing.assert_allclose(calculate_auc_ratio(*aligned, _mask(), 1.0), result)


def test_phase_alignment_keeps_documented_bias_in_noise():
    rng = np.random.default_rng(12)
    shape = (FRAME_COUNT, 100, 100)
    noise = xr.DataArray(
        rng.normal(size=shape) + 1j * rng.normal(size=shape),
        dims=("repetition_idx", "read_idx", "phase_idx"),
    )
    aligned = compute_phase_aligned_data(noise)["aligned_data"]
    # The Rayleigh mean over 10000 voxels has a relative standard error of 0.5 %.
    expected = np.sqrt(np.pi / (2.0 * FRAME_COUNT))
    assert float(aligned.real.mean()) == pytest.approx(expected, rel=0.02)


def test_phase_alignment_shows_phase_drift_in_imaginary_part():
    drift_rad = np.deg2rad([-30.0, 0.0, 30.0])
    data = xr.DataArray(2.0 * np.exp(1j * (0.7 + drift_rad)), dims="repetition_idx")
    result = compute_phase_aligned_data(data)
    aligned = result["aligned_data"]
    assert result["phase_rad"].dims == ()
    assert float(result["phase_rad"]) == pytest.approx(0.7)
    np.testing.assert_allclose(aligned.real, 2.0 * np.cos(drift_rad))
    np.testing.assert_allclose(aligned.imag, 2.0 * np.sin(drift_rad), atol=1e-12)


def test_phase_alignment_handles_non_finite_and_zero_voxels():
    values = np.full((3, 3), 1j)
    values[0, 1] = np.nan
    values[0, 2] = np.inf
    data = xr.DataArray(values, dims=("repetition_idx", "read_idx"))
    result = compute_phase_aligned_data(data)
    aligned = result["aligned_data"].values
    np.testing.assert_allclose(result["phase_rad"], np.pi / 2.0)
    np.testing.assert_allclose(aligned[:, 0], 1.0, atol=1e-12)
    np.testing.assert_allclose(aligned[1:, 1:], 1.0, atol=1e-12)
    assert not np.isfinite(aligned[0, 1:]).any()
    zeros = xr.zeros_like(data)
    zero_result = compute_phase_aligned_data(zeros)
    xr.testing.assert_equal(zero_result["aligned_data"], zeros)
    np.testing.assert_array_equal(zero_result["phase_rad"], 0.0)


def test_phase_alignment_returns_the_phase_per_voxel_and_metabolite():
    rng = np.random.default_rng(13)
    true_phase_rad = rng.uniform(-3.0, 3.0, (2, *GRID))
    curve = _curve(20.0, 6.0, 8.0)[:, None, None]
    values = np.empty((2 * FRAME_COUNT, *GRID), dtype=complex)
    for index in range(2):
        values[index::2] = curve * np.exp(1j * true_phase_rad[index])
    grid_dims = ("read_idx", "phase_idx")
    data = xr.DataArray(
        values,
        dims=("repetition_idx", *grid_dims),
        coords={
            "time": ("repetition_idx", np.arange(2.0 * FRAME_COUNT)),
            # Scanner positions and one coordinate that also varies over time.
            "x": (grid_dims, rng.normal(size=GRID), {"units": "mm"}),
            "shift": (("repetition_idx", "read_idx"), np.ones((120, 10))),
        },
    ).transpose("read_idx", "repetition_idx", "phase_idx")

    result = compute_phase_aligned_data(data, n_interleaved=2)
    phase_rad = result["phase_rad"]

    assert phase_rad.dims == ("metabolite_idx", *grid_dims)
    assert phase_rad["metabolite_idx"].values.tolist() == [0, 1]
    assert phase_rad.attrs["units"] == "rad"
    assert "time" not in phase_rad.coords and "shift" not in phase_rad.coords
    xr.testing.assert_identical(result["x"].variable, data["x"].variable)
    assert {"time", "shift"} <= set(result["aligned_data"].coords)
    np.testing.assert_allclose(phase_rad, true_phase_rad, atol=1e-12)
    # The stored phases restore the input.
    for index in range(2):
        frames = {"repetition_idx": slice(index, None, 2)}
        restored = result["aligned_data"].isel(frames) * np.exp(
            1j * phase_rad.sel(metabolite_idx=index, drop=True)
        )
        np.testing.assert_allclose(
            restored.transpose(*data.dims), data.isel(frames), atol=1e-12
        )

    # Data split by metabolite before the call give the same phases.
    split = xr.concat(
        [
            data.isel(repetition_idx=slice(index, None, 2)).drop_vars("time")
            for index in range(2)
        ],
        dim="metabolite_idx",
    ).assign_coords(metabolite_idx=[0, 1])
    split_phase_rad = compute_phase_aligned_data(split)["phase_rad"]
    np.testing.assert_allclose(
        split_phase_rad.transpose(*phase_rad.dims), phase_rad, atol=1e-12
    )
    for already_split in (split, split.isel(metabolite_idx=0)):
        with pytest.raises(ValueError, match="use n_interleaved=1"):
            compute_phase_aligned_data(already_split, n_interleaved=2)


def test_phase_alignment_rejects_invalid_inputs():
    data = xr.DataArray(np.ones(4, dtype=complex), dims="repetition_idx")
    with pytest.raises(TypeError, match="complex"):
        compute_phase_aligned_data(abs(data))
    with pytest.raises(ValueError, match="time_idx"):
        compute_phase_aligned_data(data, time_dim="time_idx")
    for n_interleaved in (0, 5):
        with pytest.raises(ValueError, match="between 1 and the 4 frames"):
            compute_phase_aligned_data(data, n_interleaved=n_interleaved)
    for n_interleaved in (True, 2.0):
        with pytest.raises(TypeError, match="integer"):
            compute_phase_aligned_data(data, n_interleaved=n_interleaved)
