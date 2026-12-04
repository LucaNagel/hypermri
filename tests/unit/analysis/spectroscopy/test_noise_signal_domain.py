"""Noise sigma is reported in the domain of its input and converted for fits.

Fixtures: synthetic complex Gaussian noise (seeded). The spectra are the
unnormalized, centred NumPy FFT of the FIDs, as produced by the reconstruction.
By Parseval's theorem the spectral second moment over all spectral points is
exactly ``N`` times the temporal one, so the spectral sigma equals
``sqrt(N)`` times the temporal sigma to floating-point precision (rtol 1e-12).
"""

import numpy as np
import pytest
import xarray as xr

from hypermri.analysis.spectroscopy import calculate_auc_ratio, estimate_noise
from hypermri.analysis.spectroscopy.fit_diagnostics import noise_sigma_for_fit

POINTS = 64
FRAMES = 7


def _fids_and_spectra():
    rng = np.random.default_rng(7)
    values = rng.normal(size=(FRAMES, POINTS)) + 1j * rng.normal(size=(FRAMES, POINTS))
    dims = ("repetition_idx", "acquisition_idx")
    fids = xr.DataArray(values, dims=dims, attrs={"signal_domain": "temporal"})
    spectra = xr.DataArray(
        np.fft.fftshift(np.fft.fft(values, axis=1), axes=1),
        dims=dims,
        attrs={"signal_domain": "spectral"},
    )
    return fids, spectra


def _template():
    return xr.DataArray(np.ones(2), dims="metabolite", coords={"metabolite": [0, 1]})


def test_spectral_input_gives_spectral_sigma_without_transform():
    fids, spectra = _fids_and_spectra()
    original = spectra.copy(deep=True)

    temporal = estimate_noise(fids, method="complex_samples")
    spectral = estimate_noise(spectra, method="complex_samples")

    assert spectral.item() == pytest.approx(
        np.sqrt(POINTS) * temporal.item(), rel=1e-12
    )
    assert spectral.attrs["signal_domain"] == "spectral"
    assert spectral.attrs["spectral_point_count"] == POINTS
    assert spectral.attrs["spectral_dim"] == "acquisition_idx"
    assert temporal.attrs["signal_domain"] == "temporal"
    assert "spectral_point_count" not in temporal.attrs
    xr.testing.assert_identical(spectra, original)


DWELL_TIME_S = 1e-3


def _spectra_with_frequency_axis():
    _, spectra = _fids_and_spectra()
    frequency_hz = np.fft.fftshift(np.fft.fftfreq(POINTS, d=DWELL_TIME_S))
    return spectra.assign_coords(
        freq_axis_hz=("acquisition_idx", frequency_hz)
    ).assign_attrs(dwell_time_s=DWELL_TIME_S)


def test_cut_spectra_keep_the_full_transform_length():
    """Regression: cutting the spectral axis shrank N and the FID sigma."""
    spectra = _spectra_with_frequency_axis()
    window = spectra.isel(acquisition_idx=slice(10, 50))

    full = estimate_noise(spectra, method="complex_samples")
    cut = estimate_noise(window, method="complex_samples")
    plain = estimate_noise(window.drop_vars("freq_axis_hz"), method="complex_samples")

    assert full.attrs["spectral_point_count"] == POINTS
    assert cut.attrs["spectral_point_count"] == POINTS
    assert plain.attrs["spectral_point_count"] == 40
    assert cut.item() == plain.item()


@pytest.mark.parametrize(
    "window",
    [
        [0, 1, 2, 5, 6],  # gap: not one contiguous window
        slice(None),  # wrong dwell time below
    ],
)
def test_inconsistent_frequency_axis_fails(window):
    spectra = _spectra_with_frequency_axis().isel(acquisition_idx=window)
    if isinstance(window, slice):
        spectra = spectra.assign_attrs(dwell_time_s=3 * DWELL_TIME_S)

    with pytest.raises(ValueError, match="contiguous window"):
        estimate_noise(spectra, method="complex_samples")


def test_explicit_signal_domain_overrides_attribute():
    _, spectra = _fids_and_spectra()

    sigma = estimate_noise(
        spectra.assign_attrs(signal_domain="temporal"),
        method="complex_samples",
        signal_domain="spectral",
    )

    assert sigma.attrs["signal_domain"] == "spectral"
    assert sigma.attrs["spectral_point_count"] == POINTS


def test_frame_selection_on_spectra_keeps_full_spectral_length():
    _, spectra = _fids_and_spectra()

    sigma = estimate_noise(
        spectra,
        method="noise_frames",
        selection=[0, 1, 2],
        selection_dim="repetition_idx",
        return_pipeline=True,
    )

    expected = np.sqrt((np.abs(spectra.values[:3]) ** 2).sum() / (2 * 3 * POINTS))
    assert sigma.noise_sigma_quadrature.item() == pytest.approx(expected, rel=1e-12)
    assert sigma.noise_sigma_quadrature.attrs["spectral_point_count"] == POINTS
    assert sigma.attrs["signal_domain"] == "spectral"
    assert sigma.processed_noise_samples.attrs["signal_domain"] == "spectral"


def test_spectral_input_without_spectral_dimension_fails():
    _, spectra = _fids_and_spectra()

    with pytest.raises(ValueError, match="spectral_dim=<name>"):
        estimate_noise(spectra, method="complex_samples", spectral_dim="freq")


def test_magnitude_spectra_give_spectral_rayleigh_scale():
    _, spectra = _fids_and_spectra()
    magnitude = np.abs(spectra)

    sigma = estimate_noise(magnitude, method="complex_samples", sample_type="magnitude")
    complex_sigma = estimate_noise(spectra, method="complex_samples")

    assert sigma.item() == pytest.approx(complex_sigma.item(), rel=1e-12)
    assert sigma.attrs["signal_domain"] == "spectral"


def test_fit_converts_spectral_sigma_to_fid_sigma():
    fids, spectra = _fids_and_spectra()
    temporal = estimate_noise(fids, method="complex_samples")
    spectral = estimate_noise(spectra, method="complex_samples")

    for_fit = noise_sigma_for_fit(spectral, _template(), require_valid=True)

    assert for_fit.item() == pytest.approx(temporal.item(), rel=1e-12)
    assert for_fit.attrs["signal_domain"] == "temporal"
    assert for_fit.attrs["converted_from_signal_domain"] == "spectral"
    assert for_fit.attrs["converted_from_spectral_point_count"] == POINTS
    assert spectral.attrs["signal_domain"] == "spectral"


def test_fit_keeps_temporal_and_unlabelled_sigma():
    fids, _ = _fids_and_spectra()
    temporal = estimate_noise(fids, method="complex_samples")

    assert noise_sigma_for_fit(temporal, _template()).item() == temporal.item()
    assert noise_sigma_for_fit(2.5, _template()).item() == 2.5
    assert noise_sigma_for_fit(xr.DataArray(2.5), _template()).item() == 2.5


@pytest.mark.parametrize(
    ("attrs", "message"),
    [
        ({"signal_domain": "spectral"}, "spectral_point_count"),
        ({"signal_domain": "spectral", "spectral_point_count": 0}, "positive"),
        ({"signal_domain": "image"}, "expected 'temporal' or 'spectral'"),
    ],
)
def test_fit_rejects_sigma_of_unknown_scale(attrs, message):
    with pytest.raises(ValueError, match=message):
        noise_sigma_for_fit(xr.DataArray(1.0, attrs=attrs), _template())


def test_auc_ratio_rejects_noise_from_another_domain():
    rng = np.random.default_rng(3)
    shape = (10, 2, 2)
    curves = xr.DataArray(
        5.0 + rng.normal(size=shape) + 1j * rng.normal(size=shape),
        dims=("repetition_idx", "x", "y"),
        attrs={"signal_domain": "temporal"},
    )
    mask = xr.DataArray(np.ones((2, 2)), dims=("x", "y"))
    sigma = xr.DataArray(1.0, attrs={"signal_domain": "spectral"})

    with pytest.raises(ValueError, match="same domain as the curves"):
        calculate_auc_ratio(curves, curves, mask, sigma)

    result = calculate_auc_ratio(
        curves, curves, mask, sigma.assign_attrs(signal_domain="temporal")
    )
    assert np.isfinite(float(result["auc_ratio"]))


def test_return_signal_domain_matches_estimate_from_the_other_domain():
    fids, spectra = _fids_and_spectra()

    fid_as_spectral = estimate_noise(
        fids, method="complex_samples", return_signal_domain="spectral"
    )
    spectra_as_temporal = estimate_noise(
        spectra, method="complex_samples", return_signal_domain="temporal"
    )

    assert fid_as_spectral.item() == pytest.approx(
        estimate_noise(spectra, method="complex_samples").item(), rel=1e-12
    )
    assert spectra_as_temporal.item() == pytest.approx(
        estimate_noise(fids, method="complex_samples").item(), rel=1e-12
    )
    assert fid_as_spectral.attrs["signal_domain"] == "spectral"
    assert fid_as_spectral.attrs["spectral_point_count"] == POINTS
    assert fid_as_spectral.attrs["converted_from_signal_domain"] == "temporal"
    assert spectra_as_temporal.attrs["signal_domain"] == "temporal"
    assert spectra_as_temporal.attrs["converted_from_spectral_point_count"] == POINTS
    assert "spectral_point_count" not in spectra_as_temporal.attrs
    assert spectra_as_temporal.name == "noise_sigma_quadrature"
    assert "noise_sample_count" in spectra_as_temporal.coords


def test_return_signal_domain_on_selected_frames_and_cut_spectra():
    spectra = _spectra_with_frequency_axis()
    window = spectra.isel(acquisition_idx=slice(10, 50))

    pipeline = estimate_noise(
        window,
        method="noise_frames",
        selection=[0, 1, 2],
        selection_dim="repetition_idx",
        return_signal_domain="temporal",
        return_pipeline=True,
    )
    spectral = estimate_noise(
        window,
        method="noise_frames",
        selection=[0, 1, 2],
        selection_dim="repetition_idx",
    )

    sigma = pipeline.noise_sigma_quadrature
    assert sigma.item() == pytest.approx(spectral.item() / np.sqrt(POINTS), rel=1e-12)
    assert sigma.attrs["signal_domain"] == "temporal"
    assert pipeline.attrs["signal_domain"] == "spectral"
    assert pipeline.attrs["returned_signal_domain"] == "temporal"
    assert pipeline.processed_noise_samples.attrs["signal_domain"] == "spectral"


def test_return_signal_domain_of_input_is_unchanged():
    fids, _ = _fids_and_spectra()

    same = estimate_noise(
        fids, method="complex_samples", return_signal_domain="temporal"
    )

    xr.testing.assert_identical(same, estimate_noise(fids, method="complex_samples"))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"return_signal_domain": "image"}, "must be 'temporal', 'spectral' or None"),
        (
            {"return_signal_domain": "spectral", "reduce_dims": "repetition_idx"},
            "Add 'acquisition_idx' to reduce_dims",
        ),
    ],
)
def test_return_signal_domain_rejects_invalid_requests(options, message):
    fids, _ = _fids_and_spectra()

    with pytest.raises(ValueError, match=message):
        estimate_noise(fids, method="complex_samples", **options)


def test_pipeline_records_the_domain_conversion_step():
    fids, _ = _fids_and_spectra()

    pipeline = estimate_noise(
        fids,
        method="complex_samples",
        return_signal_domain="spectral",
        return_pipeline=True,
    )

    assert str(pipeline.processing_description.values[-1]) == (
        f"convert sigma to the spectral domain: multiply by sqrt(N) with N = {POINTS}"
    )
