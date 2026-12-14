"""Histograms of the signal-decay filter residual (filtered minus original).

Synthetic complex Gaussian noise with sigma 2 per part (seeded); with 2 x 10^5
samples the fitted widths are within 1 % of sigma, and the densities
integrate to the fraction of samples inside the histogram range.
"""

import numpy as np
import pytest

from hypermri.analysis.spectroscopy.signal_decay import (
    signal_decay_residual_distributions,
)


def _noise(shape, sigma=2.0, seed=3):
    rng = np.random.default_rng(seed)
    return sigma * (rng.normal(size=shape) + 1j * rng.normal(size=shape))


def test_noise_residual_recovers_the_width_in_both_densities():
    original = _noise((400, 500))
    before = original.copy()
    result = signal_decay_residual_distributions(original, np.zeros_like(original))
    np.testing.assert_array_equal(original, before)
    assert result["n_samples"] == original.size and result["n_unchanged"] == 0
    assert result["rayleigh_sigma"] == pytest.approx(2.0, rel=0.01)
    assert result["gaussian_sigma"] == pytest.approx(2.0, rel=0.01)
    assert abs(result["gaussian_mean"]) < 0.02
    width = np.diff(result["magnitude_centers"])[0]
    inside = 1 - result["n_outside"] / result["n_samples"]
    assert np.sum(result["magnitude_density"]) * width == pytest.approx(inside)
    assert result["magnitude_centers"].size == 60
    assert np.all(result["magnitude_centers"] > 0)


def test_unchanged_samples_and_repetition_selection():
    original = _noise((8, 20))
    filtered = original.copy()
    filtered[:, 15:] = 0
    result = signal_decay_residual_distributions(
        original, filtered, n_repetitions=2, repetition_index=1, n_bins=5
    )
    assert result["n_samples"] == 8 * 5
    assert result["n_unchanged"] == 8 * 5
    expected = np.sqrt(np.sum(np.abs(original[:, 15:]) ** 2) / (2 * 40))
    assert result["rayleigh_sigma"] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    ("filtered", "options", "match"),
    [
        (np.ones((4, 4)), {}, "changed no sample"),
        (np.zeros((4, 5)), {}, "shape"),
        (np.zeros((4, 4)), {"n_bins": 0}, "n_bins"),
    ],
)
def test_invalid_residuals_are_refused(filtered, options, match):
    with pytest.raises(ValueError, match=match):
        signal_decay_residual_distributions(np.ones((4, 4)), filtered, **options)
