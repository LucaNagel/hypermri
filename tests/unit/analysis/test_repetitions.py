"""Averaging of repetitions before a fit (invented data)."""

import numpy as np
import pytest
import xarray as xr

from hypermri.analysis.repetitions import (
    AVERAGED_REPETITIONS_ATTR,
    average_repetitions,
    averaged_range,
    carry_averaged_range,
    fitted_data,
)


def _data():
    """Complex samples whose value is ``repetition + 1j * voxel``."""
    values = np.arange(4)[None, :] + 1j * np.arange(3)[:, None]
    return xr.DataArray(
        values.astype(np.complex64),
        dims=("read_idx", "repetition_idx"),
        coords={"read_idx": [10, 20, 30]},
        attrs={"units": "a.u."},
    )


def test_average_repetitions_takes_the_complex_mean_and_records_the_range():
    data = _data()
    mean = average_repetitions(data, 1, 3)

    assert mean.dims == ("read_idx",)
    assert mean.dtype == np.complex64
    np.testing.assert_allclose(mean.values, 2.0 + 1j * np.arange(3))
    np.testing.assert_array_equal(mean.read_idx.values, [10, 20, 30])
    assert mean.attrs == {"units": "a.u.", AVERAGED_REPETITIONS_ATTR: [1, 3]}
    assert AVERAGED_REPETITIONS_ATTR not in data.attrs
    assert averaged_range(mean) == (1, 3)
    assert averaged_range(data) is None


@pytest.mark.parametrize("first, last", [(-1, 2), (2, 1), (0, 4)])
def test_average_repetitions_rejects_a_range_outside_the_repetitions(first, last):
    with pytest.raises(ValueError, match="not a range of the 4 repetitions"):
        average_repetitions(_data(), first, last)


def test_average_repetitions_needs_repetitions():
    with pytest.raises(ValueError, match="no repetition_idx"):
        average_repetitions(_data().isel(repetition_idx=0), 0, 0)


def test_fitted_data_rebuilds_the_averaged_input_of_a_fit():
    data = _data()
    mean = average_repetitions(data, 0, 1)
    fit = carry_averaged_range(xr.Dataset({"amp": abs(mean)}), mean)

    assert fit.attrs[AVERAGED_REPETITIONS_ATTR] == [0, 1]
    assert fitted_data(data, fit).identical(mean)
    assert fitted_data(mean, fit) is mean
    plain = carry_averaged_range(fit, data)
    assert AVERAGED_REPETITIONS_ATTR not in plain.attrs
    assert fitted_data(data, plain) is data
