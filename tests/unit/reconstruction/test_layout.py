"""Tests of the common imaging dimension layout.

All arrays are small synthetic arrays; no recorded data is involved.
"""

import doctest

import numpy as np
import pytest
import xarray as xr

from hypermri.reconstruction import layout
from hypermri.reconstruction.layout import (
    IMAGING_DIM_LONG_NAMES,
    IMAGING_DIM_ORDER,
    echoes_to_acquisition,
    to_imaging_layout,
)


def _image(dims, shape):
    return xr.DataArray(
        np.arange(np.prod(shape), dtype=float).reshape(shape),
        dims=dims,
        attrs={"patient_pos": "Head_Prone"},
    )


def test_missing_dimensions_are_added_with_length_one_and_an_index_coordinate():
    image = _image(("read_idx", "phase_idx", "slice_idx"), (4, 3, 2))

    result = to_imaging_layout(image)

    assert result.dims == IMAGING_DIM_ORDER
    assert result.shape == (4, 3, 2, 1, 1, 1, 1, 1, 1, 1)
    assert result["echo_idx"].values.tolist() == [0]
    np.testing.assert_array_equal(result.values.squeeze(), image.values)


def test_dimensions_are_transposed_to_the_canonical_order_with_their_values():
    image = _image(
        ("acquisition_idx", "read_idx", "phase_idx", "slice_idx", "repetition_idx"),
        (2, 4, 3, 2, 5),
    )

    result = to_imaging_layout(image)

    assert result.dims.index("acquisition_idx") < result.dims.index("repetition_idx")
    assert result.dims[:3] == ("read_idx", "phase_idx", "slice_idx")
    xr.testing.assert_equal(
        result.squeeze(drop=True).drop_vars(["acquisition_idx", "repetition_idx"]),
        image.transpose(*result.squeeze().dims),
    )


def test_dimensions_outside_the_order_follow_it_in_their_relative_order():
    image = _image(
        ("time_idx", "read_idx", "phase_idx", "slice_idx", "other"), (2, 3, 3, 1, 2)
    )

    assert to_imaging_layout(image).dims[-2:] == ("time_idx", "other")


def test_attributes_are_kept_and_the_input_is_not_modified():
    image = _image(("slice_idx", "read_idx", "phase_idx"), (2, 4, 3))
    before = image.copy(deep=True)

    result = to_imaging_layout(image)

    assert result.attrs == image.attrs
    xr.testing.assert_identical(image, before)


def test_nonspatial_coordinates_get_long_names_and_keep_declared_ones():
    image = _image(("slice_idx", "read_idx", "phase_idx"), (2, 4, 3))
    image = image.expand_dims(repetition_idx=3, echo_idx=2).assign_coords(
        echo_idx=("echo_idx", [0.001, 0.002], {"unit": "s", "long_name": "TE"})
    )

    result = to_imaging_layout(image)

    assert result.coords["repetition_idx"].attrs == {"long_name": "Repetition"}
    assert result.coords["bvalue_idx"].attrs["long_name"] == "b-value"
    # A declared long_name and the other attributes stay.
    assert result.coords["echo_idx"].attrs == {"unit": "s", "long_name": "TE"}
    # Spatial dimensions get no coordinate.
    assert "slice_idx" not in result.coords
    assert set(IMAGING_DIM_LONG_NAMES) == set(IMAGING_DIM_ORDER[3:])


def test_two_dimensional_inversion_coordinate_gets_long_name_and_keeps_dims():
    # Multi-slice FAIR scans label inversion_idx with slice-dependent
    # effective inversion times, a (slice_idx, inversion_idx) coordinate.
    image = _image(("slice_idx", "read_idx", "phase_idx"), (3, 4, 2))
    times_ms = np.array([[0.0], [73.3], [146.5]])
    image = image.expand_dims(inversion_idx=1).assign_coords(
        inversion_idx=(("slice_idx", "inversion_idx"), times_ms, {"unit": "ms"})
    )

    result = to_imaging_layout(image)

    coord = result.coords["inversion_idx"]
    assert coord.dims == ("slice_idx", "inversion_idx")
    np.testing.assert_array_equal(coord.values, times_ms)
    assert coord.attrs == {"unit": "ms", "long_name": "Inversion"}


def test_the_layout_is_idempotent():
    image = _image(("slice_idx", "read_idx", "phase_idx"), (2, 4, 3))
    once = to_imaging_layout(image)

    xr.testing.assert_identical(to_imaging_layout(once), once)


def test_complete_time_axes_label_padded_dimensions_without_mutation():
    image = _image(("read_idx", "phase_idx", "slice_idx"), (2, 3, 1))
    before = image.copy(deep=True)

    result = to_imaging_layout(
        image, sampling_time_s=np.array([0.0]), frame_time_s=np.array([0.0, 2.0])
    )

    assert result["acquisition_time_s"].dims == ("acquisition_idx",)
    assert result["time"].dims == ("repetition_idx",)
    np.testing.assert_array_equal(result["time"], [0.0])
    assert result["time"].attrs["unit"] == "s"
    assert result["acquisition_time_s"].attrs["unit"] == "s"
    xr.testing.assert_identical(image, before)
    xr.testing.assert_identical(
        to_imaging_layout(result, sampling_time_s=np.array([1.0])), result
    )


def test_readout_times_do_not_replace_a_different_sized_processed_axis():
    image = _image(
        ("read_idx", "phase_idx", "slice_idx", "acquisition_idx", "repetition_idx"),
        (2, 3, 1, 2, 3),
    )

    result = to_imaging_layout(
        image, sampling_time_s=np.arange(8.0), frame_time_s=np.arange(2.0)
    )

    assert "time" not in result.coords
    assert "acquisition_time_s" not in result.coords
    np.testing.assert_array_equal(result["acquisition_idx"], [0, 1])


def test_declared_echo_timing_takes_precedence_over_readout_metadata():
    image = _image(
        ("read_idx", "phase_idx", "slice_idx", "acquisition_idx"), (2, 3, 1, 2)
    ).assign_coords(acquisition_time_s=("acquisition_idx", [0.01, 0.02], {"unit": "s"}))

    result = to_imaging_layout(image, sampling_time_s=np.array([0.0, 0.001]))

    np.testing.assert_array_equal(result["acquisition_time_s"], [0.01, 0.02])


@pytest.mark.parametrize("missing", ["read_idx", "phase_idx", "slice_idx"])
def test_a_missing_spatial_dimension_raises(missing):
    dims = [dim for dim in ("read_idx", "phase_idx", "slice_idx") if dim != missing]

    with pytest.raises(ValueError, match=missing):
        to_imaging_layout(_image(dims, (2, 2)))


def test_docstring_examples_run():
    result = doctest.testmod(layout)

    assert result.attempted > 0
    assert result.failed == 0


def _echo_image(unit="s", times=(1e-3, 3e-3, 5e-3, 7e-3)):
    """Imaging-layout echo data: 2 x 2 x 1 voxels, four echoes, invented values."""
    values = np.arange(16, dtype=np.complex64).reshape(2, 2, 1, 4)
    data = xr.DataArray(
        values,
        dims=("read_idx", "phase_idx", "slice_idx", "echo_idx"),
        coords={"echo_idx": ("echo_idx", np.asarray(times), {"unit": unit})},
        attrs={"freq_axis_ppm": np.array([-2.0, -1.0, 0.0, 1.0]), "domain": "spatial"},
    )
    return to_imaging_layout(data)


def test_echoes_to_acquisition_moves_echoes_with_time_and_frequency_axes():
    """Four echoes 2 ms apart sample an FID with a 500 Hz bandwidth."""
    data = _echo_image()

    fid = echoes_to_acquisition(data)

    assert "echo_idx" not in fid.dims
    assert fid.sizes["acquisition_idx"] == 4
    np.testing.assert_array_equal(
        fid.transpose(..., "acquisition_idx").values.ravel(),
        data.transpose(..., "echo_idx").values.ravel(),
    )
    assert fid.dtype == data.dtype
    np.testing.assert_allclose(fid.acquisition_time_s, [1e-3, 3e-3, 5e-3, 7e-3])
    assert fid.acquisition_idx.attrs["unit"] == "s"
    np.testing.assert_allclose(fid.freq_axis_hz, [-250.0, -125.0, 0.0, 125.0])
    np.testing.assert_array_equal(fid.freq_axis_ppm, [-2.0, -1.0, 0.0, 1.0])
    assert "freq_axis_ppm" not in fid.attrs
    assert fid.attrs["spectral_source_dim"] == "echo_idx"
    assert fid.attrs["domain"] == "spatial"
    # The input is unchanged.
    assert "echo_idx" in data.dims and "freq_axis_ppm" in data.attrs


def test_echoes_to_acquisition_accepts_millisecond_echo_times():
    fid = echoes_to_acquisition(_echo_image(unit="ms", times=(1.0, 3.0, 5.0, 7.0)))

    np.testing.assert_allclose(fid.acquisition_time_s, [1e-3, 3e-3, 5e-3, 7e-3])


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (xr.DataArray(np.zeros(3), dims=["acquisition_idx"]), "needs an echo_idx"),
        (
            xr.DataArray(
                np.zeros(3), dims=["echo_idx"], coords={"echo_idx": [0, 1, 2]}
            ),
            "unit 's' or 'ms'",
        ),
        (
            xr.DataArray(
                np.zeros((3, 2)),
                dims=["echo_idx", "acquisition_idx"],
                coords={"echo_idx": ("echo_idx", [1.0, 2.0, 3.0], {"unit": "ms"})},
            ),
            "select one acquisition",
        ),
    ],
)
def test_echoes_to_acquisition_rejects_data_without_echo_times(data, message):
    with pytest.raises(ValueError, match=message):
        echoes_to_acquisition(data)
