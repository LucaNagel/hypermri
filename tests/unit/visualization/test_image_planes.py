"""Matching slices and scanner-space image planes on invented grids.

Every voxel stores a value computed from its own x, y and z position. A test
can therefore check that a displayed pixel holds the voxel of that position,
whatever the encoding directions and the stored dimension order are.
"""

from itertools import permutations

import matplotlib
import numpy as np
import pytest
import xarray as xr

from hypermri.utils.coordinates.transformations import (
    _POSITION_ATOL_MM as POSITION_ATOL_MM,
)
from hypermri.visualization import (
    XYZPlane,
    compute_matching_slice,
    compute_xyz_plane,
)
from hypermri.visualization.geometry import orient_xyz_slice, xyz_spatial_extent
from hypermri.visualization.state import PlotState

DIMS = ("read_idx", "phase_idx", "slice_idx")


def _position_value(x, y, z):
    return x + 100 * y + 10000 * z


def _scan(order=DIMS, tilt_deg=0.0, attrs=None, **axes):
    """Build a scan; each dimension is ``dim=(scanner axis, voxel centres)``."""
    centres = [np.asarray(axes[dim][1], dtype=float) for dim in DIMS]
    grids = dict(
        zip(
            [axes[dim][0] for dim in DIMS],
            np.meshgrid(*centres, indexing="ij"),
            strict=True,
        )
    )
    angle = np.deg2rad(tilt_deg)
    x, y = grids["x"], grids["y"]
    grids["x"] = np.cos(angle) * x - np.sin(angle) * y
    grids["y"] = np.sin(angle) * x + np.cos(angle) * y
    values = _position_value(grids["x"], grids["y"], grids["z"]).astype(np.float32)
    data = xr.DataArray(
        values,
        dims=DIMS,
        coords={c: (DIMS, grids[c], {"units": "mm"}) for c in ("x", "y", "z")},
        attrs={"source": "invented", **(attrs or {})},
    )
    return data.transpose(*order)


def _coronal(**kwargs):
    """Return a coronal scan whose read and slice directions run downwards."""
    return _scan(
        read_idx=("z", 10 - 2.0 * np.arange(11)),
        phase_idx=("x", -6 + 1.0 * np.arange(13)),
        slice_idx=("y", 5 - 1.0 * np.arange(11)),
        **kwargs,
    )


def _axial(**kwargs):
    return _scan(
        read_idx=("x", -4 + 1.0 * np.arange(9)),
        phase_idx=("y", 3 - 0.5 * np.arange(13)),
        slice_idx=("z", -8 + 4.0 * np.arange(5)),
        **kwargs,
    )


@pytest.mark.parametrize("order", list(permutations(DIMS)))
@pytest.mark.parametrize("scan", [_coronal, _axial])
@pytest.mark.parametrize("dim", DIMS)
def test_every_pixel_lies_at_its_extent_position(scan, order, dim):
    data = scan(order=order)
    before = data.copy(deep=True)
    plane = compute_xyz_plane(data, **{dim: 2})

    assert isinstance(plane, XYZPlane)
    assert plane.origin == "lower"
    left, right, bottom, top = plane.extent
    assert left < right and bottom < top
    n_rows, n_columns = plane.data.shape
    # imshow with origin="lower" draws pixel (row, column) at this position.
    columns = left + (np.arange(n_columns) + 0.5) * (right - left) / n_columns
    rows = bottom + (np.arange(n_rows) + 0.5) * (top - bottom) / n_rows
    horizontal, vertical = plane.x_label[0], plane.y_label[0]
    assert horizontal < vertical
    position = {
        horizontal: columns[None, :],
        vertical: rows[:, None],
        plane.normal_coord: plane.position_mm,
    }
    # The value changes by 1 to 10000 per mm, so use the scaled tolerance.
    np.testing.assert_allclose(
        plane.data.values,
        np.broadcast_to(_position_value(**position), plane.data.shape),
        rtol=0,
        atol=POSITION_ATOL_MM * 10101,
    )
    assert plane.data.dtype == np.float32
    assert plane.data.attrs == data.attrs
    xr.testing.assert_identical(data, before)


def test_extent_reaches_half_a_voxel_beyond_the_outer_centres():
    plane = compute_xyz_plane(_coronal(), slice_idx=0)
    np.testing.assert_allclose(
        plane.extent, (-6.5, 6.5, -11, 11), rtol=0, atol=POSITION_ATOL_MM
    )
    assert (plane.x_label, plane.y_label) == ("x [mm]", "z [mm]")
    assert (plane.normal_coord, plane.position_mm) == ("y", 5.0)


@pytest.mark.parametrize("order", list(permutations(DIMS)))
def test_plane_equals_the_viewer_plane(order):
    data = _coronal(order=order)
    plane = compute_xyz_plane(data, slice_idx=3)
    state = PlotState()
    state.spatial.coordinate_mode = "xyz"
    cut = data.isel(slice_idx=3)
    oriented, dims = orient_xyz_slice(cut, list(cut.dims), state, geometry_data=data)
    extent, origin, x_label, y_label = xyz_spatial_extent(
        oriented, dims, geometry_data=data
    )
    xr.testing.assert_identical(plane.data, oriented)
    assert (list(plane.extent), plane.origin) == (extent, origin)
    assert (plane.x_label, plane.y_label) == (x_label, y_label)


@pytest.mark.parametrize("order", list(permutations(DIMS)))
def test_matching_slice_crosses_encoding_directions(order):
    coronal, axial = _coronal(order=order), _axial(order=order[::-1])
    # z = 4 mm is slice 3 of the axial scan and read index 3 of the coronal one.
    assert compute_matching_slice(axial, coronal, slice_idx=3) == {"read_idx": 3}
    assert compute_matching_slice(coronal, axial, read_idx=3) == {"slice_idx": 3}
    # y = 2 mm
    assert compute_matching_slice(coronal, axial, slice_idx=3) == {"phase_idx": 2}

    match = compute_matching_slice(axial, coronal, slice_idx=3)
    first = compute_xyz_plane(axial, slice_idx=3)
    second = compute_xyz_plane(coronal, **match)
    assert first.normal_coord == second.normal_coord == "z"
    assert first.position_mm == second.position_mm == 4.0
    assert (first.x_label, first.y_label) == (second.x_label, second.y_label)


def test_tie_returns_the_lower_index():
    reference = _axial()
    target = _coronal().isel(read_idx=slice(0, None, 2))
    # z = 4 mm lies between read positions 6 mm (index 1) and 2 mm (index 2).
    assert compute_matching_slice(reference, target, slice_idx=3) == {"read_idx": 1}


def test_match_ignores_other_dimensions_and_plane_rejects_them():
    data = _coronal().expand_dims(repetition_idx=4, echo_idx=1)
    assert compute_matching_slice(data, _axial(), slice_idx=3) == {"phase_idx": 2}
    assert compute_matching_slice(_axial(), data, slice_idx=3) == {"read_idx": 3}
    with pytest.raises(ValueError, match="repetition_idx"):
        compute_xyz_plane(data, slice_idx=3)
    plane = compute_xyz_plane(data.isel(repetition_idx=0), slice_idx=3)
    assert plane.data.ndim == 2


def test_single_slice_target_uses_its_thickness():
    target = _coronal(attrs={"slice_thickness_mm": 1.0}).isel(slice_idx=[5])
    # The target covers y = -0.5 to 0.5 mm.
    assert compute_matching_slice(_coronal(), target, slice_idx=5) == {"slice_idx": 0}
    with pytest.raises(ValueError, match="outside the slices"):
        compute_matching_slice(_coronal(), target, slice_idx=4)

    del target.attrs["slice_thickness_mm"]
    with pytest.raises(ValueError, match="slice_thickness_mm"):
        compute_matching_slice(_coronal(), target, slice_idx=5)
    # The image itself does not depend on the thickness.
    assert compute_xyz_plane(target, slice_idx=0).normal_coord == "y"


def test_image_across_a_single_slice_needs_its_thickness():
    data = _coronal().isel(slice_idx=[5])
    with pytest.raises(ValueError, match="voxel size along slice_idx"):
        compute_xyz_plane(data, read_idx=0)
    data.attrs["slice_thickness_mm"] = 3.0
    plane = compute_xyz_plane(data, read_idx=0)
    np.testing.assert_allclose(
        plane.extent, (-6.5, 6.5, -1.5, 1.5), rtol=0, atol=POSITION_ATOL_MM
    )


def test_slice_outside_the_target_raises():
    target = _axial().isel(slice_idx=slice(0, 3))  # z = -8, -4 and 0 mm
    assert compute_matching_slice(_coronal(), target, read_idx=4) == {"slice_idx": 2}
    with pytest.raises(ValueError, match="z = 4 mm, outside the slices"):
        compute_matching_slice(_coronal(), target, read_idx=3)


@pytest.mark.parametrize("dim", DIMS)
def test_tilted_plane_raises(dim):
    with pytest.raises(ValueError, match="tilted"):
        compute_xyz_plane(_coronal(tilt_deg=10), **{dim: 2})
    with pytest.raises(ValueError, match="tilted"):
        compute_matching_slice(_coronal(tilt_deg=10), _axial(), **{dim: 2})


def test_tilted_target_raises():
    with pytest.raises(ValueError, match="tilted"):
        compute_matching_slice(_coronal(), _axial(tilt_deg=10), slice_idx=5)


def test_tilt_below_half_a_voxel_is_accepted():
    # 1 degree moves the outer voxels of the 12 mm wide image by 0.2 mm.
    assert compute_xyz_plane(_coronal(tilt_deg=1), slice_idx=5).normal_coord == "y"


@pytest.mark.parametrize("selection", [{}, {"read_idx": 0, "slice_idx": 0}])
def test_exactly_one_index_is_required(selection):
    with pytest.raises(ValueError, match="exactly one"):
        compute_xyz_plane(_coronal(), **selection)
    with pytest.raises(ValueError, match="exactly one"):
        compute_matching_slice(_coronal(), _axial(), **selection)


@pytest.mark.parametrize("index", [-1, 11])
def test_index_outside_the_data_raises(index):
    with pytest.raises(IndexError, match="use 0 to 10"):
        compute_xyz_plane(_coronal(), slice_idx=index)
    with pytest.raises(IndexError, match="use 0 to 10"):
        compute_matching_slice(_coronal(), _axial(), slice_idx=index)


def test_unusable_inputs_name_the_problem():
    data = _coronal()
    with pytest.raises(TypeError, match="scan.scanner_data"):
        compute_matching_slice(data, None, slice_idx=0)
    with pytest.raises(TypeError, match="integer"):
        compute_xyz_plane(data, slice_idx=1.5)
    with pytest.raises(ValueError, match="no dimension slice_idx"):
        compute_xyz_plane(data.isel(slice_idx=0), read_idx=0)
    with pytest.raises(ValueError, match="no scanner coordinates"):
        compute_xyz_plane(data.drop_vars("y"), slice_idx=0)
    with pytest.raises(ValueError, match="not finite"):
        compute_xyz_plane(data.assign_coords(x=data.x * np.nan), slice_idx=0)


def test_matplotlib_draws_both_planes_at_their_positions():
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    anatomy = compute_xyz_plane(_axial(), slice_idx=3)
    overlay = compute_xyz_plane(_coronal(), read_idx=3)
    fig, ax = plt.subplots()
    try:
        for plane in (anatomy, overlay):
            ax.imshow(plane.data, extent=plane.extent, origin=plane.origin)
        ax.set(xlim=anatomy.extent[:2], ylim=anatomy.extent[2:])
        for image, plane in zip(ax.images, (anatomy, overlay), strict=True):
            assert tuple(image.get_extent()) == plane.extent
        assert ax.get_xlim() == anatomy.extent[:2]
        assert ax.get_ylim() == anatomy.extent[2:]
    finally:
        plt.close(fig)
