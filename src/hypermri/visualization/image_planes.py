"""Image planes of different scans, ready to overlay in matplotlib.

:func:`compute_matching_slice` finds the slice of one scan that shows the same
position as a slice of another scan. :func:`compute_xyz_plane` cuts a slice and
returns the image together with its ``extent`` for ``Axes.imshow``.

Both use only the scanner coordinates ``x``, ``y`` and ``z`` (mm) of the
voxels. The encoding directions and the stored order of ``read_idx``,
``phase_idx`` and ``slice_idx`` therefore do not matter. The geometry rules are
those of the viewer, in :mod:`hypermri.visualization.geometry`. This module
imports neither matplotlib nor widgets.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass

import numpy as np
import xarray as xr

from hypermri.utils.coordinates.grids import has_xyz_coordinates
from hypermri.utils.coordinates.transformations import _POSITION_ATOL_MM
from hypermri.visualization.geometry import (
    _orient_plane_to_xyz_axes,
    _position_outside_slice_fov,
    _slice_xyz_positions,
    _spatial_dim_resolution_mm,
    _target_plane_from_primary_xyz,
    _xyz_axis_coord_by_display_axis,
    _xyz_vector_for_dim,
    xyz_spatial_extent,
)

__all__ = ["XYZPlane", "compute_matching_slice", "compute_xyz_plane"]

_SPATIAL_DIMS = ("read_idx", "phase_idx", "slice_idx")


@dataclass(frozen=True, eq=False)
class XYZPlane:
    """One image plane and its position in scanner coordinates.

    Attributes
    ----------
    data : xarray.DataArray
        Two-dimensional image. Rows follow the vertical and columns the
        horizontal scanner axis, and both coordinates increase with the index.
        Values, dtype, attributes and coordinates are those of the input; the
        values may be a view of it.
    extent : tuple of float
        Outer voxel edges ``(left, right, bottom, top)`` in mm, for the
        ``extent`` argument of ``Axes.imshow``.
    origin : str
        Always ``"lower"``, for the ``origin`` argument of ``Axes.imshow``.
        ``extent`` is only correct together with it.
    x_label, y_label : str
        Axis labels with unit, for example ``"x [mm]"`` and ``"z [mm]"``.
    normal_coord : str
        Scanner axis perpendicular to the plane: ``"x"``, ``"y"`` or ``"z"``.
    position_mm : float
        Median position of the voxel centres along ``normal_coord`` in mm.
    """

    data: xr.DataArray
    extent: tuple[float, float, float, float]
    origin: str
    x_label: str
    y_label: str
    normal_coord: str
    position_mm: float


def compute_matching_slice(
    data: xr.DataArray,
    target: xr.DataArray,
    *,
    read_idx: int | None = None,
    phase_idx: int | None = None,
    slice_idx: int | None = None,
) -> dict[str, int]:
    """Find the slice of ``target`` closest to a slice of ``data``.

    The selected slice of ``data`` lies at one position along the scanner axis
    x, y or z perpendicular to it. The result names the dimension of ``target``
    that runs along this axis and the index whose position is closest.

    Parameters
    ----------
    data : xarray.DataArray
        Scan in which the slice is chosen, with the dimensions ``read_idx``,
        ``phase_idx`` and ``slice_idx`` in any order and the voxel-centre
        coordinates ``x``, ``y`` and ``z`` in mm. Other dimensions, such as
        ``repetition_idx``, do not affect the result.
    target : xarray.DataArray
        Scan in which the matching slice is searched; same requirements.
        Both scans must share one scanner frame, that is, the subject was not
        repositioned between them.
    read_idx, phase_idx, slice_idx : int or None, optional
        Zero-based index of the slice in ``data``. Give exactly one; its name
        is the dimension that is cut.

    Returns
    -------
    dict of str to int
        One dimension of ``target`` and its zero-based index, for example
        ``{"read_idx": 18}``. Use it as ``target.isel(match)`` or
        ``compute_xyz_plane(target, **match)``. If two slices are equally
        close, the lower index is returned, as in the viewer.

    Raises
    ------
    TypeError
        If an input is not a DataArray or the index is not an integer.
    ValueError
        If not exactly one index is given, a spatial dimension or the
        ``x``/``y``/``z`` coordinates are missing, a plane is tilted against
        the scanner axes (see :func:`compute_xyz_plane`), or the slice lies
        outside the range covered by ``target``.
    IndexError
        If the index is outside ``data``.

    Notes
    -----
    Slices are not interpolated. The remaining distance is at most half the
    slice spacing of ``target`` for evenly spaced slices; compare
    :attr:`XYZPlane.position_mm` of both planes to see it. The inputs are not
    modified and signal values are not used.

    Examples
    --------
    >>> match = compute_matching_slice(t2, b0_map, slice_idx=13)  # doctest: +SKIP
    >>> b0_slice = b0_map.isel(match)  # doctest: +SKIP
    """
    dim, index = _selected_slice(read_idx, phase_idx, slice_idx)
    _check_scan(data, "data")
    _check_scan(target, "target")
    # Positions do not depend on echoes, repetitions and the like.
    data = data.isel({d: 0 for d in data.dims if d not in _SPATIAL_DIMS})
    target = target.isel({d: 0 for d in target.dims if d not in _SPATIAL_DIMS})

    plane = _cut_plane(data, dim, index)
    matched = _target_plane_from_primary_xyz(
        plane.data,
        list(plane.data.dims),
        target,
        primary_data=data,
        primary_slicing_dim=dim,
    )
    if matched is None:
        raise ValueError(
            "compute_matching_slice: no dimension of target runs along scanner "
            f"axis {plane.normal_coord!r}. Check the x, y and z coordinates of "
            "target."
        )
    _, image_dims = matched
    target_dim = next(d for d in _SPATIAL_DIMS if d not in image_dims)
    # A target with a single slice needs no selection, so no index is returned.
    target_index = matched[0].get(target_dim, 0)

    target_plane = _cut_plane(target, target_dim, target_index)
    if target_plane.normal_coord != plane.normal_coord:
        raise ValueError(
            "compute_matching_slice: the planes are not parallel; the slice of "
            f"data is perpendicular to {plane.normal_coord!r}, the slice of "
            f"target to {target_plane.normal_coord!r}."
        )
    if target.sizes[target_dim] == 1:
        thickness = _voxel_size_mm(target, target_dim)
        distance = abs(plane.position_mm - target_plane.position_mm)
        outside = distance > thickness / 2 + _POSITION_ATOL_MM
    else:
        outside = _position_outside_slice_fov(
            plane.position_mm,
            _slice_xyz_positions(target, plane.normal_coord, target_dim),
        )
    if outside:
        raise ValueError(
            f"compute_matching_slice: {dim}={index} of data lies at "
            f"{plane.normal_coord} = {plane.position_mm:g} mm, outside the slices "
            f"of target; its closest slice, {target_dim}={target_index}, lies at "
            f"{target_plane.position_mm:g} mm. Choose a slice inside both scans."
        )
    return {target_dim: target_index}


def compute_xyz_plane(
    data: xr.DataArray,
    *,
    read_idx: int | None = None,
    phase_idx: int | None = None,
    slice_idx: int | None = None,
) -> XYZPlane:
    """Cut a slice and order it to match its scanner-space extent.

    The image is transposed and flipped where needed, so that image and extent
    always belong together. Like in the viewer, an axial plane shows x
    (horizontal) and y (vertical), a coronal plane x and z, and a sagittal
    plane y and z.

    Parameters
    ----------
    data : xarray.DataArray
        Scan with the dimensions ``read_idx``, ``phase_idx`` and ``slice_idx``
        in any order and the voxel-centre coordinates ``x``, ``y`` and ``z``
        in mm. Other dimensions must have length one; they are removed.
    read_idx, phase_idx, slice_idx : int or None, optional
        Zero-based index of the slice. Give exactly one; its name is the
        dimension that is cut.

    Returns
    -------
    XYZPlane
        Image, extent in mm, origin, axis labels and slice position.

    Raises
    ------
    TypeError
        If ``data`` is not a DataArray or the index is not an integer.
    ValueError
        If not exactly one index is given, a spatial dimension or the
        ``x``/``y``/``z`` coordinates are missing or not finite, another
        dimension is longer than one, the size of a single voxel is unknown,
        or the plane is tilted. A plane counts as tilted when a scanner
        coordinate that should be constant along a row, a column or the whole
        plane changes by more than half a voxel. An extent cannot describe
        such a plane.
    IndexError
        If the index is outside ``data``.

    Notes
    -----
    Values are neither interpolated nor converted, and the input is not
    modified. The extent reaches half a voxel beyond the outer voxel centres.

    ``Axes.imshow`` sets the axis limits to the image drawn last. To keep the
    field of view of the background image, set the limits from its extent
    after drawing the overlay, as in the example.

    Examples
    --------
    Show a field map on an anatomical slice:

    >>> anatomy = compute_xyz_plane(t2, slice_idx=13)  # doctest: +SKIP
    >>> match = compute_matching_slice(t2, b0_map, slice_idx=13)  # doctest: +SKIP
    >>> overlay = compute_xyz_plane(b0_map, **match)  # doctest: +SKIP
    >>> ax.imshow(abs(anatomy.data), cmap="gray",
    ...           extent=anatomy.extent, origin=anatomy.origin)  # doctest: +SKIP
    >>> ax.imshow(overlay.data, alpha=0.4,
    ...           extent=overlay.extent, origin=overlay.origin)  # doctest: +SKIP
    >>> ax.set(xlim=anatomy.extent[:2], ylim=anatomy.extent[2:])  # doctest: +SKIP
    """
    dim, index = _selected_slice(read_idx, phase_idx, slice_idx)
    _check_scan(data, "data")
    other_dims = [d for d in data.dims if d not in _SPATIAL_DIMS]
    long_dims = {d: data.sizes[d] for d in other_dims if data.sizes[d] != 1}
    if long_dims:
        raise ValueError(
            "compute_xyz_plane: data must have one value per voxel, but also has "
            f"the dimensions {long_dims}. Select one index or reduce them first, "
            f"for example data.isel({next(iter(long_dims))}=0)."
        )
    return _cut_plane(data.isel({d: 0 for d in other_dims}), dim, index)


def _selected_slice(
    read_idx: int | None, phase_idx: int | None, slice_idx: int | None
) -> tuple[str, int]:
    """Return the one dimension and index the caller has chosen."""
    given = {
        dim: index
        for dim, index in zip(
            _SPATIAL_DIMS, (read_idx, phase_idx, slice_idx), strict=True
        )
        if index is not None
    }
    if len(given) != 1:
        raise ValueError(
            "Give exactly one of read_idx, phase_idx and slice_idx to choose the "
            f"slice; got {given or 'none'}."
        )
    dim, index = next(iter(given.items()))
    try:
        return dim, operator.index(index)
    except TypeError:
        raise TypeError(f"{dim} must be an integer index, got {index!r}.") from None


def _check_scan(data: xr.DataArray, name: str) -> None:
    """Raise unless ``data`` has the spatial dimensions and x, y and z."""
    if not isinstance(data, xr.DataArray):
        raise TypeError(
            f"{name} must be an xarray.DataArray, got {type(data).__name__}. Pass "
            "the array of a scan, for example scan.scanner_data."
        )
    missing = [dim for dim in _SPATIAL_DIMS if dim not in data.dims]
    if missing:
        raise ValueError(
            f"{name} has no dimension {', '.join(missing)}; its dimensions are "
            f"{data.dims}. Pass the array before selecting or squeezing slices."
        )
    if not has_xyz_coordinates(data):
        raise ValueError(
            f"{name} has no scanner coordinates x, y and z. Add them with "
            "hypermri.utils.coordinates.assign_xyz_coordinates(data, scan=scan)."
        )


def _voxel_size_mm(data: xr.DataArray, dim: str) -> float:
    """Return the voxel spacing along ``dim``, or the stored size of one voxel."""
    if data.sizes[dim] > 1:
        step = _xyz_vector_for_dim(data, dim)
        size = None if step is None else float(np.linalg.norm(step))
    else:
        size = _spatial_dim_resolution_mm(data, dim)
    if size is None:
        raise ValueError(
            f"The voxel size along {dim} is unknown. With a single voxel it is "
            f"read from data[{dim!r}].attrs['resolution_mm'] or, for slice_idx, "
            "from data.attrs['slice_thickness_mm']."
        )
    return size


def _cut_plane(data: xr.DataArray, dim: str, index: int) -> XYZPlane:
    """Cut, orient and check one plane of a purely spatial array."""
    if not 0 <= index < data.sizes[dim]:
        raise IndexError(
            f"{dim}={index} is outside the data; use 0 to {data.sizes[dim] - 1}."
        )
    cut = data.isel({dim: index})
    if not all(np.all(np.isfinite(cut[coord])) for coord in ("x", "y", "z")):
        raise ValueError(f"The x, y or z coordinates of {dim}={index} are not finite.")

    image_dims = [d for d in data.dims if d != dim]
    plane, image_dims = _orient_plane_to_xyz_axes(cut, image_dims, geometry_data=data)
    axes = _xyz_axis_coord_by_display_axis(plane, image_dims, geometry_data=data)
    bounds = xyz_spatial_extent(plane, image_dims, geometry_data=data)
    if axes is None or bounds is None:
        raise ValueError(
            f"The scanner axes of {dim}={index} cannot be determined from its x, y "
            "and z coordinates."
        )

    vertical, horizontal = axes
    normal = next(coord for coord in ("x", "y", "z") if coord not in axes)
    row_dim, column_dim = image_dims
    # Each scanner coordinate may vary along its own image dimension only.
    for coord, own_dim, constant_dims in (
        (vertical, row_dim, [column_dim]),
        (horizontal, column_dim, [row_dim]),
        (normal, dim, image_dims),
    ):
        positions = plane[coord]
        change = float(
            (positions.max(constant_dims) - positions.min(constant_dims)).max()
        )
        # A single slice of unknown thickness still has a valid extent.
        if own_dim == dim and data.sizes[dim] == 1:
            size = _spatial_dim_resolution_mm(data, dim) or 0.0
        else:
            size = _voxel_size_mm(data, own_dim)
        if change > size / 2 + _POSITION_ATOL_MM:
            raise ValueError(
                f"The plane {dim}={index} is tilted against the scanner axes: "
                f"{coord} changes by {change:.3g} mm where it should be constant, "
                "more than half a voxel. An extent cannot describe this plane; "
                "resample the data to a grid along x, y and z first."
            )

    extent, origin, x_label, y_label = bounds
    return XYZPlane(
        data=plane,
        extent=tuple(extent),
        origin=origin,
        x_label=x_label,
        y_label=y_label,
        normal_coord=normal,
        position_mm=float(np.median(plane[normal])),
    )
