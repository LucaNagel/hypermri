"""Common dimension layout of the imaging reconstructions of one scan.

The raw reconstruction and the reconstruction of the scanner images (for
example the Bruker ``2dseq`` file) of one imaging scan share the dimensions
and the order of :data:`IMAGING_DIM_ORDER`, so that code and users can address
both alike.  :func:`to_imaging_layout` is the one owner of this layout, and
:meth:`hypermri.loading.experiment.MRIExperiment.reconstruct` applies it to the
raw and scanner reconstructions of a non-spectroscopic scan before storing
them. Direct Bruker scanner loading applies the same idempotent operation.

Multi-echo gradient-echo (MGE) results keep their echoes on ``echo_idx``.
:func:`echoes_to_acquisition` is the one conversion that moves them to the
spectroscopic ``acquisition_idx`` with time and frequency axes.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from hypermri.compatibility import assign_frequency_axis
from hypermri.reconstruction.axes import echo_axis_attrs

__all__ = [
    "IMAGING_DIM_LONG_NAMES",
    "IMAGING_DIM_ORDER",
    "echoes_to_acquisition",
    "to_imaging_layout",
]

IMAGING_DIM_ORDER = (
    "read_idx",
    "phase_idx",
    "slice_idx",
    "waterfat_idx",
    "inversion_idx",
    "echo_idx",
    "bvalue_idx",
    "channel_idx",
    "acquisition_idx",
    "repetition_idx",
)

#: ``long_name`` of the index coordinate of each nonspatial dimension of
#: :data:`IMAGING_DIM_ORDER`; viewers show it as the name of the dimension.
#: The spatial dimensions are left out: some reconstructions store
#: positions on them, which keep their own attributes.
IMAGING_DIM_LONG_NAMES = {
    "waterfat_idx": "Water/fat",
    "inversion_idx": "Inversion",
    "echo_idx": echo_axis_attrs("index")["long_name"],
    "bvalue_idx": "b-value",
    "channel_idx": "Channel",
    "acquisition_idx": "Acquisition point",
    "repetition_idx": "Repetition",
}


def _assign_time_coordinate(data, name, dimension, values):
    """Label a complete time axis in seconds without replacing declared labels."""
    if name in data.coords or dimension not in data.dims or values is None:
        return data
    times = np.asarray(values)
    size = data.sizes[dimension]
    if times.ndim != 1 or times.size < size:
        return data
    return data.assign_coords(
        {
            name: (
                dimension,
                times[:size],
                {
                    "unit": "s",
                    "long_name": (
                        "Frame acquisition time"
                        if name == "time"
                        else "Acquisition time"
                    ),
                    "description": (
                        "Time in seconds for each repetition/frame"
                        if name == "time"
                        else "Time in seconds for each acquisition point"
                    ),
                },
            )
        }
    )


def to_imaging_layout(
    data: xr.DataArray,
    *,
    sampling_time_s: np.ndarray | None = None,
    frame_time_s: np.ndarray | None = None,
) -> xr.DataArray:
    """Return ``data`` with the dimensions of :data:`IMAGING_DIM_ORDER`.

    Each dimension of :data:`IMAGING_DIM_ORDER` that ``data`` lacks is added
    with length 1 and the index coordinate ``[0]``.  The dimensions are then
    transposed to that order; dimensions outside the order keep their
    relative order and follow it. Existing nonspatial dimensions without
    coordinates receive integer index labels. A nonspatial coordinate
    without ``long_name`` attribute receives the one of
    :data:`IMAGING_DIM_LONG_NAMES`, for example ``"Repetition"`` for
    ``repetition_idx``; viewers show it as the name of the dimension. Optional
    complete time axes label acquired points and repetitions in seconds.
    Existing coordinates, coordinate values and attributes take precedence;
    data values and attributes are unchanged. The input is not modified.

    Parameters
    ----------
    data : xarray.DataArray
        Image-space reconstruction of an imaging scan with the spatial
        dimensions ``read_idx``, ``phase_idx`` and ``slice_idx``, in any
        order and with any further dimensions.
    sampling_time_s : numpy.ndarray, optional
        One-dimensional acquisition times in seconds. Used only when its length
        equals ``acquisition_idx``; readout times are not assigned to differently
        sized processed or echo axes. An existing ``acquisition_time_s`` wins.
    frame_time_s : numpy.ndarray, optional
        One-dimensional repetition times in seconds. A complete array labels
        ``time`` along ``repetition_idx``; surplus entries are ignored. Missing
        or short arrays do not create time coordinates. Existing ``time`` wins.

    Returns
    -------
    xarray.DataArray
        Array of the same values whose leading dimensions are
        ``read_idx``, ``phase_idx``, ``slice_idx``, ``waterfat_idx``,
        ``inversion_idx``, ``echo_idx``, ``bvalue_idx``, ``channel_idx``,
        ``acquisition_idx`` and ``repetition_idx``.  The values are a view of
        the input where xarray can provide one.

    Raises
    ------
    ValueError
        If ``data`` lacks one of the spatial dimensions ``read_idx``,
        ``phase_idx`` or ``slice_idx``.

    Examples
    --------
    >>> import numpy as np, xarray as xr
    >>> image = xr.DataArray(
    ...     np.zeros((2, 3, 4)), dims=("slice_idx", "read_idx", "phase_idx")
    ... )
    >>> to_imaging_layout(image).dims[:4]
    ('read_idx', 'phase_idx', 'slice_idx', 'waterfat_idx')
    """
    missing = [dim for dim in IMAGING_DIM_ORDER[:3] if dim not in data.dims]
    if missing:
        raise ValueError(
            "to_imaging_layout needs the dimensions read_idx, phase_idx and "
            f"slice_idx; {missing} missing from {data.dims}."
        )
    padded = data
    for dim in IMAGING_DIM_ORDER[3:]:
        if dim not in padded.dims:
            padded = padded.expand_dims({dim: np.arange(1)})
        elif dim not in padded.coords:
            padded = padded.assign_coords({dim: (dim, np.arange(padded.sizes[dim]))})
        coord = padded.coords[dim]
        if not coord.attrs.get("long_name"):
            # Keep the coordinate's own dimensions: multi-slice FAIR inversion
            # times are two-dimensional, (slice_idx, inversion_idx).
            attrs = {**coord.attrs, "long_name": IMAGING_DIM_LONG_NAMES[dim]}
            padded = padded.assign_coords({dim: (coord.dims, coord.values, attrs)})
    others = [dim for dim in data.dims if dim not in IMAGING_DIM_ORDER]
    sampling = None if sampling_time_s is None else np.asarray(sampling_time_s)
    if sampling is not None and sampling.ndim == 1:
        if sampling.size == padded.sizes["acquisition_idx"]:
            padded = _assign_time_coordinate(
                padded, "acquisition_time_s", "acquisition_idx", sampling
            )
    padded = _assign_time_coordinate(padded, "time", "repetition_idx", frame_time_s)
    return padded.transpose(*IMAGING_DIM_ORDER, *others)


def _echo_times_s(data: xr.DataArray) -> np.ndarray:
    """Return the echo times of ``data`` in seconds or raise ValueError."""
    coord = data.coords.get("echo_idx")
    unit = "" if coord is None else str(coord.attrs.get("unit", ""))
    if coord is None or unit not in ("s", "ms"):
        raise ValueError(
            "echoes_to_acquisition needs echo times on the echo_idx coordinate "
            f"with unit 's' or 'ms'; got unit {unit!r}. Reconstruct the MGE "
            "scan with hypermri so that its echoes are labelled with their times."
        )
    times = np.asarray(coord.values, dtype=float)
    return times / 1000.0 if unit == "ms" else times


def echoes_to_acquisition(
    data: xr.DataArray,
    *,
    freq_axis_hz: np.ndarray | None = None,
    freq_axis_ppm: np.ndarray | None = None,
) -> xr.DataArray:
    """Move the echoes of a multi-echo result from ``echo_idx`` to ``acquisition_idx``.

    Multi-echo gradient-echo (MGE) reconstructions store their echoes on
    ``echo_idx`` for relaxation and fat/water analysis. Spectroscopic analysis
    (FID and spectrum display, spectral fitting) treats the echo train as an
    FID sampled at the echo times and expects it on ``acquisition_idx``. This
    function performs that relabelling; the sample values are unchanged.

    Parameters
    ----------
    data : xarray.DataArray
        Result with an ``echo_idx`` dimension whose coordinate holds the echo
        times with ``attrs["unit"]`` ``'s'`` or ``'ms'``. A length-1
        ``acquisition_idx`` placeholder, as added by :func:`to_imaging_layout`,
        is removed. Not modified.
    freq_axis_hz : numpy.ndarray, optional
        Frequency axis in Hz, one value per echo, relative to the centre
        frequency. Defaults to ``data.attrs["freq_axis_hz"]`` when it has one
        value per echo, else to the shifted FFT frequencies of the echo
        spacing (the difference of the first two echo times).
    freq_axis_ppm : numpy.ndarray, optional
        Chemical-shift axis in ppm, one value per echo. Defaults to
        ``data.attrs["freq_axis_ppm"]`` when it has one value per echo;
        otherwise no ppm axis is attached.

    Returns
    -------
    xarray.DataArray
        The same values with ``echo_idx`` renamed to ``acquisition_idx`` at
        the same position. ``acquisition_idx`` and ``acquisition_time_s``
        hold the echo times in seconds (unit ``'s'``); ``freq_axis_hz`` and,
        if known, ``freq_axis_ppm`` are coordinates along ``acquisition_idx``.
        ``attrs["sampling_time_axis_s"]`` holds the echo times and
        ``attrs["spectral_source_dim"]`` is ``'echo_idx'``. The values are a
        view of the input where xarray can provide one.

    Raises
    ------
    ValueError
        If ``data`` has no ``echo_idx`` dimension, the echo coordinate has no
        time unit, or ``acquisition_idx`` already has more than one entry.

    Examples
    --------
    >>> import numpy as np, xarray as xr
    >>> echoes = xr.DataArray(
    ...     np.ones(4, dtype=complex), dims=["echo_idx"],
    ...     coords={"echo_idx": ("echo_idx", [1e-3, 2e-3, 3e-3, 4e-3], {"unit": "s"})},
    ... )
    >>> fid = echoes_to_acquisition(echoes)
    >>> fid.dims, fid.coords["freq_axis_hz"].values.tolist()
    (('acquisition_idx',), [-500.0, -250.0, 0.0, 250.0])
    """
    if "echo_idx" not in data.dims:
        raise ValueError(
            "echoes_to_acquisition needs an echo_idx dimension; got "
            f"{tuple(data.dims)}."
        )
    if "acquisition_idx" in data.dims:
        if data.sizes["acquisition_idx"] != 1:
            raise ValueError(
                "echoes_to_acquisition cannot replace an acquisition_idx with "
                f"{data.sizes['acquisition_idx']} entries; select one "
                "acquisition first."
            )
        data = data.isel(acquisition_idx=0, drop=True)
    times_s = _echo_times_s(data)
    n_echoes = times_s.size
    attrs = dict(data.attrs)

    def _matching(axis):
        if axis is None:
            return None
        values = np.asarray(axis, dtype=float).reshape(-1)
        return values if values.size == n_echoes else None

    hz = _matching(
        freq_axis_hz if freq_axis_hz is not None else attrs.get("freq_axis_hz")
    )
    if hz is None and n_echoes > 1:
        spacing_s = float(times_s[1] - times_s[0])
        if spacing_s > 0:
            hz = np.fft.fftshift(np.fft.fftfreq(n_echoes, d=spacing_s))
    ppm = _matching(
        freq_axis_ppm if freq_axis_ppm is not None else attrs.get("freq_axis_ppm")
    )
    for key in ("freq_axis_hz", "freq_axis_ppm"):
        attrs.pop(key, None)

    converted = data.drop_vars("echo_idx").rename({"echo_idx": "acquisition_idx"})
    converted = converted.assign_coords(
        acquisition_idx=("acquisition_idx", times_s, {"unit": "s"}),
        acquisition_time_s=("acquisition_idx", times_s, {"unit": "s"}),
    )
    attrs["sampling_time_axis_s"] = times_s
    attrs["spectral_source_dim"] = "echo_idx"
    converted.attrs = attrs
    converted = assign_frequency_axis(converted, hz, "Hz")
    return assign_frequency_axis(converted, ppm, "ppm")
