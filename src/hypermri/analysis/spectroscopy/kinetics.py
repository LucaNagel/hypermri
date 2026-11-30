"""Metabolite time-curve areas and their lactate-to-pyruvate ratio.

:func:`calculate_auc_ratio` integrates the pyruvate and lactate signal of a
region of interest (ROI) over time and corrects the positive offset that noise
adds to magnitude data. :func:`plot_auc_ratio` draws its result with
Matplotlib. :func:`calculate_pyruvate_to_lactate_auc` is the plain ratio of two
already reduced curves without any noise correction.

Notes
-----
The magnitude ``M = |S + n|`` of a signal ``S`` with complex Gaussian noise of
standard deviation ``sigma`` per quadrature follows a Rice distribution. Its
mean is not ``S`` but approaches ``sigma * sqrt(pi / 2)`` (about
``1.25 * sigma``) where there is no signal and ``S`` only at high
signal-to-noise ratio. Summing magnitudes over many frames therefore adds an
offset that depends on the signal itself, and subtracting one constant noise
floor removes it only from frames without signal. Low-SNR lactate is
underestimated and the area ratio is biased. Both methods of
:func:`calculate_auc_ratio` invert the Rice mean instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import xarray as xr
from scipy.special import i0e, i1e

from ..anatomical.masks import extract_masked_data

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = [
    "AUC_RATIO_METHODS",
    "calculate_auc_ratio",
    "calculate_pyruvate_to_lactate_auc",
    "plot_auc_ratio",
    "rice_mean",
    "invert_rice_mean",
]

#: Methods of :func:`calculate_auc_ratio`.
AUC_RATIO_METHODS = ("phase_aligned", "magnitude")

#: Metabolite order along the ``metabolite`` dimension of the result.
_METABOLITES = ("pyruvate", "lactate")

#: Signal-to-noise ratio up to which the Rice mean is inverted from a table;
#: above it the asymptotic expansion ``E[M] = S + sigma**2 / (2 S)`` is used.
#: At SNR 40 the expansion differs from the exact mean by less than 1e-6 sigma.
_RICE_TABLE_MAX_SNR = 40.0
_RICE_TABLE_POINTS = 40001


def calculate_pyruvate_to_lactate_auc(lactate_timecurve, pyruvate_timecurve):
    """Calculate the ratio of discrete lactate and pyruvate signal sums.

    Parameters
    ----------
    lactate_timecurve, pyruvate_timecurve : array_like
        Signals in compatible amplitude units, sampled at the same uniform
        intervals. Each array is summed over all axes; no time integration or
        baseline subtraction is performed.

    Returns
    -------
    numpy scalar
        Dimensionless lactate/pyruvate ratio in NumPy accumulation precision.
        Zero pyruvate sum retains NumPy's inf/NaN behavior. Evaluation is eager,
        deterministic and does not mutate either curve.

    See Also
    --------
    calculate_auc_ratio : Ratio of ROI areas with noise-bias correction.
    """
    pyruvate_auc = np.sum(pyruvate_timecurve)
    lactate_auc = np.sum(lactate_timecurve)
    lac_pyr = lactate_auc / pyruvate_auc

    return lac_pyr


def rice_mean(snr):
    """Mean magnitude of a Rice-distributed signal, in units of the noise sigma.

    Parameters
    ----------
    snr : array_like
        True signal amplitude divided by the noise standard deviation per
        quadrature (real or imaginary part). Must be non-negative.

    Returns
    -------
    numpy.ndarray
        ``E[|S + n|] / sigma`` in float64, with the shape of ``snr``. It equals
        ``sqrt(pi / 2)`` (about 1.2533) at zero signal and approaches ``snr``
        at high signal-to-noise ratio.

    Notes
    -----
    ``E[M] = sigma * sqrt(pi/2) * L_{1/2}(-snr**2 / 2)`` with the Laguerre
    function ``L_{1/2}``, written with exponentially scaled Bessel functions
    so that it stays finite at high SNR.

    Examples
    --------
    >>> float(rice_mean(0.0))
    1.2533141373155001
    """
    snr = np.asarray(snr, dtype=np.float64)
    half = snr**2 / 4.0
    return np.sqrt(np.pi / 2.0) * (
        (1.0 + 2.0 * half) * i0e(half) + 2.0 * half * i1e(half)
    )


def invert_rice_mean(mean_magnitude):
    """Signal-to-noise ratio whose Rice mean is the given mean magnitude.

    Inverse of :func:`rice_mean`. A mean magnitude at or below the pure-noise
    value ``sqrt(pi / 2)`` gives zero signal.

    Parameters
    ----------
    mean_magnitude : array_like
        Mean (or expected) magnitude divided by the noise standard deviation
        per quadrature. Non-finite values stay non-finite.

    Returns
    -------
    numpy.ndarray
        Estimated ``S / sigma`` in float64, non-negative, with the shape of
        ``mean_magnitude``. Accurate to better than 1e-5 within the table range
        (SNR up to 40) and to better than 1e-6 above it.

    Examples
    --------
    >>> round(float(invert_rice_mean(rice_mean(3.0))), 6)
    3.0
    """
    mean_magnitude = np.asarray(mean_magnitude, dtype=np.float64)
    snr_grid = np.linspace(0.0, _RICE_TABLE_MAX_SNR, _RICE_TABLE_POINTS)
    mean_grid = rice_mean(snr_grid)
    table = np.interp(mean_magnitude, mean_grid, snr_grid, left=0.0)
    # Above the table, invert E[M] = S + 1/(2 S) (sigma units) for S.
    high = mean_magnitude > mean_grid[-1]
    with np.errstate(invalid="ignore"):
        asymptotic = 0.5 * (
            mean_magnitude + np.sqrt(np.maximum(mean_magnitude**2 - 2.0, 0.0))
        )
    return np.where(high, asymptotic, table)


def _noise_sigma_value(noise_sigma: float | xr.DataArray) -> float:
    values = np.asarray(
        noise_sigma.values if isinstance(noise_sigma, xr.DataArray) else noise_sigma
    )
    if values.size != 1 or np.iscomplexobj(values):
        raise ValueError(
            "calculate_auc_ratio noise_sigma must be one real value, the noise "
            "standard deviation per quadrature (for example from "
            "estimate_noise(..., method='noise_frames')); got shape "
            f"{values.shape}."
        )
    sigma = float(values.reshape(()))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(
            f"calculate_auc_ratio noise_sigma must be finite and positive; got {sigma}."
        )
    return sigma


def _check_curve_inputs(
    pyruvate: xr.DataArray,
    lactate: xr.DataArray,
    mask: xr.DataArray,
    *,
    method: str,
    time_dim: str,
) -> tuple[str, ...]:
    if method not in AUC_RATIO_METHODS:
        raise ValueError(
            f"calculate_auc_ratio method {method!r} is unsupported; use one of "
            f"{AUC_RATIO_METHODS}."
        )
    for name, data in (("pyruvate", pyruvate), ("lactate", lactate)):
        if not isinstance(data, xr.DataArray):
            raise TypeError(
                f"calculate_auc_ratio {name} must be an xarray.DataArray; "
                f"got {type(data).__name__}."
            )
        if time_dim not in data.dims:
            raise ValueError(
                f"calculate_auc_ratio {name} has no time dimension {time_dim!r}; "
                f"its dimensions are {data.dims}. Pass time_dim=..."
            )
        if method == "phase_aligned" and not np.iscomplexobj(data):
            raise TypeError(
                f"calculate_auc_ratio method='phase_aligned' needs complex {name} "
                "data; use method='magnitude' for magnitude images."
            )
    if not isinstance(mask, xr.DataArray):
        raise TypeError(
            "calculate_auc_ratio mask must be an xarray.DataArray on the data grid, "
            "for example one variable of MRIExperiment.project_masks_to(...)."
        )
    if dict(pyruvate.sizes) != dict(lactate.sizes):
        raise ValueError(
            "calculate_auc_ratio pyruvate and lactate must have the same dimensions "
            f"and sizes; got {dict(pyruvate.sizes)} and {dict(lactate.sizes)}."
        )
    spatial_dims = tuple(dim for dim in pyruvate.dims if dim != time_dim)
    for dim in mask.dims:
        if dim not in spatial_dims:
            raise ValueError(
                f"calculate_auc_ratio mask dimension {dim!r} is not a spatial "
                f"dimension of the data {spatial_dims}."
            )
    unmasked = [dim for dim in spatial_dims if dim not in mask.dims]
    extra = [dim for dim in unmasked if pyruvate.sizes[dim] > 1]
    if extra:
        raise ValueError(
            f"calculate_auc_ratio data dimensions {extra} are neither the time "
            "dimension nor covered by the mask; select or combine them first "
            "(for example .isel(channel_idx=0))."
        )
    return spatial_dims


def _drop_singleton_dims(
    pyruvate: xr.DataArray,
    lactate: xr.DataArray,
    mask: xr.DataArray,
    spatial_dims: tuple[str, ...],
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, tuple[str, ...]]:
    """Remove length-1 data dimensions that the mask does not cover.

    Reconstructions keep length-1 axes such as ``echo_idx``; a squeezed mask
    carries them only as scalar coordinates. Neither form changes the ROI, so
    both are removed before the grids are compared.
    """
    singleton = [dim for dim in spatial_dims if dim not in mask.dims]
    pyruvate = pyruvate.squeeze(singleton, drop=True)
    lactate = lactate.squeeze(singleton, drop=True)
    mask = mask.drop_vars(
        [name for name in singleton if name in mask.coords and not mask[name].dims]
    )
    return (
        pyruvate,
        lactate,
        mask,
        tuple(dim for dim in spatial_dims if dim not in singleton),
    )


def _roi_weights(
    mask: xr.DataArray,
    pyruvate: xr.DataArray,
    lactate: xr.DataArray,
    spatial_dims: tuple[str, ...],
) -> xr.DataArray:
    """Return validated float64 ROI weights broadcast to the spatial grid."""
    template = pyruvate.isel(
        {dim: 0 for dim in pyruvate.dims if dim not in spatial_dims}, drop=True
    )
    # extract_masked_data validates the mask grid against the data grid.
    weights = extract_masked_data(
        xr.ones_like(template, dtype=np.float64),
        mask,
        spatial_dims=spatial_dims,
    )
    inside = weights > 0
    if not bool(inside.any()):
        raise ValueError("calculate_auc_ratio mask has no voxel with positive weight.")
    for name, data in (("pyruvate", pyruvate), ("lactate", lactate)):
        time_dims = [dim for dim in data.dims if dim not in spatial_dims]
        finite = np.isfinite(data).all(dim=time_dims)
        if bool((inside & ~finite).any()):
            raise ValueError(
                f"calculate_auc_ratio {name} has non-finite samples inside the mask. "
                "Pass the unmasked reconstruction, not the output of apply_mask_to "
                "with fill_value=np.nan; the mask is applied here."
            )
    return weights


def _weighted_roi_mean(
    values: xr.DataArray, weights: xr.DataArray, spatial_dims: tuple[str, ...]
) -> xr.DataArray:
    return extract_masked_data(
        values, weights, reduction="mean", spatial_dims=spatial_dims
    )


def _metabolite_curves(
    data: xr.DataArray,
    weights: xr.DataArray,
    *,
    spatial_dims: tuple[str, ...],
    time_dim: str,
    method: str,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return magnitude curve, method curve and bias-corrected area."""
    magnitude_curve = _weighted_roi_mean(abs(data), weights, spatial_dims)
    magnitude_curve = np.asarray(magnitude_curve.transpose(time_dim).values)
    frame_count = data.sizes[time_dim]
    if method == "magnitude":
        signal_curve = sigma * invert_rice_mean(magnitude_curve / sigma)
        return magnitude_curve, signal_curve, float(signal_curve.sum())

    # Per voxel, the phase of the time integral aligns all frames to the real axis.
    time_integral = data.sum(dim=time_dim)
    rotation = time_integral.copy(data=np.exp(-1j * np.angle(time_integral.values)))
    aligned = (data * rotation).real
    signal_curve = _weighted_roi_mean(aligned, weights, spatial_dims)
    signal_curve = np.asarray(signal_curve.transpose(time_dim).values)
    # The ROI mean of |time integral| is Rice distributed with sigma*sqrt(n).
    integral_sigma = sigma * np.sqrt(frame_count)
    integral_magnitude = float(
        _weighted_roi_mean(abs(time_integral), weights, spatial_dims).values
    )
    area = integral_sigma * float(invert_rice_mean(integral_magnitude / integral_sigma))
    return magnitude_curve, signal_curve, area


def _shared_time_coordinate(
    pyruvate: xr.DataArray, lactate: xr.DataArray, time_dim: str
) -> xr.DataArray | None:
    times = []
    for data in (pyruvate, lactate):
        coord = data.coords.get("time")
        if coord is None or coord.dims != (time_dim,):
            return None
        times.append(np.asarray(coord.values, dtype=np.float64))
    return xr.DataArray(
        np.stack(times),
        dims=("metabolite", time_dim),
        attrs=dict(pyruvate.coords["time"].attrs),
    )


def calculate_auc_ratio(
    pyruvate: xr.DataArray,
    lactate: xr.DataArray,
    mask: xr.DataArray,
    noise_sigma: float | xr.DataArray,
    *,
    method: Literal["phase_aligned", "magnitude"] = "phase_aligned",
    time_dim: str = "repetition_idx",
    plot: bool = False,
) -> xr.Dataset:
    """Calculate the lactate-to-pyruvate area ratio of an ROI, corrected for noise.

    The area under each metabolite curve (AUC) is the sum over frames of the
    mask-weighted ROI mean signal. On magnitude data, noise adds a positive
    offset to this sum that depends on the signal itself (see the module
    notes), so subtracting one constant background is not enough. Both
    methods correct it from the noise standard deviation:

    ``"phase_aligned"`` (complex data)
        Each voxel's frames are rotated by the phase of their complex sum over
        time and the real parts are averaged over the ROI. The area is the ROI
        mean of the magnitude of each voxel's time integral, corrected for its
        Rice bias with noise ``sigma * sqrt(n_frames)``. The time integral has
        a much higher SNR than a single frame, so the correction is accurate
        down to low lactate SNR.
    ``"magnitude"`` (complex or magnitude data)
        For each frame, the ROI mean magnitude is converted to the signal
        amplitude whose Rice mean it is (:func:`invert_rice_mean`), and these
        values are summed. Nearly unbiased at high SNR; at a lactate SNR per
        voxel and frame below about 1 the area and ratio stay too high.

    Parameters
    ----------
    pyruvate, lactate : xarray.DataArray
        Reconstructed image series of each metabolite on the same grid, with
        the time dimension ``time_dim`` and the spatial dimensions of ``mask``;
        other dimensions must have size 1. Complex values for
        ``"phase_aligned"``; magnitudes or complex values for
        ``"magnitude"``. Signal units are kept in the result. For interleaved
        acquisitions select the frames of each metabolite, for example
        ``data.isel(repetition_idx=slice(0, None, 2))``. Samples inside the
        mask must be finite. Not modified.
    mask : xarray.DataArray
        ROI weights in ``[0, 1]`` on the data grid, for example
        ``t2_ax.project_masks_to(bssfp, "Kidney_Left")["Kidney_Left"]``.
        Fractional weights give a weighted mean; a binary mask (``threshold``
        in the projection) gives a plain mean of the selected voxels. Both
        metabolites use the same weights.
    noise_sigma : float or xarray.DataArray
        Noise standard deviation per quadrature (real or imaginary part) of a
        single voxel and frame, in the signal units. Estimate it from frames
        before the bolus arrives or from a region without signal, for example
        with :func:`~hypermri.analysis.spectroscopy.estimate_noise` and
        ``method="noise_frames"`` or ``"outside_object"``.
    method : {"phase_aligned", "magnitude"}, default "phase_aligned"
        Noise-bias correction, see above.
    time_dim : str, default "repetition_idx"
        Dimension of the frames. Both inputs need the same number of frames.
    plot : bool, default False
        Also draw the result with :func:`plot_auc_ratio`.

    Returns
    -------
    xarray.Dataset
        Dimensions ``metabolite`` (``"pyruvate"``, ``"lactate"``) and
        ``time_dim`` (frame index from 0). A ``time`` coordinate
        ``(metabolite, time_dim)`` is kept when both inputs have a 1-D
        ``time`` coordinate along ``time_dim``. Variables:

        ``magnitude_curve`` (metabolite, time_dim)
            Weighted ROI mean of the magnitude, without correction.
        ``signal_curve`` (metabolite, time_dim)
            ``"magnitude"``: Rice-corrected ROI mean magnitude, whose sum is
            ``auc``. ``"phase_aligned"``: ROI mean of the phase-aligned real
            part. Its sum still includes the bias of the phase estimate
            (about ``1.25 * sigma * sqrt(n_frames)`` for a voxel without
            signal); ``auc`` removes it.
        ``auc`` (metabolite)
            Noise-corrected area: sum over frames in signal units. Multiply by
            the frame interval for an integral in signal units times seconds;
            the ratio does not change.
        ``auc_std`` (metabolite)
            Approximate standard deviation of ``auc`` from noise,
            ``sigma * sqrt(n_frames / n_effective)``. Exact for the high-SNR
            limit and independent voxels; reconstruction steps that correlate
            neighbouring voxels (zero filling, k-space filters) increase it.
        ``uncorrected_auc`` (metabolite)
            Sum of ``magnitude_curve``, the area without noise correction.
        ``auc_ratio``, ``auc_ratio_std``
            Lactate/pyruvate ratio of ``auc`` and its first-order uncertainty
            from ``auc_std`` (both areas independent).
        ``uncorrected_auc_ratio``
            Ratio of ``uncorrected_auc``.

        Attributes: ``method``, ``noise_sigma_quadrature``, ``frame_count``,
        ``roi_weight_sum`` (sum of mask weights), ``effective_voxel_count``
        (``(sum w)**2 / sum w**2``), ``mask_name`` and ``units`` (from the
        pyruvate input, if present).

    Raises
    ------
    TypeError
        If inputs are not DataArrays, or ``"phase_aligned"`` gets real data.
    ValueError
        If the method is unknown, dimensions or sizes do not match, the mask is
        empty, samples inside the mask are not finite, or ``noise_sigma`` is not
        one finite positive value.
    ImportError
        If ``plot=True`` and Matplotlib is not installed.

    See Also
    --------
    plot_auc_ratio : Draw the curves and cumulative areas of the result.
    rice_mean, invert_rice_mean : The noise-bias model.

    Notes
    -----
    Both methods assume Gaussian noise with the same ``sigma`` in all voxels
    and frames, and ``"phase_aligned"`` assumes that the phase of each voxel
    and metabolite does not change over time. A phase drift lowers the
    phase-aligned areas; compare ``signal_curve`` with ``magnitude_curve`` of
    pyruvate, where the SNR is high and both should agree. The Rice correction
    is exact for an ROI with the same signal in every voxel and remains a good
    approximation for moderately different voxels.

    The ROI ratio of sums is the mean of the voxel ratios weighted by their
    pyruvate signal. Voxels at the ROI border that contain vessels (high
    pyruvate, low lactate) therefore lower the ratio. Comparing the result for
    several projection thresholds shows whether such partial volume matters.

    Deterministic and eager; the inputs are not modified.

    Examples
    --------
    ::

        from hypermri.analysis.spectroscopy import (
            calculate_auc_ratio,
            estimate_noise,
        )

        data = bssfp.data.squeeze()
        pyruvate = data.isel(repetition_idx=slice(0, None, 2))
        lactate = data.isel(repetition_idx=slice(1, None, 2))
        kidney = t2_ax.project_masks_to(bssfp, "Kidney_Left", threshold=0.5)
        sigma = estimate_noise(
            data,
            method="noise_frames",
            selection=list(range(10)),  # frames before the bolus
            selection_dim="repetition_idx",
        )
        result = calculate_auc_ratio(
            pyruvate, lactate, kidney["Kidney_Left"], sigma, plot=True
        )
        float(result["auc_ratio"])
    """
    spatial_dims = _check_curve_inputs(
        pyruvate, lactate, mask, method=method, time_dim=time_dim
    )
    pyruvate, lactate, mask, spatial_dims = _drop_singleton_dims(
        pyruvate, lactate, mask, spatial_dims
    )
    sigma = _noise_sigma_value(noise_sigma)
    weights = _roi_weights(mask, pyruvate, lactate, spatial_dims)
    weight_sum = float(weights.sum())
    effective_voxels = weight_sum**2 / float((weights**2).sum())
    frame_count = int(pyruvate.sizes[time_dim])

    magnitude_curves, signal_curves, areas = [], [], []
    for data in (pyruvate, lactate):
        magnitude_curve, signal_curve, area = _metabolite_curves(
            data,
            weights,
            spatial_dims=spatial_dims,
            time_dim=time_dim,
            method=method,
            sigma=sigma,
        )
        magnitude_curves.append(magnitude_curve)
        signal_curves.append(signal_curve)
        areas.append(area)

    areas = np.asarray(areas)
    area_std = np.full(2, sigma * np.sqrt(frame_count / effective_voxels))
    uncorrected = np.asarray([curve.sum() for curve in magnitude_curves])
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = areas[1] / areas[0]
        ratio_std = abs(ratio) * np.sqrt(
            (area_std[1] / areas[1]) ** 2 + (area_std[0] / areas[0]) ** 2
        )
        uncorrected_ratio = uncorrected[1] / uncorrected[0]

    curve_dims = ("metabolite", time_dim)
    coords: dict[str, object] = {
        "metabolite": list(_METABOLITES),
        time_dim: np.arange(frame_count),
    }
    time_coordinate = _shared_time_coordinate(pyruvate, lactate, time_dim)
    if time_coordinate is not None:
        coords["time"] = time_coordinate
    units = pyruvate.attrs.get("units", pyruvate.attrs.get("unit"))
    signal_attrs = {"units": units} if units is not None else {}
    result = xr.Dataset(
        {
            "magnitude_curve": (curve_dims, np.stack(magnitude_curves), signal_attrs),
            "signal_curve": (curve_dims, np.stack(signal_curves), signal_attrs),
            "auc": ("metabolite", areas, signal_attrs),
            "auc_std": ("metabolite", area_std, signal_attrs),
            "uncorrected_auc": ("metabolite", uncorrected, signal_attrs),
            "auc_ratio": ((), ratio),
            "auc_ratio_std": ((), ratio_std),
            "uncorrected_auc_ratio": ((), uncorrected_ratio),
        },
        coords=coords,
        attrs={
            "method": method,
            "noise_sigma_quadrature": sigma,
            "frame_count": frame_count,
            "roi_weight_sum": weight_sum,
            "effective_voxel_count": effective_voxels,
            "mask_name": str(mask.name) if mask.name is not None else "",
        },
    )
    if units is not None:
        result.attrs["units"] = units
    if plot:
        import matplotlib.pyplot as plt

        plot_auc_ratio(result)
        plt.show()
    return result


def plot_auc_ratio(
    result: xr.Dataset,
    *,
    axes: tuple[Axes, Axes] | None = None,
    title: str | None = None,
) -> Figure:
    """Draw the ROI curves and cumulative areas of :func:`calculate_auc_ratio`.

    The left panel shows, per metabolite, the uncorrected ROI mean magnitude
    (dashed) and the curve of the chosen method (solid), with the mean
    magnitude of pure noise, ``sqrt(pi/2) * sigma``, as a dotted line. The
    right panel shows the cumulative sum of the method curve and the
    corrected and uncorrected area ratios in the legend. Only draws; all
    values come from ``result``.

    Parameters
    ----------
    result : xarray.Dataset
        Return value of :func:`calculate_auc_ratio`. Not modified.
    axes : tuple of two matplotlib Axes, optional
        Axes for the curves and the cumulative areas. A new figure of two
        panels is created if omitted.
    title : str, optional
        Figure title. Defaults to the mask name and method.

    Returns
    -------
    matplotlib.figure.Figure
        Figure that holds the axes. It is not shown; call
        ``matplotlib.pyplot.show()`` or save it.

    Raises
    ------
    ImportError
        If Matplotlib is not installed.
    KeyError
        If ``result`` lacks a variable of :func:`calculate_auc_ratio`.
    """
    import matplotlib.pyplot as plt

    if axes is None:
        figure, (curve_ax, area_ax) = plt.subplots(1, 2, figsize=(11.0, 4.0))
    else:
        curve_ax, area_ax = axes
        figure = curve_ax.figure

    time_dim = result["signal_curve"].dims[1]
    has_time = "time" in result.coords
    colors = {"pyruvate": "tab:blue", "lactate": "tab:red"}
    method = result.attrs.get("method", "")
    for metabolite in result["metabolite"].values:
        selected = result.sel(metabolite=metabolite)
        x = selected["time"].values if has_time else selected[time_dim].values
        color = colors.get(str(metabolite))
        curve_ax.plot(
            x,
            selected["magnitude_curve"].values,
            linestyle="--",
            color=color,
            alpha=0.6,
            label=f"{metabolite}, magnitude",
        )
        curve_ax.plot(
            x,
            selected["signal_curve"].values,
            color=color,
            label=f"{metabolite}, {method}",
        )
        area_ax.plot(
            x,
            np.cumsum(selected["signal_curve"].values),
            color=color,
            label=(
                f"{metabolite}: AUC {float(selected['auc']):.4g}"
                f" ± {float(selected['auc_std']):.2g}"
            ),
        )
    sigma = result.attrs.get("noise_sigma_quadrature")
    if sigma is not None:
        curve_ax.axhline(
            np.sqrt(np.pi / 2.0) * float(sigma),
            color="gray",
            linestyle=":",
            label="noise mean magnitude",
        )
    curve_ax.axhline(0.0, color="black", linewidth=0.5)
    x_label = "Time (s)" if has_time else "Frame"
    units = result.attrs.get("units")
    y_label = f"Signal ({units})" if units else "Signal (a.u.)"
    curve_ax.set(xlabel=x_label, ylabel=y_label, title="ROI mean signal")
    area_ax.set(xlabel=x_label, ylabel=f"Cumulative {y_label.lower()}")
    area_ax.set_title(
        f"AUCR {float(result['auc_ratio']):.3f} ± {float(result['auc_ratio_std']):.3f}"
        f" (uncorrected {float(result['uncorrected_auc_ratio']):.3f})"
    )
    curve_ax.legend(fontsize="small")
    area_ax.legend(fontsize="small")
    mask_name = result.attrs.get("mask_name") or "ROI"
    figure.suptitle(title if title is not None else f"{mask_name} ({method})")
    figure.tight_layout()
    return figure
