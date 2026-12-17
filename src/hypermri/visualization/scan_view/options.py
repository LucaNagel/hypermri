"""Option choices, overlay names and small argument checks of the browser viewer."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from hypermri._optional import _import_optional

_import_optional("anywidget")
_import_optional("cmap")


OVERLAY_SPECTRUM_COLOURS = ("#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf")
"""Curve colours of overlay layers with spectra, in layer order; they differ
from the spectrum (blue), the fit (red) and the other metabolite (green)."""

SPECTRAL_DIM = "acquisition_idx"
#: Overlay name under which the spectral fit tool registers its result; its layers
#: are ``spectral_fit_<variable>``, for example ``spectral_fit_fit_amps``.
SPECTRAL_FIT_OVERLAY_NAME = "spectral_fit"
# Name of the overlay holding the result maps of the quantitative fit tool.
QUANTITATIVE_FIT_OVERLAY_NAME = "quantitative_fit"
# Name of the overlay holding the component and field-offset maps of IDEAL.
IDEAL_OVERLAY_NAME = "ideal"
# Name of the overlay holding the kPL and T1 maps of the kinetics tool.
KINETICS_OVERLAY_NAME = "kinetics"
# Overlays of the tools; no saved fit may take their names.
_TOOL_OVERLAY_NAMES = (
    SPECTRAL_FIT_OVERLAY_NAME,
    QUANTITATIVE_FIT_OVERLAY_NAME,
    IDEAL_OVERLAY_NAME,
    KINETICS_OVERLAY_NAME,
)
# Colours of the views of plot_side_by_side (bar above each view) and of
# their slice lines in the other views (show_slices_of). Muted ochre, teal,
# mauve, sage and terracotta: calm on light and dark pages, still told
# apart over the colour maps.
SLICE_LINE_COLOURS = ("#c9a227", "#4a9fb5", "#b5679e", "#6fa35c", "#c97a3d")
SPATIAL_DIMS = ("read_idx", "phase_idx", "slice_idx")
SPEC_PART_OPTIONS = ("Magnitude", "Real", "Imaginary", "Phase", "Rephased")
# "Rephased" rotates the curve axis onto the real line (one shared phase per
# voxel, see rephase_complex_signal) rather than taking the magnitude; where
# no curve axis applies (the spatial map, global bounds) it falls back to
# the magnitude like an unmatched part.
# Colour range modes of the map, the overlay and the anatomy: limits in
# percent of the shown value range, or in the values themselves. Values keep
# their limits until they are set again or other data are shown.
RANGE_MODES = ("Percentage", "Values")
# Smoothing of the CSI map and the overlay: none, Plotly's "fast" or "best"
# heatmap smoothing, or cubic interpolation in the browser (the map's is
# ``state.spatial.interpolation`` and ``zsmooth_mode``).
MAP_SMOOTHING_OPTIONS = ("off", "fast", "best", "cubic")
# Display switches of the map, as the checkboxes of plot: name -> (state
# section, field). Each only redraws, except the scalebar (Python computes it).
_DISPLAY_SWITCHES = {
    "min_to_nan": ("spatial", "min_to_nan"),
    "show_scalebar": ("spatial", "show_scalebar"),
    "show_colorbar": ("spatial", "show_colorbar"),
    "show_grid_lines": ("global_settings", "show_grid_lines"),
    "show_tooltips": ("global_settings", "show_tooltips"),
    "show_crosshair": ("global_settings", "show_crosshair"),
    "overlay_min_to_nan": ("overlay", "min_to_nan"),
    "show_overlay_tooltips": ("overlay", "show_tooltips"),
}
SCAN_SETTINGS_CONTEXT = "plot_scan"
# y axis of the curve panel: fitted to the shown curves, the value range of
# the whole plane, or the colour limits of the map (couple_ylims in plot).
CURVE_SCALE_MODES = ("auto", "plane", "map")
SPEC_UNIT_OPTIONS = ("ppm", "Hz")
# Processing of the shown signal, as the processing controls of plot.
# Repetitions: unchanged, mean over a range, or running sum over a range.
REPETITION_MODES = ("individual", "average", "cumulative sum")
# Spread of averaged repetitions around the mean curve: nothing, a band of
# one standard deviation, or the band and every repetition as points.
REPETITION_SPREADS = ("none", "std", "std + points")
# Channel combination methods offered by plot's "Method" menu.
CHANNEL_COMBINE_METHODS = ("rss", "sum", "mean", "adaptive")
_HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")


#: Widths of SpatialFilterOptions in cycles/mm, in the order the browser shows them.
_SPATIAL_FILTER_WIDTHS = ("sigma_per_mm", "radius_per_mm", "transition_per_mm")


def _json_values(values: Any) -> list[float | None]:
    """Return values as a JSON list; NaN becomes null, a gap in the Plotly line."""
    return [float(v) if np.isfinite(v) else None for v in np.ravel(values)]


def _as_float(value: Any) -> float:
    """Return a value as float, or NaN when it is no number."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _checked_curve_axes(
    settings: dict[str, Any], operation: str
) -> tuple[float, float] | None:
    """Check curve-axis settings and return the frequency window as floats."""
    if settings["scale"] not in CURVE_SCALE_MODES:
        raise ValueError(
            f"{operation}: the curve scale must be one of "
            f"{', '.join(CURVE_SCALE_MODES)}; got {settings['scale']!r}."
        )
    if settings["window_unit"] not in SPEC_UNIT_OPTIONS:
        raise ValueError(
            f"{operation}: the frequency window unit must be one of "
            f"{', '.join(SPEC_UNIT_OPTIONS)}; got {settings['window_unit']!r}."
        )
    window = settings["window"]
    if window is not None:
        limits = [_as_float(value) for value in window]
        if len(limits) != 2 or not np.all(np.isfinite(limits)):
            raise ValueError(
                f"{operation}: the frequency window needs two finite limits; "
                f"got {window!r}."
            )
        if limits[0] == limits[1]:
            raise ValueError(
                f"{operation}: the frequency window needs two different "
                f"limits; got {limits[0]} twice."
            )
        window = tuple(limits)
    return window


def _checked_time_window(window: Any, operation: str) -> tuple[int, int] | None:
    """Check a time course window and return it as sorted indices.

    The window is the first and last shown index along the time course
    dimension; None shows every entry. Whole-number floats from the browser
    are accepted. The upper end is checked against the data where it is set.
    """
    if window is None:
        return None
    try:
        limits = [float(value) for value in window]
    except (TypeError, ValueError):
        limits = []
    if (
        len(limits) != 2
        or not np.all(np.isfinite(limits))
        or any(value != int(value) or value < 0 for value in limits)
        or limits[0] == limits[1]
    ):
        raise ValueError(
            f"{operation}: the time course window needs two different whole "
            f"numbers of 0 or more (first and last index); got {window!r}."
        )
    first, last = sorted(int(value) for value in limits)
    return first, last


def _check_limits(operation: str, vmin: Any, vmax: Any) -> None:
    """Fail on colour limits that are not finite or not increasing."""
    for name, value in (("vmin", vmin), ("vmax", vmax)):
        try:
            finite = bool(np.isfinite(float(value)))
        except (TypeError, ValueError):
            finite = False
        if not finite:
            raise ValueError(
                f"{operation} {name} must be a finite number; got {value!r}."
            )
    if not float(vmin) < float(vmax):
        raise ValueError(f"{operation}: vmin ({vmin!r}) must be below vmax ({vmax!r}).")


def _check_mask_style(color: str, alpha: float) -> None:
    """Raise a ValueError for a colour other than #rrggbb or alpha outside [0, 1]."""
    if not isinstance(color, str) or not _HEX_COLOR.match(color):
        raise ValueError(f"Mask colour must look like '#ff0000'; got {color!r}.")
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError(f"Mask opacity must lie in [0, 1]; got {alpha!r}.")
