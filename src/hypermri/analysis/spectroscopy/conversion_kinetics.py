"""Pyruvate-to-lactate conversion rate from hyperpolarised 13C time curves.

:func:`fit_pyruvate_lactate_kinetics` fits the conversion rate ``k_PL`` and the
longitudinal relaxation times of a two-site exchange model to pyruvate and
lactate signal curves, for example the fitted peak amplitudes of a dynamic
slice or CSI series. :func:`simulate_pyruvate_lactate_signals` evaluates the
same model, for synthetic curves and for checking a fit.
:func:`plot_pyruvate_lactate_kinetics` draws the fitted curves over the data.

Notes
-----
Model. Between two excitations the longitudinal magnetisations ``P`` and ``L``
follow

.. code-block:: text

    dP/dt = -(k_PL + R1_P) P + k_LP L
    dL/dt =   k_PL P - (k_LP + R1_L) L

with ``R1 = 1 / T1``. Each excitation with flip angle ``theta`` reads the
signal ``S = sin(theta) * M`` and leaves ``cos(theta) * M``. The flip-angle
loss is applied at every frame, so the fitted ``T1`` values are relaxation
times, not apparent decay times. The model assumes one excitation of each
metabolite per frame at the frame time, and pyruvate and lactate frames at the
same times.

Two ways to fit the model are offered (``model``):

``"measured_pyruvate"``
    The measured pyruvate curve drives lactate; only lactate is modelled.
    Between frames pyruvate is interpolated exponentially (linearly where a
    value is not positive), so the bolus shape needs no model and the fit may
    start before the bolus peak. Fitted: ``k_PL``, ``T1_L`` and the lactate
    magnetisation at the first fitted frame. Lactate-to-pyruvate exchange is
    neglected, since its rate cannot be separated from ``R1_L`` here. This is
    the "inputless" approach of Khegai et al. 2014 and Larson et al. 2018.
``"two_site"``
    Pyruvate and lactate are both modelled from their magnetisation at the
    first fitted frame, without further pyruvate inflow; the fit therefore
    starts after the bolus peak. Fitted: ``k_PL``, optionally ``k_LP``,
    ``T1_P``, ``T1_L`` and both initial magnetisations.

Unweighted least squares in the signal domain is the maximum-likelihood fit
for Gaussian noise of the same standard deviation in both curves. Magnitude
curves carry a positive noise offset where the signal is small; start the fit
where both metabolites are clearly above the noise.

References
----------
Khegai O, et al. Apparent rate constant mapping using hyperpolarized
[1-13C]pyruvate. NMR Biomed. 2014;27:1256-1265.

Larson PEZ, et al. Investigation of analysis methods for hyperpolarized
13C-pyruvate metabolic MRI prostate cancer studies. NMR Biomed.
2018;31:e3997.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import xarray as xr
from scipy.linalg import expm
from scipy.optimize import least_squares

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = [
    "KINETIC_MODELS",
    "fit_pyruvate_lactate_kinetics",
    "plot_pyruvate_lactate_kinetics",
    "pyruvate_and_lactate_names",
    "simulate_pyruvate_lactate_signals",
]

#: Models of :func:`fit_pyruvate_lactate_kinetics`.
KINETIC_MODELS = ("measured_pyruvate", "two_site")

#: Upper bound of the fitted exchange rates ``k_PL`` and ``k_LP`` in 1/s; in
#: vivo values are below about 0.2 1/s.
_MAX_EXCHANGE_RATE_PER_S = 1.0

#: Start values of the exchange rates in 1/s.
_START_K_PL_PER_S = 0.01
_START_K_LP_PER_S = 0.001

#: Start value of a fitted T1 in s, clipped into ``t1_bounds_s``.
_START_T1_S = 30.0

#: Stopping tolerance of the optimiser. SciPy's default 1e-8 stops on
#: noiseless curves up to 1e-4 relative from k_PL when the lactate flip angle is
#: large; 1e-10 brings this below 1e-5 at a few more evaluations.
_SOLVER_TOLERANCE = 1e-10

#: Spellings of pyruvate and lactate after lower-casing and removing all but
#: letters (so "[1-13C]Pyruvate" becomes "cpyruvate"): an optional "c" of the
#: isotope label, then an abbreviation, the English or German name, or the
#: acid. Pyruvate hydrate ("pyrh", "pyruvatehydrate") does not match.
_NAME_PATTERNS = {
    "pyruvate": re.compile(r"c?pyr(uv(ate?|ic(acid)?)?)?"),
    "lactate": re.compile(r"c?la[ck](t(ate?|ic(acid)?)?)?"),
}


def pyruvate_and_lactate_names(
    names: Iterable[str],
) -> tuple[str | None, str | None]:
    """Find the pyruvate and the lactate line among fitted line names.

    A name matches regardless of case, spaces, hyphens, brackets and digits.
    Pyruvate: ``pyr``, ``pyruv``, ``pyruvat``, ``pyruvate``, ``pyruvic acid``;
    lactate: ``lac``, ``lak``, ``lact``, ``lakt``, ``lactat``, ``laktat``,
    ``lactate``, ``lactic acid``; each also with an isotope label such as
    ``[1-13C]``. Pyruvate hydrate and all other names do not match.

    Parameters
    ----------
    names : iterable of str
        Line names, for example the ``metabolite`` coordinate of a spectral
        fit. Not modified.

    Returns
    -------
    tuple of (str or None, str or None)
        The first name that matches pyruvate and the first that matches
        lactate, as given; None where no name matches.

    Examples
    --------
    >>> pyruvate_and_lactate_names(["Pyruvate", "Lactate", "Pyruvatehydrate"])
    ('Pyruvate', 'Lactate')
    >>> pyruvate_and_lactate_names(["pyr", "lac", "urea"])
    ('pyr', 'lac')
    >>> pyruvate_and_lactate_names(["Alanine", "Urea"])
    (None, None)
    """
    found: dict[str, str] = {}
    for name in names:
        letters = re.sub(r"[^a-z]", "", str(name).lower())
        for metabolite, pattern in _NAME_PATTERNS.items():
            if metabolite not in found and pattern.fullmatch(letters):
                found[metabolite] = str(name)
    return found.get("pyruvate"), found.get("lactate")


def simulate_pyruvate_lactate_signals(
    time_s: np.ndarray,
    *,
    k_pl_per_s: float,
    t1_pyruvate_s: float,
    t1_lactate_s: float,
    pyruvate_flip_angle_deg: float,
    lactate_flip_angle_deg: float,
    initial_pyruvate: float,
    initial_lactate: float = 0.0,
    k_lp_per_s: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate pyruvate and lactate signals of the two-site exchange model.

    The magnetisations evolve with the exchange and relaxation equations of
    the module notes between frames; at each frame the signal
    ``sin(theta) * M`` is read and ``cos(theta) * M`` remains. There is no
    pyruvate inflow after the first frame.

    Parameters
    ----------
    time_s : numpy.ndarray
        Frame times in seconds, one-dimensional and strictly increasing.
    k_pl_per_s, k_lp_per_s : float
        Pyruvate-to-lactate and lactate-to-pyruvate exchange rates in 1/s,
        zero or positive.
    t1_pyruvate_s, t1_lactate_s : float
        Longitudinal relaxation times in seconds, positive.
    pyruvate_flip_angle_deg, lactate_flip_angle_deg : float
        Flip angle seen by each metabolite at every frame, in degrees, larger
        than 0 and smaller than 90.
    initial_pyruvate, initial_lactate : float
        Longitudinal magnetisation just before the first frame, in arbitrary
        units; the signals have the same units.

    Returns
    -------
    pyruvate, lactate : numpy.ndarray
        Signals at ``time_s``, float64, same length as ``time_s``.

    Raises
    ------
    ValueError
        If the times, rates, relaxation times or flip angles are invalid.

    Notes
    -----
    Deterministic; no input is modified.

    Examples
    --------
    >>> import numpy as np
    >>> time_s = np.arange(30) * 2.0
    >>> pyruvate, lactate = simulate_pyruvate_lactate_signals(
    ...     time_s,
    ...     k_pl_per_s=0.03,
    ...     t1_pyruvate_s=30.0,
    ...     t1_lactate_s=25.0,
    ...     pyruvate_flip_angle_deg=10.0,
    ...     lactate_flip_angle_deg=10.0,
    ...     initial_pyruvate=1.0,
    ... )
    >>> bool(lactate.argmax() > 0)
    True
    """
    time_s = _checked_times(np.asarray(time_s, dtype=np.float64), "time_s")
    for name, value in (("k_pl_per_s", k_pl_per_s), ("k_lp_per_s", k_lp_per_s)):
        if not (np.isfinite(value) and value >= 0):
            raise ValueError(
                f"simulate_pyruvate_lactate_signals {name} must be zero or "
                f"positive; got {value!r}."
            )
    for name, value in (
        ("t1_pyruvate_s", t1_pyruvate_s),
        ("t1_lactate_s", t1_lactate_s),
    ):
        if not (np.isfinite(value) and value > 0):
            raise ValueError(
                f"simulate_pyruvate_lactate_signals {name} must be positive; "
                f"got {value!r}."
            )
    flip = _flip_angles(pyruvate_flip_angle_deg, lactate_flip_angle_deg)
    mz = _two_site_magnetisation(
        time_s,
        k_pl=k_pl_per_s,
        k_lp=k_lp_per_s,
        r1_pyruvate=1.0 / t1_pyruvate_s,
        r1_lactate=1.0 / t1_lactate_s,
        initial=(initial_pyruvate, initial_lactate),
        cos_flip=flip.cos,
    )
    return flip.sin[0] * mz[:, 0], flip.sin[1] * mz[:, 1]


def fit_pyruvate_lactate_kinetics(
    pyruvate: xr.DataArray,
    lactate: xr.DataArray,
    *,
    pyruvate_flip_angle_deg: float,
    lactate_flip_angle_deg: float,
    model: Literal["measured_pyruvate", "two_site"] = "measured_pyruvate",
    reverse_conversion: bool = False,
    t1_pyruvate_s: float | None = None,
    t1_lactate_s: float | None = None,
    t1_bounds_s: tuple[float, float] = (5.0, 120.0),
    start_time_s: float | None = None,
    frame_interval_s: float | None = None,
    time_dim: str = "repetition_idx",
    plot: bool = False,
) -> xr.Dataset:
    """Fit the pyruvate-to-lactate conversion rate ``k_PL`` to signal curves.

    Every curve along ``time_dim`` is fitted on its own, so a single ROI
    curve gives scalars and a voxel series gives maps. The model, the two fit
    variants and their assumptions are described in the module notes.

    Parameters
    ----------
    pyruvate, lactate : xarray.DataArray
        Real signal curves of each metabolite with the time dimension
        ``time_dim``, the same dimensions and sizes, and the same frame times.
        Typically ``abs(fit_results["fit_amps"].sel(metabolite=...))`` from
        :func:`~hypermri.analysis.spectroscopy.fit_spectrum`, or the real part
        of phased amplitudes. Other dimensions (voxels, slices) are fitted
        curve by curve. Units are arbitrary but shared. Not modified.
    pyruvate_flip_angle_deg, lactate_flip_angle_deg : float
        Flip angle that each metabolite experiences at every frame, in
        degrees, larger than 0 and smaller than 90. With one non-selective
        pulse per frame both are the nominal flip angle.
    model : {"measured_pyruvate", "two_site"}, default "measured_pyruvate"
        Fit variant, see the module notes. ``"measured_pyruvate"`` is robust
        to the bolus shape and fits fewer parameters.
    reverse_conversion : bool, default False
        Also fit the lactate-to-pyruvate rate ``k_LP``. Only with
        ``model="two_site"``.
    t1_pyruvate_s, t1_lactate_s : float, optional
        Fix ``T1`` of a metabolite to this value in seconds instead of fitting
        it. ``k_PL`` and ``T1_L`` are strongly correlated; fixing ``T1_L``
        (for example to 25 s) stabilises ``k_PL`` at low lactate SNR.
        ``t1_pyruvate_s`` is used only by ``model="two_site"``.
    t1_bounds_s : (float, float), default (5.0, 120.0)
        Lower and upper bound of a fitted ``T1`` in seconds.
    start_time_s : float, optional
        Fit only frames at or after this time in seconds. By default
        ``"measured_pyruvate"`` uses all frames and ``"two_site"`` starts at
        the pyruvate maximum of each curve. Choose a start after the frames
        that contain only noise.
    frame_interval_s : float, optional
        Time between frames in seconds, for data without a ``time``
        coordinate along ``time_dim``. Data with such a coordinate (unit s)
        use it, and passing ``frame_interval_s`` as well is an error.
    time_dim : str, default "repetition_idx"
        Dimension of the frames.
    plot : bool, default False
        Draw the measured and the modelled curves with
        :func:`plot_pyruvate_lactate_kinetics` and show the figure with
        ``matplotlib.pyplot.show()``. Needs Matplotlib.

    Returns
    -------
    xarray.Dataset
        Dimensions of the inputs without ``time_dim`` for the parameters, and
        with it for the modelled curves. Variables:

        ``k_pl_per_s``, ``k_pl_std_per_s``
            Conversion rate ``k_PL`` in 1/s and its standard error.
        ``k_lp_per_s``, ``k_lp_std_per_s``
            Reverse rate ``k_LP`` in 1/s; only with ``reverse_conversion``.
        ``t1_lactate_s``, ``t1_lactate_std_s``
            ``T1_L`` in s; the standard error is NaN when ``T1_L`` is fixed.
        ``t1_pyruvate_s``, ``t1_pyruvate_std_s``
            ``T1_P`` in s; only with ``model="two_site"``.
        ``model_lactate`` (..., time_dim)
            Modelled lactate signal in the input units; NaN before the first
            fitted frame.
        ``model_pyruvate`` (..., time_dim)
            Modelled pyruvate signal; only with ``model="two_site"``.
            Both modelled curves keep the coordinates of the input.
        ``signal_pyruvate``, ``signal_lactate`` (..., time_dim)
            The input curves as float64, for plotting and checking the fit.
        ``frame_time_s`` (time_dim)
            Time of every frame in s, from the ``time`` coordinate or from
            ``frame_interval_s``.
        ``fit_start_time_s``, ``fit_frame_count``
            Time of the first fitted frame and number of fitted frames.
        ``fit_rss``
            Residual sum of squares of the fitted signals, in input units
            squared.
        ``fit_status``
            ``"success"``, ``"failed"`` (the optimiser did not converge),
            ``"too_few_frames"`` or ``"non_finite"`` (a fitted sample is NaN
            or infinite). Parameters of unsuccessful curves are NaN.

        Standard errors come from the Jacobian at the solution, scaled with
        the residual variance. They describe noise only, not model errors,
        and underestimate the uncertainty of a parameter at its bound.

        Attributes: ``model``, ``reverse_conversion``, both flip angles,
        ``t1_bounds_s``, the fixed ``T1`` values (``"fitted"`` otherwise) and
        ``units`` of the input signals, if present.

    Raises
    ------
    TypeError
        If an input is not a DataArray or holds complex values.
    ValueError
        If the model is unknown, ``reverse_conversion`` is combined with
        ``"measured_pyruvate"``, dimensions or frame times do not match, the
        frame times are missing, not in seconds or not increasing, or a flip
        angle, fixed ``T1`` or bound is outside its valid range.

    See Also
    --------
    simulate_pyruvate_lactate_signals : The model used here.
    plot_pyruvate_lactate_kinetics : Draw the fitted curves over the data.
    calculate_auc_ratio : Model-free lactate-to-pyruvate area ratio.

    Notes
    -----
    Deterministic and eager; the curves are fitted one after another with
    :func:`scipy.optimize.least_squares`. ``plot=True`` only draws; the
    result is the same.

    Examples
    --------
    ::

        from hypermri.analysis.spectroscopy import (
            fit_pyruvate_lactate_kinetics,
            fit_spectrum,
        )

        fit_results = fit_spectrum(nspect.data, fit_params)
        amplitudes = abs(fit_results["fit_amps"]).squeeze()
        kinetics = fit_pyruvate_lactate_kinetics(
            amplitudes.sel(metabolite="Pyruvate"),
            amplitudes.sel(metabolite="Lactate"),
            pyruvate_flip_angle_deg=10.0,
            lactate_flip_angle_deg=10.0,
            frame_interval_s=2.0,  # only without a "time" coordinate
            start_time_s=8.0,  # first frame with clear pyruvate signal
            t1_lactate_s=25.0,
            plot=True,  # measured curves, fits and kPL
        )
        float(kinetics["k_pl_per_s"])
    """
    options = _check_fit_inputs(
        pyruvate,
        lactate,
        pyruvate_flip_angle_deg=pyruvate_flip_angle_deg,
        lactate_flip_angle_deg=lactate_flip_angle_deg,
        model=model,
        reverse_conversion=reverse_conversion,
        t1_pyruvate_s=t1_pyruvate_s,
        t1_lactate_s=t1_lactate_s,
        t1_bounds_s=t1_bounds_s,
        start_time_s=start_time_s,
        time_dim=time_dim,
    )
    time_s = _frame_times_s(pyruvate, lactate, time_dim, frame_interval_s)

    pyruvate = pyruvate.transpose(..., time_dim)
    # Same order of all dimensions, so the flattened curves pair up.
    lactate = lactate.transpose(*pyruvate.dims)
    curve_shape = pyruvate.shape[:-1]
    frame_count = pyruvate.shape[-1]
    pyruvate_curves = np.asarray(pyruvate.values, dtype=np.float64).reshape(
        -1, frame_count
    )
    lactate_curves = np.asarray(lactate.values, dtype=np.float64).reshape(
        -1, frame_count
    )
    fits = [
        _fit_curve(time_s, pyr, lac, options)
        for pyr, lac in zip(pyruvate_curves, lactate_curves, strict=True)
    ]
    result = _result_dataset(fits, pyruvate, lactate, time_s, curve_shape, options)
    if plot:
        import matplotlib.pyplot as plt

        plot_pyruvate_lactate_kinetics(result)
        plt.show()
    return result


#: Panels drawn by :func:`plot_pyruvate_lactate_kinetics` unless chosen.
_DEFAULT_PLOT_CURVES = 16


def plot_pyruvate_lactate_kinetics(
    result: xr.Dataset,
    *,
    max_curves: int = _DEFAULT_PLOT_CURVES,
    title: str | None = None,
) -> Figure:
    """Draw measured and modelled curves of :func:`fit_pyruvate_lactate_kinetics`.

    Each panel shows one fitted curve pair over time in s: the measured
    pyruvate (blue) and lactate (red) signals as points, the modelled
    curves as lines (pyruvate only for ``model="two_site"``) and the first
    fitted frame as a dotted vertical line. Lactate is drawn on its own
    right-hand axis, because it is usually much smaller than pyruvate. The
    panel title gives ``k_PL`` with its standard error, or the fit status of
    an unsuccessful fit. Only draws; all values come from ``result``.

    Parameters
    ----------
    result : xarray.Dataset
        Return value of :func:`fit_pyruvate_lactate_kinetics`. Not modified.
    max_curves : int, default 16
        Largest number of panels. A result with more curves (for example a
        CSI map) shows the ``max_curves`` curves with the largest summed
        lactate signal, which are the voxels where ``k_PL`` is best defined.
    title : str, optional
        Figure title. Defaults to the model and, for a selection, how many of
        all curves are shown.

    Returns
    -------
    matplotlib.figure.Figure
        New figure with one panel per shown curve. It is not shown; call
        ``matplotlib.pyplot.show()`` or save it.

    Raises
    ------
    ImportError
        If Matplotlib is not installed.
    KeyError
        If ``result`` lacks a variable of
        :func:`fit_pyruvate_lactate_kinetics`.
    ValueError
        If ``max_curves`` is smaller than 1.

    Examples
    --------
    ::

        kinetics = fit_pyruvate_lactate_kinetics(
            pyruvate, lactate, pyruvate_flip_angle_deg=10, lactate_flip_angle_deg=10
        )
        figure = plot_pyruvate_lactate_kinetics(kinetics, max_curves=9)
        figure.savefig("kinetics.pdf")
    """
    import matplotlib.pyplot as plt

    if max_curves < 1:
        raise ValueError(
            f"plot_pyruvate_lactate_kinetics: max_curves must be at least 1, "
            f"got {max_curves}."
        )
    curve_dims = result["k_pl_per_s"].dims
    shape = result["k_pl_per_s"].shape
    curves = list(np.ndindex(shape))
    if len(curves) > max_curves:
        lactate_sum = result["signal_lactate"].transpose(*curve_dims, ...)
        lactate_sum = np.nansum(lactate_sum.values.reshape(len(curves), -1), axis=1)
        order = np.argsort(-lactate_sum, kind="stable")[:max_curves]
        curves = [curves[index] for index in sorted(order)]

    columns = int(np.ceil(np.sqrt(len(curves))))
    rows = int(np.ceil(len(curves) / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.2 * columns, 3.2 * rows),
        squeeze=False,
    )
    time_s = result["frame_time_s"].values
    units = result.attrs.get("units")
    y_label = f"({units})" if units else "(a.u.)"
    lactate_axes = []
    for ax, index in zip(axes.flat, curves, strict=False):
        voxel = dict(zip(curve_dims, index, strict=True))
        lactate_axes.append(
            _plot_kinetics_curve(ax, result.isel(voxel), time_s, y_label)
        )
        name = _curve_name(result, voxel)
        if name:
            ax.set_title(f"{name}\n{ax.get_title()}", fontsize="small")
    for ax in list(axes.flat)[len(curves) :]:
        ax.set_visible(False)
    # One legend in the first panel, for the curves of both y axes.
    handles, labels = axes.flat[0].get_legend_handles_labels()
    lactate_handles, lactate_labels = lactate_axes[0].get_legend_handles_labels()
    lactate_axes[0].legend(
        handles + lactate_handles,
        labels + lactate_labels,
        fontsize="small",
        loc="best",
    )

    if title is None:
        title = f"Pyruvate-to-lactate kinetics ({result.attrs.get('model', '')})"
        total = int(np.prod(shape))
        if len(curves) < total:
            title += (
                f", {len(curves)} of {total} curves with the largest lactate signal"
            )
    figure.suptitle(title)
    figure.tight_layout()
    return figure


def _plot_kinetics_curve(ax, curve: xr.Dataset, time_s: np.ndarray, y_label: str):
    """Draw one curve pair into ``ax`` and a twin axis for lactate; return it."""
    lactate_ax = ax.twinx()
    ax.plot(
        time_s,
        curve["signal_pyruvate"].values,
        "o",
        color="tab:blue",
        markersize=3,
        label="pyruvate",
    )
    lactate_ax.plot(
        time_s,
        curve["signal_lactate"].values,
        "o",
        color="tab:red",
        markersize=3,
        label="lactate",
    )
    if "model_pyruvate" in curve:
        ax.plot(
            time_s,
            curve["model_pyruvate"].values,
            color="tab:blue",
            label="pyruvate model",
        )
    lactate_ax.plot(
        time_s,
        curve["model_lactate"].values,
        color="tab:red",
        label="lactate model",
    )
    start_s = float(curve["fit_start_time_s"])
    if np.isfinite(start_s):
        ax.axvline(start_s, color="gray", linestyle=":", label="fit start")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"Pyruvate {y_label}", color="tab:blue")
    lactate_ax.set_ylabel(f"Lactate {y_label}", color="tab:red")
    status = str(curve["fit_status"].values)
    rate = float(curve["k_pl_per_s"])
    error = float(curve["k_pl_std_per_s"])
    if status != "success":
        ax.set_title(f"fit {status}")
    elif np.isfinite(error):
        ax.set_title(f"kPL {rate:.3g} ± {error:.2g} 1/s")
    else:
        ax.set_title(f"kPL {rate:.3g} 1/s")
    return lactate_ax


def _curve_name(result: xr.Dataset, voxel: dict[str, int]) -> str:
    """Return the position of one curve as ``dim=value`` text."""
    parts = []
    for dim, index in voxel.items():
        if dim in result.coords:
            value = result.coords[dim].values[index]
            if isinstance(value, float | np.floating):
                value = f"{value:.4g}"
            parts.append(f"{dim}={value}")
        else:
            parts.append(f"{dim}={index}")
    return ", ".join(parts)


@dataclass(frozen=True)
class _FlipAngles:
    """Sine and cosine of the pyruvate and lactate flip angles."""

    sin: np.ndarray
    cos: np.ndarray


@dataclass(frozen=True)
class _FitOptions:
    """Validated settings of one call of :func:`fit_pyruvate_lactate_kinetics`."""

    model: str
    reverse_conversion: bool
    flip: _FlipAngles
    flip_angles_deg: tuple[float, float]
    t1_pyruvate_s: float | None
    t1_lactate_s: float | None
    t1_bounds_s: tuple[float, float]
    start_time_s: float | None


@dataclass(frozen=True)
class _CurveFit:
    """Fit result of one pyruvate/lactate curve pair, in physical units."""

    status: str
    parameters: dict[str, float]
    standard_errors: dict[str, float]
    model_pyruvate: np.ndarray
    model_lactate: np.ndarray
    start_time_s: float
    frame_count: int
    rss: float


def _flip_angles(pyruvate_deg: float, lactate_deg: float) -> _FlipAngles:
    angles = np.array([pyruvate_deg, lactate_deg], dtype=np.float64)
    if not (np.all(np.isfinite(angles)) and np.all((angles > 0) & (angles < 90))):
        raise ValueError(
            "The pyruvate and lactate flip angles must lie between 0 and 90 "
            f"degrees; got {pyruvate_deg!r} and {lactate_deg!r}."
        )
    radians = np.deg2rad(angles)
    return _FlipAngles(sin=np.sin(radians), cos=np.cos(radians))


def _checked_times(time_s: np.ndarray, name: str) -> np.ndarray:
    if time_s.ndim != 1 or not np.all(np.isfinite(time_s)):
        raise ValueError(f"{name} must be a one-dimensional array of finite times.")
    if np.any(np.diff(time_s) <= 0):
        raise ValueError(f"{name} must be strictly increasing.")
    return time_s


def _check_fit_inputs(
    pyruvate: xr.DataArray,
    lactate: xr.DataArray,
    *,
    pyruvate_flip_angle_deg: float,
    lactate_flip_angle_deg: float,
    model: str,
    reverse_conversion: bool,
    t1_pyruvate_s: float | None,
    t1_lactate_s: float | None,
    t1_bounds_s: tuple[float, float],
    start_time_s: float | None,
    time_dim: str,
) -> _FitOptions:
    if model not in KINETIC_MODELS:
        raise ValueError(
            f"fit_pyruvate_lactate_kinetics model {model!r} is unsupported; use "
            f"one of {KINETIC_MODELS}."
        )
    if reverse_conversion and model != "two_site":
        raise ValueError(
            "fit_pyruvate_lactate_kinetics reverse_conversion=True needs "
            "model='two_site'; with the measured pyruvate curve k_LP cannot be "
            "separated from T1 of lactate."
        )
    for name, data in (("pyruvate", pyruvate), ("lactate", lactate)):
        if not isinstance(data, xr.DataArray):
            raise TypeError(
                f"fit_pyruvate_lactate_kinetics {name} must be an xarray.DataArray; "
                f"got {type(data).__name__}."
            )
        if np.iscomplexobj(data):
            raise TypeError(
                f"fit_pyruvate_lactate_kinetics {name} is complex; pass the "
                "magnitude (abs(...)) or the real part of phased amplitudes."
            )
        if time_dim not in data.dims:
            raise ValueError(
                f"fit_pyruvate_lactate_kinetics {name} has no time dimension "
                f"{time_dim!r}; its dimensions are {data.dims}. Pass time_dim=..."
            )
    if dict(pyruvate.sizes) != dict(lactate.sizes):
        raise ValueError(
            "fit_pyruvate_lactate_kinetics pyruvate and lactate must have the same "
            f"dimensions and sizes; got {dict(pyruvate.sizes)} and "
            f"{dict(lactate.sizes)}."
        )
    low, high = (float(value) for value in t1_bounds_s)
    if not (np.isfinite(low) and np.isfinite(high) and 0 < low < high):
        raise ValueError(
            "fit_pyruvate_lactate_kinetics t1_bounds_s must be two finite times "
            f"with 0 < lower < upper seconds; got {t1_bounds_s!r}."
        )
    for name, value in (
        ("t1_pyruvate_s", t1_pyruvate_s),
        ("t1_lactate_s", t1_lactate_s),
    ):
        if value is not None and not (np.isfinite(value) and value > 0):
            raise ValueError(
                f"fit_pyruvate_lactate_kinetics {name} must be a positive time in "
                f"seconds or None to fit it; got {value!r}."
            )
    if start_time_s is not None and not np.isfinite(start_time_s):
        raise ValueError(
            "fit_pyruvate_lactate_kinetics start_time_s must be finite or None."
        )
    return _FitOptions(
        model=model,
        reverse_conversion=reverse_conversion,
        flip=_flip_angles(pyruvate_flip_angle_deg, lactate_flip_angle_deg),
        flip_angles_deg=(float(pyruvate_flip_angle_deg), float(lactate_flip_angle_deg)),
        t1_pyruvate_s=None if t1_pyruvate_s is None else float(t1_pyruvate_s),
        t1_lactate_s=None if t1_lactate_s is None else float(t1_lactate_s),
        t1_bounds_s=(low, high),
        start_time_s=None if start_time_s is None else float(start_time_s),
    )


def _frame_times_s(
    pyruvate: xr.DataArray,
    lactate: xr.DataArray,
    time_dim: str,
    frame_interval_s: float | None,
) -> np.ndarray:
    """Return the frame times in seconds from the ``time`` coordinate or interval."""
    coords = [data.coords.get("time") for data in (pyruvate, lactate)]
    has_time = [coord is not None and coord.dims == (time_dim,) for coord in coords]
    frame_count = pyruvate.sizes[time_dim]
    if frame_interval_s is not None:
        if any(has_time):
            raise ValueError(
                "fit_pyruvate_lactate_kinetics got frame_interval_s, but the data "
                f"carry a 'time' coordinate along {time_dim!r}; omit "
                "frame_interval_s or drop the coordinate."
            )
        if not (np.isfinite(frame_interval_s) and frame_interval_s > 0):
            raise ValueError(
                "fit_pyruvate_lactate_kinetics frame_interval_s must be a positive "
                f"time in seconds; got {frame_interval_s!r}."
            )
        return np.arange(frame_count, dtype=np.float64) * float(frame_interval_s)
    if not all(has_time):
        raise ValueError(
            "fit_pyruvate_lactate_kinetics needs the frame times: pass "
            f"frame_interval_s=... or give both curves a 'time' coordinate along "
            f"{time_dim!r} in seconds."
        )
    times = []
    for coord in coords:
        unit = coord.attrs.get("units", coord.attrs.get("unit"))
        if unit is not None and unit != "s":
            raise ValueError(
                "fit_pyruvate_lactate_kinetics needs the 'time' coordinate in "
                f"seconds; it has unit {unit!r}."
            )
        times.append(np.asarray(coord.values, dtype=np.float64))
    if not np.array_equal(times[0], times[1]):
        raise ValueError(
            "fit_pyruvate_lactate_kinetics pyruvate and lactate have different "
            "frame times; the model needs both metabolites read at the same "
            "frames (interleaved acquisitions are not supported)."
        )
    return _checked_times(times[0], "The 'time' coordinate")


def _two_site_magnetisation(
    time_s: np.ndarray,
    *,
    k_pl: float,
    k_lp: float,
    r1_pyruvate: float,
    r1_lactate: float,
    initial: tuple[float, float],
    cos_flip: np.ndarray,
) -> np.ndarray:
    """Return the magnetisation (frame, [pyruvate, lactate]) just before each frame."""
    rates = np.array(
        [[-(k_pl + r1_pyruvate), k_lp], [k_pl, -(k_lp + r1_lactate)]],
        dtype=np.float64,
    )
    mz = np.empty((time_s.size, 2), dtype=np.float64)
    mz[0] = initial
    propagators: dict[float, np.ndarray] = {}
    for n, interval in enumerate(np.diff(time_s)):
        if interval not in propagators:
            propagators[interval] = expm(rates * interval)
        mz[n + 1] = propagators[interval] @ (cos_flip * mz[n])
    return mz


def _relaxed_inflow(
    after_pulse: float, before_next: float, r1: float, interval: float
) -> float:
    """Return the integral of ``exp(-r1 (interval - s)) P(s)`` over one interval.

    ``P`` goes from ``after_pulse`` to ``before_next``: exponentially when both
    are positive, which is exact for the two-site model without reverse
    exchange, and linearly otherwise.
    """
    if after_pulse > 0 and before_next > 0:
        decay = np.log(after_pulse / before_next) / interval
        x = (r1 - decay) * interval
        ratio = 1.0 if abs(x) < 1e-12 else np.expm1(x) / x
        return after_pulse * interval * np.exp(-r1 * interval) * ratio
    relaxed = -np.expm1(-r1 * interval) / r1
    weighted = (1 - np.exp(-r1 * interval) * (1 + r1 * interval)) / r1**2
    slope_term = relaxed - weighted / interval
    return after_pulse * relaxed + (before_next - after_pulse) * slope_term


def _lactate_from_measured_pyruvate(
    time_s: np.ndarray,
    pyruvate_mz: np.ndarray,
    *,
    k_pl: float,
    r1_lactate: float,
    initial_lactate: float,
    cos_flip: np.ndarray,
) -> np.ndarray:
    """Return the lactate magnetisation before each frame, driven by pyruvate."""
    lactate = np.empty_like(pyruvate_mz)
    lactate[0] = initial_lactate
    for n, interval in enumerate(np.diff(time_s)):
        inflow = _relaxed_inflow(
            cos_flip[0] * pyruvate_mz[n], pyruvate_mz[n + 1], r1_lactate, interval
        )
        lactate[n + 1] = (
            np.exp(-r1_lactate * interval) * cos_flip[1] * lactate[n] + k_pl * inflow
        )
    return lactate


def _parameter_setup(
    options: _FitOptions, pyruvate_mz: np.ndarray, lactate_mz: np.ndarray
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Return names, start values and bounds of the free parameters.

    Rates are in 1/s and magnetisations in units of the curve scale.
    """
    low_r1, high_r1 = (1.0 / options.t1_bounds_s[1], 1.0 / options.t1_bounds_s[0])
    start_r1 = 1.0 / float(np.clip(_START_T1_S, *options.t1_bounds_s))
    entries = [("k_pl", _START_K_PL_PER_S, 0.0, _MAX_EXCHANGE_RATE_PER_S)]
    if options.reverse_conversion:
        entries.append(("k_lp", _START_K_LP_PER_S, 0.0, _MAX_EXCHANGE_RATE_PER_S))
    if options.model == "two_site" and options.t1_pyruvate_s is None:
        entries.append(("r1_pyruvate", start_r1, low_r1, high_r1))
    if options.t1_lactate_s is None:
        entries.append(("r1_lactate", start_r1, low_r1, high_r1))
    if options.model == "two_site":
        entries.append(("initial_pyruvate", max(pyruvate_mz[0], 0.0), 0.0, np.inf))
    entries.append(("initial_lactate", max(lactate_mz[0], 0.0), 0.0, np.inf))
    names, start, lower, upper = zip(*entries, strict=True)
    return (
        list(names),
        np.array(start, dtype=np.float64),
        np.array(lower, dtype=np.float64),
        np.array(upper, dtype=np.float64),
    )


def _model_signals(
    values: dict[str, float],
    time_s: np.ndarray,
    pyruvate_mz: np.ndarray,
    options: _FitOptions,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Return modelled pyruvate (``None`` if not modelled) and lactate signals."""
    flip = options.flip
    if options.model == "measured_pyruvate":
        lactate = _lactate_from_measured_pyruvate(
            time_s,
            pyruvate_mz,
            k_pl=values["k_pl"],
            r1_lactate=values["r1_lactate"],
            initial_lactate=values["initial_lactate"],
            cos_flip=flip.cos,
        )
        return None, flip.sin[1] * lactate
    mz = _two_site_magnetisation(
        time_s,
        k_pl=values["k_pl"],
        k_lp=values.get("k_lp", 0.0),
        r1_pyruvate=values["r1_pyruvate"],
        r1_lactate=values["r1_lactate"],
        initial=(values["initial_pyruvate"], values["initial_lactate"]),
        cos_flip=flip.cos,
    )
    return flip.sin[0] * mz[:, 0], flip.sin[1] * mz[:, 1]


def _fit_curve(
    time_s: np.ndarray,
    pyruvate: np.ndarray,
    lactate: np.ndarray,
    options: _FitOptions,
) -> _CurveFit:
    """Fit one curve pair; return NaN parameters with a status on failure."""
    frame_count = time_s.size
    if options.start_time_s is not None:
        start = int(np.searchsorted(time_s, options.start_time_s, side="left"))
    elif options.model == "two_site" and np.all(np.isfinite(pyruvate)):
        start = int(np.argmax(pyruvate))
    else:
        start = 0
    start_time = float(time_s[start]) if start < frame_count else np.nan
    empty = np.full(frame_count, np.nan)

    def unsuccessful(status: str, fitted_frames: int) -> _CurveFit:
        return _CurveFit(
            status, {}, {}, empty, empty, start_time, fitted_frames, np.nan
        )

    t = time_s[start:]
    pyr = pyruvate[start:]
    lac = lactate[start:]
    if not (np.all(np.isfinite(pyr)) and np.all(np.isfinite(lac))):
        return unsuccessful("non_finite", t.size)

    # Fit in units of the pyruvate maximum so that all parameters are of order 1.
    scale = float(np.max(np.abs(pyr))) if t.size else 0.0
    if scale == 0:
        scale = 1.0
    pyruvate_mz = pyr / scale / options.flip.sin[0]
    lactate_mz = lac / scale / options.flip.sin[1]
    names, start_values, lower, upper = _parameter_setup(
        options, pyruvate_mz, lactate_mz
    )
    observed = (
        lac / scale
        if options.model == "measured_pyruvate"
        else np.concatenate([pyr, lac]) / scale
    )
    if observed.size < len(names) + 2:
        return unsuccessful("too_few_frames", t.size)
    fixed = {}
    if options.t1_pyruvate_s is not None:
        fixed["r1_pyruvate"] = 1.0 / options.t1_pyruvate_s
    if options.t1_lactate_s is not None:
        fixed["r1_lactate"] = 1.0 / options.t1_lactate_s

    def values_of(x: np.ndarray) -> dict[str, float]:
        return {**fixed, **dict(zip(names, (float(v) for v in x), strict=True))}

    def residuals(x: np.ndarray) -> np.ndarray:
        model_pyr, model_lac = _model_signals(values_of(x), t, pyruvate_mz, options)
        modelled = (
            model_lac if model_pyr is None else np.concatenate([model_pyr, model_lac])
        )
        return modelled - observed

    try:
        solution = least_squares(
            residuals,
            np.clip(start_values, lower, upper),
            bounds=(lower, upper),
            x_scale="jac",
            ftol=_SOLVER_TOLERANCE,
            xtol=_SOLVER_TOLERANCE,
            gtol=_SOLVER_TOLERANCE,
        )
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return unsuccessful("failed", t.size)
    if not solution.success or not np.all(np.isfinite(solution.fun)):
        return unsuccessful("failed", t.size)

    rss = float(solution.fun @ solution.fun)
    degrees_of_freedom = observed.size - len(names)
    jacobian = solution.jac
    covariance = np.linalg.pinv(jacobian.T @ jacobian) * rss / degrees_of_freedom
    errors = dict(
        zip(names, np.sqrt(np.clip(np.diag(covariance), 0, None)), strict=True)
    )

    values = values_of(solution.x)
    model_pyr, model_lac = _model_signals(values, t, pyruvate_mz, options)
    full_pyruvate = empty.copy()
    full_lactate = empty.copy()
    full_lactate[start:] = model_lac * scale
    if model_pyr is not None:
        full_pyruvate[start:] = model_pyr * scale
    return _CurveFit(
        status="success",
        parameters=values,
        standard_errors=errors,
        model_pyruvate=full_pyruvate,
        model_lactate=full_lactate,
        start_time_s=start_time,
        frame_count=int(t.size),
        rss=rss * scale**2,
    )


def _physical_parameters(fit: _CurveFit) -> dict[str, float]:
    """Return the output variables of one fit: rates in 1/s and T1 in s."""
    values = fit.parameters
    errors = fit.standard_errors
    if fit.status != "success":
        return {}
    result = {
        "k_pl_per_s": values["k_pl"],
        "k_pl_std_per_s": errors["k_pl"],
    }
    if "k_lp" in errors:
        result["k_lp_per_s"] = values["k_lp"]
        result["k_lp_std_per_s"] = errors["k_lp"]
    for metabolite in ("pyruvate", "lactate"):
        key = f"r1_{metabolite}"
        if key not in values:
            continue
        rate = values[key]
        result[f"t1_{metabolite}_s"] = 1.0 / rate
        # Standard error of 1/R from that of R, to first order.
        result[f"t1_{metabolite}_std_s"] = errors.get(key, np.nan) / rate**2
    return result


def _result_dataset(
    fits: list[_CurveFit],
    pyruvate: xr.DataArray,
    lactate: xr.DataArray,
    time_s: np.ndarray,
    curve_shape: tuple[int, ...],
    options: _FitOptions,
) -> xr.Dataset:
    """Assemble the per-curve fits into a labelled Dataset."""
    time_dim = pyruvate.dims[-1]
    template = pyruvate.isel({time_dim: 0}, drop=True)
    curve_dims = template.dims

    def parameter_map(values: list[float]) -> xr.DataArray:
        return xr.DataArray(
            np.array(values, dtype=np.float64).reshape(curve_shape),
            dims=curve_dims,
            coords=template.coords,
        )

    def curve_map(name: str) -> xr.DataArray:
        stacked = np.stack([getattr(fit, name) for fit in fits])
        return xr.DataArray(
            stacked.reshape(pyruvate.shape),
            dims=pyruvate.dims,
            coords=pyruvate.coords,
        )

    physical = [_physical_parameters(fit) for fit in fits]
    names = ["k_pl_per_s", "k_pl_std_per_s"]
    if options.reverse_conversion:
        names += ["k_lp_per_s", "k_lp_std_per_s"]
    names += ["t1_lactate_s", "t1_lactate_std_s"]
    if options.model == "two_site":
        names += ["t1_pyruvate_s", "t1_pyruvate_std_s"]

    variables = {
        name: parameter_map([values.get(name, np.nan) for values in physical])
        for name in names
    }
    variables["model_lactate"] = curve_map("model_lactate")
    if options.model == "two_site":
        variables["model_pyruvate"] = curve_map("model_pyruvate")
    for name, signal in (("signal_pyruvate", pyruvate), ("signal_lactate", lactate)):
        variables[name] = xr.DataArray(
            np.asarray(signal.values, dtype=np.float64),
            dims=pyruvate.dims,
            coords=pyruvate.coords,
        )
    variables["frame_time_s"] = xr.DataArray(
        np.asarray(time_s, dtype=np.float64), dims=(time_dim,)
    )
    variables["fit_start_time_s"] = parameter_map([fit.start_time_s for fit in fits])
    variables["fit_frame_count"] = parameter_map(
        [fit.frame_count for fit in fits]
    ).astype(np.int64)
    variables["fit_rss"] = parameter_map([fit.rss for fit in fits])
    variables["fit_status"] = xr.DataArray(
        np.array([fit.status for fit in fits], dtype=str).reshape(curve_shape),
        dims=curve_dims,
        coords=template.coords,
    )

    units = {
        "k_pl_per_s": "1/s",
        "k_pl_std_per_s": "1/s",
        "k_lp_per_s": "1/s",
        "k_lp_std_per_s": "1/s",
        "t1_lactate_s": "s",
        "t1_lactate_std_s": "s",
        "t1_pyruvate_s": "s",
        "t1_pyruvate_std_s": "s",
        "fit_start_time_s": "s",
        "frame_time_s": "s",
    }
    for name, unit in units.items():
        if name in variables:
            variables[name].attrs["units"] = unit
    signal_units = pyruvate.attrs.get("units")
    if signal_units is not None:
        for name in (
            "model_lactate",
            "model_pyruvate",
            "signal_pyruvate",
            "signal_lactate",
        ):
            if name in variables:
                variables[name].attrs["units"] = signal_units

    attrs = {
        "model": options.model,
        "reverse_conversion": int(options.reverse_conversion),
        "pyruvate_flip_angle_deg": options.flip_angles_deg[0],
        "lactate_flip_angle_deg": options.flip_angles_deg[1],
        "t1_bounds_s": list(options.t1_bounds_s),
        "t1_lactate_fixed_s": (
            "fitted" if options.t1_lactate_s is None else options.t1_lactate_s
        ),
    }
    if options.model == "two_site":
        attrs["t1_pyruvate_fixed_s"] = (
            "fitted" if options.t1_pyruvate_s is None else options.t1_pyruvate_s
        )
    if signal_units is not None:
        attrs["units"] = signal_units
    return xr.Dataset(variables, attrs=attrs)
