"""State and steps of the "kinetics" tool of the browser viewer.

After the spectral fit tool has fitted the spectra of a dynamic acquisition, the
fitted amplitudes of pyruvate and lactate in every voxel form two curves
along the repetitions. The kinetics tool fits the pyruvate-to-lactate
conversion rate kPL (in 1/s) to these curves with
:func:`~hypermri.analysis.spectroscopy.fit_pyruvate_lactate_kinetics`.

The tool is offered when a spectral fit exists whose ``fit_amps`` run along
``repetition_idx`` with more than one entry and whose line names are
recognised as pyruvate and lactate
(:func:`~hypermri.analysis.spectroscopy.pyruvate_and_lactate_names`). The
user may choose other lines, the model, the flip angles and optional fixed
values. Every run is kept as a :class:`KineticsRun` in the fit history of
the view (:class:`~hypermri.visualization.fit_history.FitHistory`);
:func:`restore_kinetics_run` brings back its settings. This module only
keeps the settings, checks them and prepares what the browser shows; it
builds no widgets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import xarray as xr

from hypermri.analysis.spectroscopy.conversion_kinetics import (
    KINETIC_MODELS,
    fit_pyruvate_lactate_kinetics,
    pyruvate_and_lactate_names,
)
from hypermri.visualization.fit_history import kept_settings, restore_settings

__all__ = [
    "TIME_DIM",
    "KineticsRun",
    "KineticsToolState",
    "kinetics_maps",
    "kinetics_model_courses",
    "kinetics_offered",
    "kinetics_run",
    "kinetics_settings",
    "kinetics_summary",
    "kinetics_table",
    "restore_kinetics_run",
    "run_kinetics",
    "set_kinetics_option",
]

#: Dimension of the fitted amplitudes along which the conversion is fitted.
TIME_DIM = "repetition_idx"

# Settings that hold a positive number in the given unit, or None.
_OPTIONAL_POSITIVE = {
    "t1_lactate_s": "s",
    "start_time_s": "s",
    "frame_interval_s": "s",
}
_FLIP_ANGLES = ("pyruvate_flip_angle_deg", "lactate_flip_angle_deg")


@dataclass
class KineticsToolState:
    """Settings and last note of the kinetics tool.

    The object is changed in place by :func:`set_kinetics_option` and by the
    viewer, which writes ``message``.

    Attributes
    ----------
    pyruvate_name, lactate_name : str or None
        Line of the spectral fit used as pyruvate and as lactate. None takes
        the line recognised by
        :func:`~hypermri.analysis.spectroscopy.pyruvate_and_lactate_names`.
    model : str
        ``"measured_pyruvate"`` (the measured pyruvate curve drives the
        lactate curve) or ``"two_site"`` (both curves are modelled), see
        :data:`~hypermri.analysis.spectroscopy.KINETIC_MODELS`.
    reverse_conversion : bool
        Also fit the lactate-to-pyruvate rate kLP; only with ``"two_site"``.
    pyruvate_flip_angle_deg, lactate_flip_angle_deg : float or None
        Excitation flip angle of each line in degrees. None takes the flip
        angle of the scan (``flipangle_deg``) when it is known.
    t1_lactate_s : float or None
        Fixed lactate T1 in s; None fits it.
    start_time_s : float or None
        Time in s of the first frame that is fitted; None lets the fit choose
        (first frame, or the pyruvate maximum for ``"two_site"``).
    frame_interval_s : float or None
        Time between two repetitions in s. It replaces the ``time``
        coordinate of the data. None uses that coordinate.
    message : str
        Last note or error shown below the tool.
    """

    pyruvate_name: str | None = None
    lactate_name: str | None = None
    model: str = "measured_pyruvate"
    reverse_conversion: bool = False
    pyruvate_flip_angle_deg: float | None = None
    lactate_flip_angle_deg: float | None = None
    t1_lactate_s: float | None = None
    start_time_s: float | None = None
    frame_interval_s: float | None = None
    message: str = ""


def _line_names(fit_results: xr.Dataset | None) -> list[str]:
    """Return the line names of a spectral fit that runs along TIME_DIM."""
    if fit_results is None or "fit_amps" not in fit_results:
        return []
    amps = fit_results["fit_amps"]
    if "metabolite" not in amps.dims or amps.sizes.get(TIME_DIM, 0) < 2:
        return []
    return [str(name) for name in amps.coords["metabolite"].values]


def kinetics_offered(fit_results: xr.Dataset | None) -> bool:
    """Return whether the kinetics tool applies to a spectral fit.

    Parameters
    ----------
    fit_results : xarray.Dataset or None
        Result of the spectral fit tool. Not modified.

    Returns
    -------
    bool
        True when ``fit_amps`` has a ``metabolite`` dimension, more than one
        entry along :data:`TIME_DIM`, and line names recognised as pyruvate
        and lactate.
    """
    pyruvate, lactate = pyruvate_and_lactate_names(_line_names(fit_results))
    return pyruvate is not None and lactate is not None


def _optional_number(value: Any) -> float | None:
    """Return None for an empty entry, else the entry as a float."""
    if value is None or str(value).strip() == "":
        return None
    return float(value)


def set_kinetics_option(state: KineticsToolState, name: str, value: Any) -> None:
    """Change one setting of the kinetics tool.

    Parameters
    ----------
    state : KineticsToolState
        Tool state; the attribute ``name`` is replaced.
    name : str
        ``"pyruvate_name"`` or ``"lactate_name"`` (a line name, or None or
        an empty text for the recognised line), ``"model"`` (one of
        :data:`~hypermri.analysis.spectroscopy.KINETIC_MODELS`),
        ``"reverse_conversion"`` (converted to bool),
        ``"pyruvate_flip_angle_deg"`` or ``"lactate_flip_angle_deg"`` (a
        number above 0 and below 90, or empty for the scan's flip angle),
        ``"t1_lactate_s"``, ``"start_time_s"`` or ``"frame_interval_s"`` (a
        number, or empty to leave it to the fit or the data).
    value : Any
        New value.

    Raises
    ------
    ValueError
        If the setting does not exist or the value is not valid for it.
    """
    if name in ("pyruvate_name", "lactate_name"):
        text = "" if value is None else str(value).strip()
        setattr(state, name, text or None)
    elif name == "model":
        if value not in KINETIC_MODELS:
            raise ValueError(
                f"Kinetics: unknown model {value!r}; choose one of "
                f"{', '.join(KINETIC_MODELS)}."
            )
        state.model = str(value)
        if state.model != "two_site":
            state.reverse_conversion = False
    elif name == "reverse_conversion":
        state.reverse_conversion = bool(value)
    elif name in _FLIP_ANGLES:
        try:
            angle = _optional_number(value)
        except ValueError:
            angle = np.nan
        if angle is not None and not 0.0 < angle < 90.0:
            raise ValueError(
                "Kinetics: a flip angle must be a number between 0 and 90 "
                "degrees; leave it empty to use the flip angle of the scan."
            )
        setattr(state, name, angle)
    elif name in _OPTIONAL_POSITIVE:
        try:
            number = _optional_number(value)
        except ValueError:
            number = np.nan
        if number is not None and not (np.isfinite(number) and number >= 0):
            raise ValueError(
                f"Kinetics: {name} must be a number in s that is not negative; "
                "leave it empty to let the fit or the data decide."
            )
        if name in ("t1_lactate_s", "frame_interval_s") and number == 0:
            raise ValueError(f"Kinetics: {name} must be larger than 0 s.")
        setattr(state, name, number)
    else:
        raise ValueError(
            f"Kinetics: unknown setting {name!r}; choose 'pyruvate_name', "
            "'lactate_name', 'model', 'reverse_conversion', "
            "'pyruvate_flip_angle_deg', 'lactate_flip_angle_deg', "
            "'t1_lactate_s', 'start_time_s' or 'frame_interval_s'."
        )


def _chosen(
    state: KineticsToolState,
    fit_results: xr.Dataset | None,
    scan_flip_angle_deg: float | None,
) -> dict[str, Any]:
    """Return the line names and flip angles in effect for a fit."""
    names = _line_names(fit_results)
    pyruvate, lactate = pyruvate_and_lactate_names(names)
    if state.pyruvate_name in names:
        pyruvate = state.pyruvate_name
    if state.lactate_name in names:
        lactate = state.lactate_name
    scan_angle = scan_flip_angle_deg
    if scan_angle is not None and not 0.0 < scan_angle < 90.0:
        scan_angle = None
    return {
        "lines": names,
        "pyruvate_name": pyruvate,
        "lactate_name": lactate,
        "pyruvate_flip_angle_deg": (
            scan_angle
            if state.pyruvate_flip_angle_deg is None
            else state.pyruvate_flip_angle_deg
        ),
        "lactate_flip_angle_deg": (
            scan_angle
            if state.lactate_flip_angle_deg is None
            else state.lactate_flip_angle_deg
        ),
    }


def run_kinetics(
    fit_results: xr.Dataset,
    state: KineticsToolState,
    *,
    scan_flip_angle_deg: float | None = None,
    frame_times: xr.DataArray | None = None,
) -> tuple[xr.Dataset, str, str]:
    """Fit the conversion rate kPL to the fitted amplitudes of every voxel.

    The curves are the magnitudes ``|fit_amps|`` (a.u.) of the chosen
    pyruvate and lactate lines along :data:`TIME_DIM`.

    Parameters
    ----------
    fit_results : xarray.Dataset
        Spectral fit with complex ``fit_amps`` over ``metabolite``,
        :data:`TIME_DIM` and the voxel dimensions. Not modified.
    state : KineticsToolState
        Tool settings. Not modified.
    scan_flip_angle_deg : float or None, optional
        Flip angle of the scan in degrees, used for a line whose flip angle
        is not entered.
    frame_times : xarray.DataArray or None, optional
        Acquisition time of each repetition in s, along :data:`TIME_DIM`
        (the ``time`` coordinate of the shown data). Used when
        ``fit_amps`` has no ``time`` coordinate and no frame interval is
        entered.

    Returns
    -------
    result : xarray.Dataset
        The result of
        :func:`~hypermri.analysis.spectroscopy.fit_pyruvate_lactate_kinetics`.
    pyruvate_name, lactate_name : str
        Lines used as pyruvate and as lactate.

    Raises
    ------
    ValueError
        If the fit has no such lines, a flip angle is unknown, the frame
        times are missing or not in s, or an option is rejected by the fit.
    """
    chosen = _chosen(state, fit_results, scan_flip_angle_deg)
    pyruvate_name, lactate_name = chosen["pyruvate_name"], chosen["lactate_name"]
    if pyruvate_name is None or lactate_name is None:
        raise ValueError(
            "Kinetics: the spectral fit needs a pyruvate and a lactate line "
            f"along {TIME_DIM!r} with more than one entry; choose them by name."
        )
    if pyruvate_name == lactate_name:
        raise ValueError("Kinetics: choose two different lines.")
    for line in ("pyruvate", "lactate"):
        if chosen[f"{line}_flip_angle_deg"] is None:
            raise ValueError(
                f"Kinetics: the flip angle of the scan is unknown; enter the "
                f"{line} flip angle in degrees."
            )
    amplitudes = np.abs(fit_results["fit_amps"])
    if state.frame_interval_s is not None:
        amplitudes = amplitudes.drop_vars("time", errors="ignore")
    elif "time" not in amplitudes.coords and frame_times is not None:
        if (
            frame_times.dims == (TIME_DIM,)
            and frame_times.size == amplitudes.sizes[TIME_DIM]
        ):
            amplitudes = amplitudes.assign_coords(time=frame_times)
    result = fit_pyruvate_lactate_kinetics(
        amplitudes.sel(metabolite=pyruvate_name, drop=True),
        amplitudes.sel(metabolite=lactate_name, drop=True),
        pyruvate_flip_angle_deg=chosen["pyruvate_flip_angle_deg"],
        lactate_flip_angle_deg=chosen["lactate_flip_angle_deg"],
        model=state.model,
        reverse_conversion=state.reverse_conversion,
        t1_lactate_s=state.t1_lactate_s,
        start_time_s=state.start_time_s,
        frame_interval_s=state.frame_interval_s,
        time_dim=TIME_DIM,
    )
    return result, pyruvate_name, lactate_name


def kinetics_maps(result: xr.Dataset) -> xr.Dataset:
    """Return the numerical per-voxel results of a kinetics fit as maps.

    Parameters
    ----------
    result : xarray.Dataset
        Result of :func:`run_kinetics`. Not modified.

    Returns
    -------
    xarray.Dataset
        Every numerical variable without :data:`TIME_DIM`: the rates in 1/s,
        the T1 values in s, their standard errors, the start time, the
        number of fitted frames and the residual sum of squares. The model
        curves and the text ``fit_status`` are left out; scalar leftover
        coordinates are dropped.
    """
    maps = {
        name: variable
        for name, variable in result.data_vars.items()
        if TIME_DIM not in variable.dims and variable.dtype.kind in "biuf"
    }
    scalars = [name for name, coord in result.coords.items() if coord.ndim == 0]
    return xr.Dataset(maps).drop_vars(scalars, errors="ignore")


def kinetics_summary(result: xr.Dataset) -> str:
    """Return a one-line note on a finished kinetics fit.

    Parameters
    ----------
    result : xarray.Dataset
        Result of :func:`run_kinetics`. Not modified.

    Returns
    -------
    str
        Number of voxels, how many were fitted, the median kPL in 1/s and,
        for failed voxels, the count of each status.
    """
    status = np.asarray(result["fit_status"].values).ravel()
    n_success = int(np.sum(status == "success"))
    note = f"Kinetics: {n_success} of {status.size} voxels fitted"
    rate = np.asarray(result["k_pl_per_s"].values, dtype=float)
    if np.any(np.isfinite(rate)):
        note += f", median kPL {np.nanmedian(rate):.3g} 1/s"
    others = {
        str(value): int(np.sum(status == value))
        for value in np.unique(status)
        if value != "success"
    }
    if others:
        note += " (" + ", ".join(f"{n} {name}" for name, n in others.items()) + ")"
    return note + "."


# Columns of the result table: (value, standard error, label).
_TABLE_COLUMNS = (
    ("k_pl_per_s", "k_pl_std_per_s", "kPL 1/s"),
    ("k_lp_per_s", "k_lp_std_per_s", "kLP 1/s"),
    ("t1_lactate_s", "t1_lactate_std_s", "T1 lac s"),
    ("t1_pyruvate_s", "t1_pyruvate_std_s", "T1 pyr s"),
    ("fit_start_time_s", None, "start s"),
    ("fit_frame_count", None, "frames"),
)


def _voxel(result: xr.Dataset, indices: dict[str, int]) -> dict[str, int]:
    """Return the clamped position of one voxel in the per-voxel results."""
    return {
        dim: min(max(int(indices.get(dim, 0)), 0), size - 1)
        for dim, size in result["k_pl_per_s"].sizes.items()
    }


def _json_number(value: Any) -> float | None:
    """Return a finite number as float, anything else as None."""
    number = float(value)
    return number if np.isfinite(number) else None


def kinetics_table(result: xr.Dataset, indices: dict[str, int]) -> dict[str, Any]:
    """Return the kinetics results of one voxel as a small table.

    The browser shows this table in the kinetics tool for the selected
    voxel, like the result table of the spectral fit tool.

    Parameters
    ----------
    result : xarray.Dataset
        Result of :func:`run_kinetics`. Not modified.
    indices : dict of str to int
        Zero-based position of the voxel along the dimensions of the result
        other than :data:`TIME_DIM`. Missing dimensions count as 0; indices
        outside a dimension are clamped to it.

    Returns
    -------
    dict
        ``columns``: one ``{"name", "label", "value", "error", "status"}``
        per result present in ``result``: kPL and, for the two-site model
        with reverse conversion, kLP in 1/s; the lactate T1 and, for the
        two-site model, the pyruvate T1 in s; the start time of the fit in s
        and the number of fitted frames. ``value`` and ``error`` (standard
        error, None where none is reported) are floats or None for a failed
        fit. ``status`` is ``"fixed"`` for a lactate T1 that was entered,
        else ``""``. ``fit_status`` is the status text of the voxel
        (``"success"``, ``"failed"``, ``"too_few_frames"`` or
        ``"non_finite"``). The result can be sent as JSON.
    """
    voxel = _voxel(result, indices)
    fixed_t1 = result.attrs.get("t1_lactate_fixed_s", "fitted") != "fitted"
    columns = []
    for name, error_name, label in _TABLE_COLUMNS:
        if name not in result:
            continue
        error = None
        if error_name is not None and error_name in result:
            error = _json_number(result[error_name].isel(voxel))
        columns.append(
            {
                "name": name,
                "label": label,
                "value": _json_number(result[name].isel(voxel)),
                "error": error,
                "status": "fixed" if name == "t1_lactate_s" and fixed_t1 else "",
            }
        )
    return {
        "columns": columns,
        "fit_status": str(result["fit_status"].isel(voxel).values),
    }


def kinetics_model_courses(
    result: xr.Dataset, indices: dict[str, int]
) -> list[dict[str, Any]]:
    """Return the model curves of one voxel for the time panel.

    Parameters
    ----------
    result : xarray.Dataset
        Result of :func:`run_kinetics`. Not modified.
    indices : dict of str to int
        Zero-based position of the voxel along the dimensions of the result
        other than :data:`TIME_DIM`. Missing dimensions count as 0; indices
        outside a dimension are clamped to it.

    Returns
    -------
    list of dict
        One dict per modelled line (lactate, and pyruvate for
        ``"two_site"``) with ``line`` (``"pyruvate"`` or ``"lactate"``),
        ``name`` (legend text with kPL ± its standard error in 1/s) and
        ``y`` (model curve in a.u. along :data:`TIME_DIM`, None before the
        fit start or where the fit failed, so the result can be sent as
        JSON).
    """
    voxel = _voxel(result, indices)
    rate = float(result["k_pl_per_s"].isel(voxel))
    error = float(result["k_pl_std_per_s"].isel(voxel))
    label = "model"
    if np.isfinite(rate):
        label += f" (kPL {rate:.3g}"
        label += f" ± {error:.2g} 1/s)" if np.isfinite(error) else " 1/s)"
    courses = []
    for line in ("pyruvate", "lactate"):
        variable = f"model_{line}"
        if variable not in result:
            continue
        values = np.asarray(result[variable].isel(voxel).values, dtype=float)
        courses.append(
            {
                "line": line,
                "name": f"{line} {label}",
                "y": [float(v) if np.isfinite(v) else None for v in values],
            }
        )
    return courses


def kinetics_settings(
    state: KineticsToolState,
    fit_results: xr.Dataset | None,
    *,
    scan_flip_angle_deg: float | None = None,
    axis_has_time: bool = False,
) -> dict[str, Any]:
    """Return the kinetics tool state as sent to the browser.

    Parameters
    ----------
    state : KineticsToolState
        Tool settings. Not modified.
    fit_results : xarray.Dataset or None
        Result of the spectral fit tool. Not modified.
    scan_flip_angle_deg : float or None, optional
        Flip angle of the scan in degrees, shown for empty flip angles.
    axis_has_time : bool, optional
        Whether the data or the fit carry a ``time`` coordinate along
        :data:`TIME_DIM`; without one the frame interval must be entered.

    Returns
    -------
    dict
        ``offered`` (:func:`kinetics_offered`); when offered also ``lines``
        (all line names), the chosen line names, the settings, the flip
        angles in effect (``*_flip_angle_deg`` entered, ``scan_*`` used when
        empty), ``models`` and ``axis_has_time``. Always ``message``.
    """
    if not kinetics_offered(fit_results):
        return {"offered": False, "message": state.message}
    chosen = _chosen(state, fit_results, scan_flip_angle_deg)
    return {
        "offered": True,
        "lines": chosen["lines"],
        "pyruvate_name": chosen["pyruvate_name"],
        "lactate_name": chosen["lactate_name"],
        "model": state.model,
        "models": list(KINETIC_MODELS),
        "reverse_conversion": state.reverse_conversion,
        "pyruvate_flip_angle_deg": state.pyruvate_flip_angle_deg,
        "lactate_flip_angle_deg": state.lactate_flip_angle_deg,
        "scan_flip_angle_deg": _chosen(
            KineticsToolState(), fit_results, scan_flip_angle_deg
        )["pyruvate_flip_angle_deg"],
        "t1_lactate_s": state.t1_lactate_s,
        "start_time_s": state.start_time_s,
        "frame_interval_s": state.frame_interval_s,
        "axis_has_time": bool(axis_has_time),
        "message": state.message,
    }


@dataclass(frozen=True)
class KineticsRun:
    """One run of the kinetics tool, kept in the fit history of a view.

    A kinetics run belongs to the spectral fit whose amplitudes it fitted;
    showing it again also needs that spectral fit.

    Attributes
    ----------
    number : int
        Position in the history, counted from 1.
    settings : KineticsToolState
        Copy of the settings the run used, with an empty ``message``.
    fit_results : xarray.Dataset
        Spectral fit result the run fitted. Kept, not copied.
    result : xarray.Dataset
        Result of :func:`run_kinetics`. Kept, not copied.
    pyruvate_name, lactate_name : str
        Lines of ``fit_results`` used as pyruvate and lactate.
    """

    number: int
    settings: KineticsToolState
    fit_results: xr.Dataset
    result: xr.Dataset
    pyruvate_name: str
    lactate_name: str

    @property
    def label(self) -> str:
        """Short button text: number, model and the two lines."""
        model = self.settings.model.replace("_", " ")
        return f"{self.number} {model} · {self.pyruvate_name} → {self.lactate_name}"

    @property
    def description(self) -> str:
        """Longer text for a tooltip: number and summary of the run."""
        return f"Fit {self.number}: {kinetics_summary(self.result)}"


def kinetics_run(
    state: KineticsToolState,
    number: int,
    fit_results: xr.Dataset,
    result: xr.Dataset,
    pyruvate_name: str,
    lactate_name: str,
) -> KineticsRun:
    """Return a history entry of a kinetics run with a copy of the settings.

    Parameters
    ----------
    state : KineticsToolState
        Settings the run used. Not modified; a copy without ``message`` is
        kept.
    number : int
        Position of the run in the history, counted from 1.
    fit_results : xarray.Dataset
        Spectral fit result the run fitted. Kept, not copied.
    result : xarray.Dataset
        Result of :func:`run_kinetics`. Kept, not copied.
    pyruvate_name, lactate_name : str
        Lines used as pyruvate and lactate, as :func:`run_kinetics` returns
        them.

    Returns
    -------
    KineticsRun
        The new history entry.
    """
    return KineticsRun(
        number, kept_settings(state), fit_results, result, pyruvate_name, lactate_name
    )


def restore_kinetics_run(state: KineticsToolState, run: KineticsRun) -> None:
    """Give the tool the settings of an earlier kinetics run.

    Parameters
    ----------
    state : KineticsToolState
        Tool state; every field is replaced by the run's setting, and
        ``message`` names the run.
    run : KineticsRun
        History entry. Not modified.
    """
    restore_settings(
        state, run.settings, f"Showing fit {run.number}; its settings are back."
    )
