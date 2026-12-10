"""Fit history of the fitting tools of the browser viewer.

Every fitting tool of :class:`~hypermri.visualization.scan_view.ScanView`
keeps each of its runs in a :class:`FitHistory`: the spectral fit, the curve
fit (ADC, T2, T1), IDEAL and kinetics. A later run never replaces an earlier
one; the row "History" of the tool has one button per run, and a click shows
that run again with the settings it used. A new fitting tool keeps its runs
the same way.

A run is a small frozen dataclass of its tool (for example
:class:`~hypermri.visualization.curve_fit_tool.CurveFitRun`) with the result,
a copy of the tool settings (:func:`kept_settings`) and the properties
``label`` (button text) and ``description`` (tooltip). The history lives only
as long as the view; nothing is written to the scan or to disk. This module
builds no widgets.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields, replace
from typing import Any, Generic, Protocol, TypeVar

__all__ = [
    "FitHistory",
    "HistoryRun",
    "kept_settings",
    "restore_settings",
]


class HistoryRun(Protocol):
    """What a run of a fit history shows in the browser."""

    @property
    def label(self) -> str:
        """Short button text, starting with the run number."""

    @property
    def description(self) -> str:
        """Longer tooltip text, starting with ``"Fit <number>"``."""


RunT = TypeVar("RunT", bound=HistoryRun)
StateT = TypeVar("StateT")


@dataclass
class FitHistory(Generic[RunT]):
    """Every run of one fitting tool of a view and which one is shown.

    Attributes
    ----------
    tool : str
        Tool name for error messages, for example ``"Curve fit"``.
    runs : list
        Runs in the order they were made; run ``i`` has number ``i + 1``.
    views : list
        Per run, what the view needs besides the run to show it again (the
        spectral fit keeps its spectra and alignment state); None for tools
        that need nothing.
    shown : int or None
        Position of the shown run, or None when the shown result is none
        of the runs (for example aligned spectra).
    """

    tool: str
    runs: list[RunT] = field(default_factory=list)
    views: list[Any] = field(default_factory=list)
    shown: int | None = None

    @property
    def next_number(self) -> int:
        """Number of the next run, counted from 1."""
        return len(self.runs) + 1

    def record(self, run: RunT, view: Any = None) -> None:
        """Add a run and mark it as shown.

        Parameters
        ----------
        run : HistoryRun
            New run; its number should be :attr:`next_number`.
        view : Any, optional
            What the view needs to show the run again, see :attr:`views`.
            Kept, not copied.
        """
        self.runs.append(run)
        self.views.append(view)
        self.shown = len(self.runs) - 1

    def select(self, index: int) -> tuple[RunT, Any]:
        """Mark run ``index`` as shown and return it with its view state.

        Parameters
        ----------
        index : int
            Zero-based position of the run, as the browser sends it.

        Returns
        -------
        tuple
            The run and its entry of :attr:`views`.

        Raises
        ------
        ValueError
            If there is no run at ``index``; the history is unchanged.
        """
        if not 0 <= index < len(self.runs):
            raise ValueError(
                f"{self.tool} history: there is no fit {index + 1}; "
                f"the history has {len(self.runs)}."
            )
        self.shown = index
        return self.runs[index], self.views[index]

    def browser_items(self) -> list[dict[str, Any]]:
        """Return the history as the browser shows it.

        Returns
        -------
        list of dict
            Per run ``{"label", "title", "shown"}``: button text, tooltip
            and whether it is the shown run. Can be sent as JSON.
        """
        return [
            {"label": run.label, "title": run.description, "shown": index == self.shown}
            for index, run in enumerate(self.runs)
        ]


def kept_settings(state: StateT) -> StateT:
    """Return a copy of tool settings for a history run.

    Parameters
    ----------
    state : dataclass
        Tool state with a ``message`` field. Not modified.

    Returns
    -------
    dataclass
        Deep copy with an empty ``message``, so later changes of the tool
        do not change the run.
    """
    return replace(copy.deepcopy(state), message="")


def restore_settings(state: StateT, settings: StateT, message: str) -> None:
    """Give a tool the settings of a history run.

    Parameters
    ----------
    state : dataclass
        Tool state; every field is replaced by a copy of the field of
        ``settings``, then ``message`` is set.
    settings : dataclass
        Settings kept by :func:`kept_settings`. Not modified.
    message : str
        Note for the tool, naming the shown run.
    """
    for item in fields(state):
        setattr(state, item.name, copy.deepcopy(getattr(settings, item.name)))
    state.message = message
