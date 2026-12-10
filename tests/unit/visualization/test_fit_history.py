"""Tests of the fit history shared by the fitting tools of the viewer."""

from dataclasses import dataclass, field

import pytest

from hypermri.visualization.fit_history import (
    FitHistory,
    kept_settings,
    restore_settings,
)


@dataclass(frozen=True)
class _Run:
    number: int

    @property
    def label(self) -> str:
        return f"{self.number} run"

    @property
    def description(self) -> str:
        return f"Fit {self.number}: invented"


@dataclass
class _State:
    names: list[str] = field(default_factory=lambda: ["pyr"])
    limit: float = 1.0
    message: str = ""


def test_fit_history_records_selects_and_lists_its_runs():
    history = FitHistory("Example")
    assert history.next_number == 1 and history.browser_items() == []
    history.record(_Run(1), "view of 1")
    history.record(_Run(history.next_number))
    assert history.shown == 1
    assert history.browser_items() == [
        {"label": "1 run", "title": "Fit 1: invented", "shown": False},
        {"label": "2 run", "title": "Fit 2: invented", "shown": True},
    ]
    assert history.select(0) == (_Run(1), "view of 1")
    assert history.shown == 0

    with pytest.raises(
        ValueError, match="Example history: there is no fit 3; the history has 2"
    ):
        history.select(2)
    assert history.shown == 0


def test_kept_settings_are_a_copy_and_come_back():
    state = _State(message="fitted")
    kept = kept_settings(state)
    assert kept.message == "" and state.message == "fitted"
    state.names.append("lac")
    state.limit = 5.0
    assert kept.names == ["pyr"] and kept.limit == 1.0

    restore_settings(state, kept, "Showing fit 1.")
    assert (state.names, state.limit, state.message) == (["pyr"], 1.0, "Showing fit 1.")
    # The restored list is no alias of the kept one.
    state.names.append("ala")
    assert kept.names == ["pyr"]
