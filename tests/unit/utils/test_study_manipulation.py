from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from hypermri.sequences.base_anatomy import BaseAnatomy
from hypermri.study import StudyError
from hypermri.utils.study.manipulation import (
    _stack_scan_objects,
    find_varying_parameters,
    stack_scans_from_study,
)


class DummyAnatomySequence(BaseAnatomy):
    """Minimal sequence type used to exercise stacked scan construction."""


def test_stacked_sequence_builds_viewer_only_on_request(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "hypermri.visualization.api.plot",
        lambda *a, **kw: calls.append((a, kw)) or "plot-result",
    )
    scans = [
        SimpleNamespace(
            data=xr.DataArray(
                np.full((2, 2), value),
                dims=("read_idx", "phase_idx"),
            )
        )
        for value in (1.0, 2.0)
    ]

    stacked = _stack_scan_objects(
        scan_objects=scans,
        sort_values=[10, 20],
        scan_indices_sorted=[1, 2],
        scan_type_class=DummyAnatomySequence,
        scan_type_name="DummyAnatomySequence",
        stack_dim_name="stack_idx",
        sort_by=None,
        match_orientation_to=None,
        average_repetitions=False,
        return_scan_object=True,
    )

    assert isinstance(stacked, DummyAnatomySequence)
    assert calls == []
    assert "_plotter" not in vars(stacked)
    assert stacked.plot() == "plot-result"
    assert calls[0][0][0] is stacked


class _FakeStudy:
    """Study stand-in whose index holds only some scan numbers."""

    def __init__(self, scans):
        self._scans = scans
        self.dataframe = SimpleNamespace(index=list(scans))

    def __getitem__(self, key):
        if key not in self._scans:
            raise StudyError(f"{key} is not a valid key.")
        return self._scans[key]


def _scan(value, flip_angle_deg, data=True):
    return SimpleNamespace(
        data=(
            xr.DataArray(np.full((2, 2), value), dims=("read_idx", "phase_idx"))
            if data
            else None
        ),
        params={
            "flip_angle_deg": flip_angle_deg,
            "tr_ms": 50.0,
            "experiment_number": int(value),
        },
    )


def test_stacking_skips_missing_indices_and_reports_them():
    study = _FakeStudy({8: _scan(8, 10.0), 11: _scan(11, 20.0), 13: _scan(13, 10.0)})

    with pytest.warns(UserWarning, match=r"not in the study: 9, 10, 12"):
        stacked = stack_scans_from_study(
            study,
            scan_indices=range(8, 14),
            stack_dim_name="run_idx",
            return_scan_object=False,
        )

    assert stacked.sizes["run_idx"] == 3
    assert stacked.attrs["scan_indices"] == [8, 11, 13]
    assert list(stacked.attrs["skipped_scan_indices"]) == [9, 10, 12]
    assert stacked.attrs["varying_parameters"] == {
        "flip_angle_deg": {8: 10.0, 11: 20.0, 13: 10.0}
    }
    np.testing.assert_array_equal(stacked.isel(read_idx=0, phase_idx=0), [8, 11, 13])


def test_stacking_skips_scans_without_data():
    study = _FakeStudy({1: _scan(1, 10.0), 2: _scan(2, 10.0, data=False)})

    with pytest.warns(UserWarning, match=r"neither data nor scanner_data: 2"):
        stacked = stack_scans_from_study(study, [1, 2], return_scan_object=False)

    assert stacked.attrs["scan_indices"] == [1]
    assert stacked.attrs["varying_parameters"] == {}


def test_stacking_fails_when_no_requested_index_exists():
    study = _FakeStudy({1: _scan(1, 10.0)})

    with pytest.raises(ValueError, match=r"none of the requested indices \[5, 6\]"):
        stack_scans_from_study(study, [5, 6])


def test_stacking_along_a_parameter_uses_its_values_as_coordinate():
    study = _FakeStudy({1: _scan(1, 30.0), 2: _scan(2, 10.0), 3: _scan(3, 20.0)})

    stacked = stack_scans_from_study(
        study,
        [1, 2, 3],
        stack_dim_name="flip_angle_deg",
        sort_by=lambda scan: scan.params["flip_angle_deg"],
        return_scan_object=False,
    )

    np.testing.assert_array_equal(stacked["flip_angle_deg"], [10.0, 20.0, 30.0])
    np.testing.assert_array_equal(stacked["scan_index"], [2, 3, 1])
    assert stacked["scan_index"].dims == ("flip_angle_deg",)


def test_stacking_along_a_time_stamp_gives_local_datetime64():
    utc_plus_3 = timezone(timedelta(hours=3))
    scans = {}
    for idx, minute in ((1, 0), (2, 5)):
        scans[idx] = _scan(idx, 10.0)
        scans[idx].params["measurement_time"] = datetime(
            2026, 3, 1, 12, minute, tzinfo=utc_plus_3
        )

    stacked = stack_scans_from_study(
        _FakeStudy(scans),
        [1, 2],
        stack_dim_name="measurement_time",
        return_scan_object=False,
    )

    coord = stacked["measurement_time"]
    assert coord.dtype == np.dtype("datetime64[ns]")
    assert coord.values[1] - coord.values[0] == np.timedelta64(5, "m")
    assert str(coord.values[0]).startswith("2026-03-01T12:00")
    assert coord.attrs["timezone"] == "UTC+03:00"


def test_stacking_along_a_multi_valued_parameter_keeps_scan_indices(capsys):
    scans = {idx: _scan(idx, 10.0) for idx in (4, 7)}
    for scan in scans.values():
        scan.params["matrix"] = [32, 32]

    stacked = stack_scans_from_study(
        _FakeStudy(scans), [4, 7], stack_dim_name="matrix", return_scan_object=False
    )

    np.testing.assert_array_equal(stacked["matrix"], [4, 7])
    assert "scan_index" not in stacked.coords
    assert "more than one value per scan" in capsys.readouterr().out


def test_find_varying_parameters_skips_missing_indices():
    study = _FakeStudy({8: _scan(8, 10.0), 11: _scan(11, 20.0), 13: _scan(13, 10.0)})

    with pytest.warns(UserWarning, match=r"not compared, 3 were:\n.*: 9, 10, 12"):
        varying = find_varying_parameters(study, range(8, 14))

    assert varying == {"flip_angle_deg": {8: 10.0, 11: 20.0, 13: 10.0}}


def test_find_varying_parameters_fails_when_no_requested_index_exists():
    study = _FakeStudy({1: _scan(1, 10.0)})

    with pytest.raises(ValueError, match=r"parameter comparison: none .* \[5\]"):
        find_varying_parameters(study, [5])


def test_find_varying_parameters_compares_arrays_and_missing_keys():
    study = _FakeStudy(
        {
            1: SimpleNamespace(
                params={"te_ms": np.array([1.0, np.nan]), "a": 1, "b": 2}
            ),
            2: SimpleNamespace(params={"te_ms": np.array([1.0, np.nan]), "a": 2}),
        }
    )

    assert find_varying_parameters(study) == {
        "a": {1: 1, 2: 2},
        "b": {1: 2, 2: None},
    }
    assert find_varying_parameters(study, ignore=("a", "b")) == {}
