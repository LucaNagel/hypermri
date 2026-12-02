"""Check the statistics of breathing rate and temperature.

The samples are invented. Expected values follow by hand from the listed
numbers; 1e-12 allows for rounding only.
"""

import numpy as np
import pandas as pd
import pytest

from hypermri.analysis.physiology import compute_physiology_statistics


def _data():
    return pd.DataFrame(
        {
            "Timestamp": pd.date_range("2026-01-02 12:00:00", periods=5, freq="s"),
            "Resp/m": [0, 50, 60, 80, 90],
            "°C": [np.nan, 36.0, 37.0, 38.0, np.nan],
        }
    )


def _window(name, start, end):
    return {
        "name": name,
        "measurement_start_time_obj": pd.Timestamp(f"2026-01-02 {start}"),
        "measurement_end_time_obj": pd.Timestamp(f"2026-01-02 {end}"),
    }


def test_whole_recording_keeps_zero_breathing_and_ignores_nan():
    table = compute_physiology_statistics(_data())

    assert list(table["signal"]) == ["Breathing rate (1/min)", "Temperature (°C)"]
    assert list(table["n_samples"]) == [5, 3]
    breathing = [0, 90, 56, 60, np.sqrt(4920 / 4)]
    temperature = [36, 38, 37, 37, 1]
    np.testing.assert_allclose(
        table[["min", "max", "mean", "median", "std"]].to_numpy(dtype=float),
        [breathing, temperature],
        rtol=1e-12,
    )


def test_both_window_limits_are_included_and_equal_names_stay_separate():
    windows = pd.DataFrame(
        [
            _window("scan", "12:00:01", "12:00:03"),
            _window("scan", "12:00:04", "12:00:04"),
        ]
    )

    table = compute_physiology_statistics(_data(), windows=windows)

    assert list(table["n_samples"]) == [3, 3, 1, 0]
    assert table.loc[0, "min"] == 50
    assert table.loc[0, "max"] == 80
    assert np.isnan(table.loc[2, "std"])


def test_window_without_samples_has_nan_statistics():
    windows = pd.DataFrame([_window("before", "11:00:00", "11:00:10")])

    table = compute_physiology_statistics(_data(), windows=windows)

    assert list(table["n_samples"]) == [0, 0]
    assert table[["min", "max", "mean", "median", "std"]].isna().all(axis=None)


def test_inputs_are_not_modified():
    data, windows = _data(), pd.DataFrame([_window("a", "12:00:00", "12:00:02")])
    data_before, windows_before = data.copy(), windows.copy()

    compute_physiology_statistics(data, windows=windows)

    pd.testing.assert_frame_equal(data, data_before)
    pd.testing.assert_frame_equal(windows, windows_before)


def test_missing_column_is_named():
    with pytest.raises(ValueError, match="data has no column '°C'"):
        compute_physiology_statistics(_data().drop(columns="°C"))
    with pytest.raises(ValueError, match="windows has no column 'name'"):
        compute_physiology_statistics(_data(), windows=pd.DataFrame())
