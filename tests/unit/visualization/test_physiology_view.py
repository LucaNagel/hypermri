"""Check the notebook view of breathing rate and temperature.

Samples and scans are invented. The tests create the widgets without a
notebook, change the controls and read the resulting figure, statistics and
files.
"""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from matplotlib.dates import date2num

from hypermri.utils.io import loaders
from hypermri.visualization.physiology import (
    _interrupt_at_gaps,
    _spread_positions,
    plot_physiology,
)


def _time(clock):
    return pd.Timestamp(f"2026-01-02 {clock}")


def _data():
    n_samples = 601
    return pd.DataFrame(
        {
            "Timestamp": pd.date_range(_time("12:00:00"), periods=n_samples, freq="s"),
            "Resp/m": np.linspace(40, 100, n_samples),
            "°C": np.linspace(36, 38, n_samples),
        }
    )


def _scan_times():
    rows = [
        ("FLASH (E3)", "<1H>", "12:01:00", "12:02:00"),
        ("CSI <i>$a$</i>", "<13C>", "12:03:00", "12:04:00"),
        ("CSI <i>$a$</i>", "<13C>", "12:05:00", "12:06:00"),
    ]
    return pd.DataFrame(
        [(name, nucleus, _time(a), _time(b)) for name, nucleus, a, b in rows],
        columns=[
            "name",
            "nucleus",
            "measurement_start_time_obj",
            "measurement_end_time_obj",
        ],
    )


def _signal_labels(view):
    return [axis.get_ylabel() for axis in view.figure.axes if axis.get_ylabel()]


def test_both_signals_and_all_scans_are_shown_first():
    view = plot_physiology(_data(), scan_times=_scan_times())

    assert _signal_labels(view) == ["Breathing rate (1/min)", "Temperature (°C)"]
    assert view._start_field.value == "2026-01-02 12:01:00"
    assert view._end_field.value == "2026-01-02 12:06:00"
    names = [text.get_text() for text in view.figure.axes[0].texts]
    assert names == ["FLASH (E3)", "CSI <i>$a$</i>", "CSI <i>$a$</i>"]
    legend = [text.get_text() for text in view.figure.legends[0].get_texts()]
    assert legend == ["1H scan", "13C scan"]
    view._canvas.draw()


def test_statistics_follow_range_nucleus_and_selection():
    view = plot_physiology(_data(), scan_times=_scan_times())
    assert list(view.statistics["n_samples"]) == [301] * 2 + [61] * 6

    view._nucleus.value = "13C"
    assert (
        list(view.statistics["name"][::2]) == ["Shown range"] + ["CSI <i>$a$</i>"] * 2
    )

    # The two scans have the same name but are selected separately.
    view._scan_list.value = (2,)
    assert list(view.statistics["start"][::2]) == [_time("12:01:00"), _time("12:05:00")]

    view._scan_list.value = ()
    assert list(view.statistics["name"]) == ["Shown range"] * 2

    view._start_field.value = "2026-01-02 12:02:00"
    assert view.statistics.loc[0, "n_samples"] == 241
    assert "52" in view._statistics_table.value


def test_partly_shown_scan_is_evaluated_over_its_whole_duration():
    view = plot_physiology(_data(), scan_times=_scan_times())

    view._start_field.value = "2026-01-02 12:01:30"

    flash = view.statistics[view.statistics["name"] == "FLASH (E3)"]
    assert list(flash["n_samples"]) == [61, 61]


@pytest.mark.parametrize("text", ["noon", "", "2026-01-02 13:00:00"])
def test_invalid_range_is_explained_and_keeps_the_last_range(text):
    view = plot_physiology(_data(), scan_times=_scan_times())
    before = view.statistics

    view._start_field.value = text

    assert view._message.value.startswith("⚠")
    assert view.statistics is before

    view._reset_button.click()
    assert view._message.value == ""
    assert view._start_field.value == "2026-01-02 12:01:00"


def test_dragging_sets_the_range_and_reset_restores_it():
    view = plot_physiology(_data(), scan_times=_scan_times())

    # Both new limits lie after the old range.
    view._on_drag(date2num(_time("12:07:00")), date2num(_time("12:08:00")))

    assert view._start_field.value == "2026-01-02 12:07:00"
    assert view._end_field.value == "2026-01-02 12:08:00"
    assert view._message.value == ""
    assert list(view.statistics["n_samples"]) == [61, 61]

    view._reset_button.click()
    assert view._end_field.value == "2026-01-02 12:06:00"


def test_one_signal_and_manual_limits_use_the_same_figure():
    view = plot_physiology(_data(), scan_times=_scan_times())
    figure = view.figure

    view._display_mode.value = "Temperature"
    view._automatic_limits["°C"].value = False
    for field, value in zip(view._limit_fields["°C"], (30, 40), strict=True):
        field.value = value

    assert view.figure is figure
    assert _signal_labels(view) == ["Temperature (°C)"]
    assert figure.axes[1].get_ylim() == (30, 40)

    view._limit_fields["°C"][0].value = 50
    assert "minimum must be below" in view._limits_message.value


@pytest.mark.parametrize("scan_times", [None, _scan_times().head(0)])
def test_without_scans_the_whole_recording_is_shown(scan_times):
    view = plot_physiology(_data(), scan_times=scan_times)

    assert view._start_field.value == "2026-01-02 12:00:00"
    assert view._end_field.value == "2026-01-02 12:10:00"
    assert view.statistics.loc[0, "n_samples"] == 601


def test_scans_of_another_day_do_not_hide_the_recording():
    scans = _scan_times()
    for column in ("measurement_start_time_obj", "measurement_end_time_obj"):
        scans[column] += pd.Timedelta(days=3)

    view = plot_physiology(_data(), scan_times=scans)

    assert view.statistics.loc[0, "n_samples"] == 601


def test_zero_breathing_rate_is_reported_and_names_are_escaped():
    data = _data()
    data.loc[100:104, "Resp/m"] = 0

    view = plot_physiology(data, scan_times=_scan_times())

    assert "5 samples" in view._statistics_table.value
    assert "CSI &lt;i&gt;$a$&lt;/i&gt;" in view._statistics_table.value


def test_export_saves_samples_statistics_and_plot(tmp_path):
    data, scans = _data(), _scan_times()
    data_before, scans_before = data.copy(), scans.copy()
    folder = tmp_path / "new"
    view = plot_physiology(
        data, scan_times=scans, save_folder=folder, save_name="mouse"
    )

    view._export_button.click()
    samples = pd.read_csv(folder / "mouse_physiological.csv")
    assert len(samples) == 301
    assert samples["scan_name"].value_counts()["no_scan"] == 301 - 3 * 61
    statistics = pd.read_csv(folder / "mouse_statistics.csv")
    assert len(statistics) == len(view.statistics)

    view._export_mode.value = "Selected scans"
    view._scan_list.value = (0,)
    view._export_button.click()
    samples = pd.read_csv(folder / "mouse_physiological.csv")
    assert list(samples["scan_name"].unique()) == ["FLASH (E3)"]
    assert len(samples) == 61

    view._save_plot_button.click()
    assert (folder / "mouse_plot.png").stat().st_size > 0

    pd.testing.assert_frame_equal(data, data_before)
    pd.testing.assert_frame_equal(scans, scans_before)


def test_export_problems_are_shown(tmp_path):
    view = plot_physiology(_data(), save_folder=tmp_path)
    view._export_mode.value = "Selected scans"
    view._export_button.click()
    assert "no samples selected" in view._export_message.value

    view._name_field.value = ""
    view._save_plot_button.click()
    assert "enter a folder and a file name" in view._export_message.value
    assert list(tmp_path.iterdir()) == []


def test_empty_data_and_missing_columns_are_rejected():
    with pytest.raises(ValueError, match="no samples"):
        plot_physiology(_data().head(0))
    with pytest.raises(ValueError, match="data has no column '°C'"):
        plot_physiology(_data().drop(columns="°C"))
    with pytest.raises(ValueError, match="scan_times has no column 'nucleus'"):
        plot_physiology(_data(), scan_times=_scan_times().drop(columns="nucleus"))


def test_line_is_interrupted_only_at_long_gaps():
    times = pd.Series(
        [_time("12:00:00"), _time("12:00:05"), _time("12:01:00"), _time("12:01:01")]
    )

    new_times, values = _interrupt_at_gaps(times, pd.Series([1, 2, 3, 4]))

    np.testing.assert_array_equal(values, [1, 2, np.nan, 3, 4])
    assert len(new_times) == 5


def test_label_positions_keep_their_distance_and_stay_inside():
    positions = np.array([0.0, 0.01, 0.5, 0.501, 0.9, 0.999, 1.0])

    spread = _spread_positions(positions, 0.05)

    assert np.diff(spread).min() >= 0.05 - 1e-12
    assert spread.min() >= 0
    assert spread.max() <= 1
    # The middle pair stays centred on its scans.
    assert spread[2:4].mean() == pytest.approx(0.5005, abs=1e-12)
    np.testing.assert_allclose(
        _spread_positions(np.full(5, 0.3), 0.5), np.linspace(0, 1, 5), atol=1e-12
    )


def test_old_function_warns_and_shows_the_new_view(tmp_path, monkeypatch):
    source = tmp_path / "Trend1.txt"
    shown = []
    monkeypatch.setattr(loaders, "load_physiology", lambda path: _data())
    monkeypatch.setattr(loaders, "load_scan_timing", lambda scan, scans: _scan_times())
    monkeypatch.setattr("IPython.display.display", shown.append)

    with pytest.warns(DeprecationWarning, match="study.plot_physiology"):
        result = loaders.plot_pc_sam_phys_data(
            source, scans=[object()], savepath=tmp_path, savename="mouse"
        )

    assert result is None
    (view,) = shown
    assert view._display_mode.value == "Both"
    assert view._name_field.value == "mouse"
    assert view._folder_field.value == str(tmp_path)
    assert len(view.statistics) == 8


def test_loading_and_importing_the_view_start_no_plotting():
    code = (
        "import sys, hypermri.utils.io.loaders, hypermri.visualization.physiology; "
        "assert not {'matplotlib.pyplot', 'ipympl', 'ipywidgets'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
