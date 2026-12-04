"""Check the loading of PC-SAM text exports and their use by ``Study``.

The exports are invented and only follow the PC-SAM text layout: four header
lines, then one sample per second with decimal commas. No recorded animal data
is read. Times, rates and temperatures are exact values written by the tests.
"""

import logging

import pandas as pd
import pytest

from hypermri import Study
from hypermri.utils.io import loaders
from hypermri.utils.io.loaders import (
    find_pc_sam_exports,
    load_phys_data,
    load_physiology,
    load_scan_timing,
)


def _write_export(
    path,
    samples=((60, "37,1"), (62, "37,2"), (64, "37,3")),
    *,
    start="12:00:05",
    stop="12:00:07",
    source="TEST\\Trend1.trd",
    units='"Seconds", "Resp/m", "°C"',
):
    lines = [
        f'"Source File", "{source}", "Date", "01/02/26", "Output", "x", '
        f'"Start", "{start}", "Stop", "{stop}", "PC-SAM rev 10.03"',
        '"Default Setup"',
        '"Time", "Resp Rate", "Temp 1"',
        units,
        *(f"{second}, {r}, {t}" for second, (r, t) in enumerate(samples, start=1)),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("\r\n".join(lines).encode("ISO-8859-1"))
    return path


def test_samples_start_at_the_recording_start(tmp_path):
    data = load_phys_data(_write_export(tmp_path / "Trend1.txt"))

    expected = list(pd.date_range("2026-01-02 12:00:05", periods=3, freq="s"))
    assert list(data["Timestamp"]) == expected
    assert list(data["Timestamp_end"]) == expected
    assert list(data["Resp/m"]) == [60, 62, 64]
    assert list(data["°C"]) == [37.1, 37.2, 37.3]


def test_recording_past_midnight_ends_on_the_next_day(tmp_path):
    path = _write_export(tmp_path / "t.txt", start="23:59:59", stop="00:00:01")

    data = load_phys_data(path)

    assert data["Timestamp_end"].iloc[-1] == pd.Timestamp("2026-01-03 00:00:01")
    assert list(data["Timestamp"]) == list(data["Timestamp_end"])


def test_missing_sensor_values_become_nan_but_zero_breathing_stays(tmp_path):
    path = _write_export(tmp_path / "t.txt", [(0, "-1"), (-1, "0,0"), (50, "36,5")])

    data = load_phys_data(path)

    assert list(data["°C"].isna()) == [True, True, False]
    assert data["Resp/m"].iloc[0] == 0
    assert list(data["Resp/m"].isna()) == [False, True, False]


def test_other_text_file_is_named_with_the_export_steps(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("my notes")

    with pytest.raises(ValueError, match="notes.txt.*trend map.*trd"):
        load_phys_data(path)


def test_unreadable_header_time_is_named(tmp_path):
    path = _write_export(tmp_path / "t.txt", start="noon")

    with pytest.raises(ValueError, match="t.txt.*Start and Stop"):
        load_phys_data(path)


def test_missing_channel_is_named(tmp_path):
    path = _write_export(tmp_path / "t.txt", units='"Seconds", "bpm", "°C"')

    with pytest.raises(ValueError, match="no column 'Resp/m'"):
        load_phys_data(path)


def _resave_as_utf8(path, *, bom=False, lose_degree=True):
    """Re-save an export as UTF-8, as a macOS text editor may do.

    With ``lose_degree`` the editor misread the ISO-8859-1 byte of ``°`` and
    wrote U+FFFD, as observed for an export re-saved in macOS.
    """
    raw = path.read_bytes()
    if lose_degree:
        text = raw.decode("utf-8", errors="replace")
    else:
        text = raw.decode("ISO-8859-1")
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8"))
    return path


@pytest.mark.parametrize(
    ("bom", "lose_degree"), [(False, True), (True, True), (False, False)]
)
def test_export_resaved_as_utf8_is_read_and_a_fixed_copy_saved(
    tmp_path, bom, lose_degree
):
    original = _write_export(tmp_path / "web1.txt")
    expected = load_phys_data(original)
    resaved = _resave_as_utf8(
        _write_export(tmp_path / "Trend5.txt"), bom=bom, lose_degree=lose_degree
    )
    resaved_bytes = resaved.read_bytes()

    with pytest.warns(UserWarning, match="Trend5.txt.*UTF-8.*Trend5_fixed.txt"):
        data = load_phys_data(resaved)

    pd.testing.assert_frame_equal(data, expected)
    assert resaved.read_bytes() == resaved_bytes
    fixed = tmp_path / "Trend5_fixed.txt"
    assert fixed.read_bytes() == original.read_bytes()
    pd.testing.assert_frame_equal(load_phys_data(fixed), expected)


def test_existing_fixed_copy_is_not_overwritten(tmp_path):
    resaved = _resave_as_utf8(_write_export(tmp_path / "Trend5.txt"))
    fixed = tmp_path / "Trend5_fixed.txt"
    fixed.write_text("kept")

    with pytest.warns(UserWarning, match="already exists"):
        load_phys_data(resaved)

    assert fixed.read_text() == "kept"


def test_resaved_export_and_its_fixed_copy_count_as_one_recording(tmp_path):
    _resave_as_utf8(_write_export(tmp_path / "Trend5.txt"))
    with pytest.warns(UserWarning):
        first = load_physiology(tmp_path)
    with pytest.warns(UserWarning, match="already exists"):
        second = load_physiology(tmp_path)

    assert len(find_pc_sam_exports(tmp_path)) == 2
    assert len(first) == len(second) == 3


def test_search_covers_the_folder_and_its_direct_subfolders(tmp_path):
    top = _write_export(tmp_path / "b.txt")
    nested = _write_export(tmp_path / "230101A" / "a.txt")
    _write_export(tmp_path / "5" / "pdata" / "too_deep.txt")
    (tmp_path / "notes.txt").write_text("notes")
    (tmp_path / "Trend1.trd").write_bytes(b"\x00\x01")

    assert find_pc_sam_exports(tmp_path) == [top, nested]
    assert find_pc_sam_exports(top) == []


def test_recordings_are_joined_in_time_and_duplicates_left_out(tmp_path):
    late = {"start": "12:01:00", "stop": "12:01:02", "source": "TEST\\Trend2.trd"}
    _write_export(tmp_path / "a_late.txt", **late)
    _write_export(tmp_path / "b_early.txt")
    _write_export(tmp_path / "sub" / "copy.txt", **late)

    data = load_physiology(tmp_path)

    assert len(data) == 6
    assert data["Timestamp"].is_monotonic_increasing
    assert list(data.index) == list(range(6))
    assert (
        list(data["Source File"]) == ["TEST\\Trend1.trd"] * 3 + ["TEST\\Trend2.trd"] * 3
    )


def test_single_file_and_list_of_files_load_the_same_data(tmp_path):
    path = _write_export(tmp_path / "Trend1.txt")

    pd.testing.assert_frame_equal(load_physiology(path), load_physiology([str(path)]))


def test_missing_export_explains_how_to_create_one(tmp_path):
    with pytest.raises(FileNotFoundError, match="trd.*trend map.*txt"):
        load_physiology(tmp_path)


def _empty_study(path):
    """Return a Study without scans whose construction needs no scanner data."""
    study = Study.__new__(Study)
    study.path = path
    study._physiology = None
    return study


def test_study_searches_again_until_an_export_exists(tmp_path):
    study = _empty_study(tmp_path)
    assert study.physiology is None
    with pytest.raises(FileNotFoundError, match="trend map"):
        study.plot_physiology()

    _write_export(tmp_path / "Trend1.txt")

    assert len(study.physiology) == 3


def test_study_reads_the_files_once_and_keeps_an_explicit_choice(tmp_path):
    _write_export(tmp_path / "study" / "Trend1.txt")
    other = _write_export(tmp_path / "other.txt", [(70, "36,0")], stop="12:00:05")
    study = _empty_study(tmp_path / "study")

    first = study.physiology
    assert study.physiology is first

    chosen = study.load_physiology(other)
    with pytest.raises(FileNotFoundError):
        study.load_physiology(tmp_path / "missing.txt")
    assert study.physiology is chosen
    assert len(chosen) == 1


def test_study_construction_does_not_search_for_exports(tmp_path, monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("physiology was read during construction")

    monkeypatch.setattr("hypermri.study.find_pc_sam_exports", fail)
    monkeypatch.setattr("hypermri.study.load_physiology", fail)
    monkeypatch.setattr(
        Study,
        "_read_in_measurements",
        lambda self, **_: pd.DataFrame({"ScanObject": pd.Series(dtype=object)}),
    )
    for name in ("date", "name", "dob", "weight", "type"):
        monkeypatch.setattr(Study, f"_get_subject_{name}", lambda self: None)
    monkeypatch.setattr(Study, "_get_used_coils", lambda self: None)

    study = Study(tmp_path, verbose=False, load_data="lazy")

    assert study._physiology is None


class _Scan:
    """Stand-in whose text is an object representation, like MRIExperiment."""

    display_name = "FLASH (E3)"
    method = {"PVM_ScanTimeStr": "<0h0m2s0ms>", "PVM_Nucleus1": "<1H>"}
    reco = {"RECO_time": "<2026-01-02T12:00:07,000+0100>"}


def test_scan_timing_uses_the_display_name():
    assert list(load_scan_timing(_Scan())["name"]) == ["FLASH (E3)"]


def test_scan_timing_names_a_skipped_scan_and_keeps_its_columns(caplog):
    scan = _Scan()
    scan.reco = None

    with caplog.at_level(logging.WARNING, logger=loaders.logger.name):
        table = load_scan_timing(scans=[scan])

    assert "FLASH (E3)" in caplog.text
    assert table.empty
    assert "measurement_start_time_obj" in table
