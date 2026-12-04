"""Tests of the kinetics tool of the browser viewer.

The fixture is an invented spectral fit on a 2 x 3 voxel grid whose
pyruvate and lactate amplitudes are noise-free curves of
``simulate_pyruvate_lactate_signals`` (frames 2 s apart, flip angle 10
degrees, kPL 0.01 to 0.06 1/s). The rates are recovered to a relative
tolerance of 1e-4: the fit stops at a solver tolerance that leaves about
1e-5 on the fastest rates of these short curves.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from hypermri.analysis.spectroscopy import (
    pyruvate_and_lactate_names,
    simulate_pyruvate_lactate_signals,
)
from hypermri.visualization.kinetics_tool import (
    KineticsToolState,
    kinetics_maps,
    kinetics_model_courses,
    kinetics_offered,
    kinetics_settings,
    kinetics_summary,
    kinetics_table,
    run_kinetics,
    set_kinetics_option,
)

FRAME_INTERVAL_S = 2.0
N_FRAMES = 30
RATES_PER_S = np.array([[0.01, 0.02, 0.03], [0.04, 0.05, 0.06]])


def _fit_results(names=("Pyruvate", "Lactate", "Urea"), with_time=True):
    """Return an invented spectral fit with kinetic amplitudes per voxel."""
    time_s = np.arange(N_FRAMES) * FRAME_INTERVAL_S
    amps = np.zeros((*RATES_PER_S.shape, N_FRAMES, len(names)), complex)
    for index, rate in np.ndenumerate(RATES_PER_S):
        pyruvate, lactate = simulate_pyruvate_lactate_signals(
            time_s,
            k_pl_per_s=rate,
            t1_pyruvate_s=30.0,
            t1_lactate_s=25.0,
            pyruvate_flip_angle_deg=10.0,
            lactate_flip_angle_deg=10.0,
            initial_pyruvate=1000.0,
        )
        # A constant phase: the tool fits the magnitudes.
        amps[index][:, 0] = pyruvate * np.exp(0.3j)
        amps[index][:, 1] = lactate * np.exp(-1.1j)
        amps[index][:, 2:] = 5.0
    fit = xr.Dataset(
        {"fit_amps": (("x", "y", "repetition_idx", "metabolite"), amps)},
        coords={"metabolite": list(names)},
        attrs={"invented_fixture": True},
    )
    if with_time:
        fit = fit.assign_coords(time=("repetition_idx", time_s, {"units": "s"}))
    return fit


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (["Pyruvate", "Lactate", "Pyruvatehydrate"], ("Pyruvate", "Lactate")),
        (["pyr", "lac"], ("pyr", "lac")),
        (["[1-13C]Pyruvate", "Laktat"], ("[1-13C]Pyruvate", "Laktat")),
        (["PyrH", "Lactic acid", "Pyruvic acid"], ("Pyruvic acid", "Lactic acid")),
        (["Alanine", "Urea"], (None, None)),
    ],
)
def test_line_names_are_recognised(names, expected):
    assert pyruvate_and_lactate_names(names) == expected


def test_tool_is_offered_only_for_pyruvate_and_lactate_over_repetitions():
    assert kinetics_offered(_fit_results())
    assert not kinetics_offered(None)
    assert not kinetics_offered(_fit_results(names=("Alanine", "Lactate", "Urea")))
    single = _fit_results().isel(repetition_idx=slice(0, 1))
    assert not kinetics_offered(single)
    assert kinetics_settings(KineticsToolState(), single) == {
        "offered": False,
        "message": "",
    }


def test_settings_show_recognised_lines_and_scan_flip_angle():
    settings = kinetics_settings(
        KineticsToolState(), _fit_results(), scan_flip_angle_deg=10.0
    )
    assert settings["offered"] is True
    assert settings["lines"] == ["Pyruvate", "Lactate", "Urea"]
    assert (settings["pyruvate_name"], settings["lactate_name"]) == (
        "Pyruvate",
        "Lactate",
    )
    assert settings["scan_flip_angle_deg"] == 10.0
    assert settings["pyruvate_flip_angle_deg"] is None


def test_every_voxel_rate_is_recovered_with_the_scan_flip_angle():
    fit = _fit_results()
    original = fit.copy(deep=True)
    result, pyruvate, lactate = run_kinetics(
        fit, KineticsToolState(), scan_flip_angle_deg=10.0
    )

    assert (pyruvate, lactate) == ("Pyruvate", "Lactate")
    np.testing.assert_allclose(result["k_pl_per_s"], RATES_PER_S, rtol=1e-4)
    np.testing.assert_allclose(result["t1_lactate_s"], 25.0, rtol=1e-4)
    xr.testing.assert_identical(fit, original)

    maps = kinetics_maps(result)
    assert "k_pl_per_s" in maps and "fit_status" not in maps
    assert "model_lactate" not in maps
    assert all(variable.dims == ("x", "y") for variable in maps.data_vars.values())
    assert kinetics_summary(result).startswith("Kinetics: 6 of 6 voxels fitted")

    table = kinetics_table(result, {"x": 1, "y": 9})
    assert table["fit_status"] == "success"
    columns = {column["name"]: column for column in table["columns"]}
    assert list(columns) == [
        "k_pl_per_s",
        "t1_lactate_s",
        "fit_start_time_s",
        "fit_frame_count",
    ]
    assert columns["k_pl_per_s"]["value"] == pytest.approx(0.06, rel=1e-4)
    assert columns["k_pl_per_s"]["error"] is not None
    assert columns["t1_lactate_s"]["status"] == ""
    assert columns["fit_frame_count"]["value"] == N_FRAMES
    assert columns["fit_frame_count"]["error"] is None

    courses = kinetics_model_courses(result, {"x": 1, "y": 9})
    assert [course["line"] for course in courses] == ["lactate"]
    assert "kPL 0.06" in courses[0]["name"]
    np.testing.assert_allclose(
        courses[0]["y"],
        np.abs(fit["fit_amps"].sel(metabolite="Lactate")[1, 2]),
        rtol=1e-4,
        atol=1e-4 * 60.0,  # lactate peak about 53
    )


def test_entered_options_replace_the_defaults():
    fit = _fit_results(names=("A", "B", "Urea"), with_time=False)
    state = KineticsToolState()
    assert not kinetics_offered(fit)
    with pytest.raises(ValueError, match="pyruvate and a lactate line"):
        run_kinetics(fit, state, scan_flip_angle_deg=10.0)

    set_kinetics_option(state, "pyruvate_name", "A")
    set_kinetics_option(state, "lactate_name", "B")
    with pytest.raises(ValueError, match="flip angle of the scan is unknown"):
        run_kinetics(fit, state)
    set_kinetics_option(state, "pyruvate_flip_angle_deg", "10")
    set_kinetics_option(state, "lactate_flip_angle_deg", 10)
    with pytest.raises(ValueError, match="needs the frame times"):
        run_kinetics(fit, state)

    frame_times = xr.DataArray(
        np.arange(N_FRAMES) * FRAME_INTERVAL_S,
        dims="repetition_idx",
        attrs={"unit": "s"},
    )
    result, _, _ = run_kinetics(fit, state, frame_times=frame_times)
    np.testing.assert_allclose(result["k_pl_per_s"], RATES_PER_S, rtol=1e-4)

    set_kinetics_option(state, "frame_interval_s", str(FRAME_INTERVAL_S))
    set_kinetics_option(state, "model", "two_site")
    set_kinetics_option(state, "t1_lactate_s", 25)
    result, _, _ = run_kinetics(fit, state, frame_times=frame_times)
    assert result.attrs["t1_lactate_fixed_s"] == 25.0
    np.testing.assert_allclose(result["k_pl_per_s"], RATES_PER_S, rtol=1e-4)
    assert {course["line"] for course in kinetics_model_courses(result, {})} == {
        "pyruvate",
        "lactate",
    }
    columns = {
        column["name"]: column for column in kinetics_table(result, {})["columns"]
    }
    assert "t1_pyruvate_s" in columns and "k_lp_per_s" not in columns
    assert columns["t1_lactate_s"]["status"] == "fixed"
    assert columns["t1_lactate_s"]["error"] is None

    set_kinetics_option(state, "reverse_conversion", True)
    set_kinetics_option(state, "model", "measured_pyruvate")
    assert state.reverse_conversion is False
    set_kinetics_option(state, "t1_lactate_s", "")
    assert state.t1_lactate_s is None


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("model", "three_site", "unknown model"),
        ("pyruvate_flip_angle_deg", "95", "between 0 and 90"),
        ("lactate_flip_angle_deg", "ten", "between 0 and 90"),
        ("start_time_s", -1, "not negative"),
        ("frame_interval_s", 0, "larger than 0"),
        ("t1_pyruvate_s", 30, "unknown setting"),
    ],
)
def test_invalid_settings_are_rejected(name, value, message):
    with pytest.raises(ValueError, match=message):
        set_kinetics_option(KineticsToolState(), name, value)
