"""Tests of the curve-fit tool (ADC, T2, T1 along the curve axis).

All fixtures are small synthetic noise-free signals; recovered parameters
are compared with a relative tolerance of 1e-3, which covers the log-linear
ADC fit, the least-squares T2 fit and the 1 ms T1 grid used here.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest
import xarray as xr

from hypermri.analysis.fitting.execution import ExecutionConfig
from hypermri.utils.mathematics.calculations import (
    orient_recovery_sign,
    rephase_complex_signal,
)
from hypermri.visualization.curve_fit_tool import (
    ADC_BIEXPONENTIAL_MODEL,
    CURVE_MODELS,
    CurveFitState,
    check_curve_axis,
    curve_fit_curves,
    curve_fit_run,
    curve_fit_settings,
    curve_fit_summary,
    curve_fit_table,
    curve_model,
    curve_test_fit_summary,
    model_signal,
    restore_curve_fit_run,
    run_curve_fit,
    run_curve_test_fit,
    set_curve_fit_option,
    voxel_parameters,
)
from hypermri.visualization.state import PlotState

SERIAL = ExecutionConfig(use_multiprocessing=False)


def _signal(dim, axis, unit, curve):
    """Return a 2x3 voxel signal along ``dim`` with value ``curve(axis, s0)``."""
    s0 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    values = curve(np.asarray(axis)[None, None, :], s0[..., None])
    return xr.DataArray(
        values,
        dims=("y", "x", dim),
        coords={dim: (dim, np.asarray(axis, dtype=float), {"unit": unit})},
    )


def test_model_follows_curve_axis():
    data = _signal("bvalue_idx", [0, 500, 1000], "s/mm2", lambda b, s: s * 1.0 + 0 * b)
    assert curve_model(data, "bvalue_idx").model == "adc"
    assert curve_model(data, "echo_idx") is None
    assert curve_model(data, "x") is None
    assert curve_model(data, None) is None
    assert {m.model for m in CURVE_MODELS.values()} == {"adc", "t2", "t1"}


def test_adc_fit_recovers_diffusion_coefficient():
    adc = 1.5e-3  # mm²/s
    data = _signal(
        "bvalue_idx", [0, 200, 500, 1000], "s/mm2", lambda b, s: s * np.exp(-b * adc)
    )
    model = curve_model(data, "bvalue_idx")
    result = run_curve_fit(data, model, CurveFitState(), execution=SERIAL)
    np.testing.assert_allclose(result["adc"].values, adc, rtol=1e-3)
    np.testing.assert_allclose(result["s0"].values[1, 2], 6.0, rtol=1e-3)


def test_t2_fit_recovers_decay_time():
    t2_ms = 40.0
    data = _signal(
        "echo_idx",
        [0.01, 0.02, 0.04, 0.08],
        "s",
        lambda t, s: s * np.exp(-t / (t2_ms / 1000.0)),
    )
    model = curve_model(data, "echo_idx")
    result = run_curve_fit(data, model, CurveFitState(), execution=SERIAL)
    np.testing.assert_allclose(result["t2"].values, t2_ms, rtol=1e-3)


def test_t1_fit_recovers_recovery_time_with_baseline_option():
    t1_ms = 1200.0
    data = _signal(
        "inversion_idx",
        [50.0, 300.0, 800.0, 1500.0, 3000.0, 6000.0],
        "ms",
        lambda ti, s: s * (1 - 2 * np.exp(-ti / t1_ms)),
    )
    model = curve_model(data, "inversion_idx")
    state = CurveFitState()
    set_curve_fit_option(state, "fit_baseline", True)
    assert state.fit_baseline is True
    result = run_curve_fit(data, model, state, execution=SERIAL)
    # The default trial grid is 10 ms .. 10 s in 500 steps (about 20 ms).
    np.testing.assert_allclose(result["t1"].values, t1_ms, rtol=0.02)


def test_t1_fit_uses_the_inversion_times_of_each_slice():
    # Multi-slice FAIR: each slice is read later after the inversion, so the
    # inversion-time coordinate has dims (slice_idx, inversion_idx).
    t1_ms = 900.0
    base_ms = np.array([100.0, 300.0, 600.0, 1000.0, 1500.0, 2500.0])
    ti_ms = base_ms[None, :] + np.array([0.0, 150.0])[:, None]
    signal = 1 - 2 * np.exp(-ti_ms / t1_ms)
    data = xr.DataArray(
        np.array([1.0, 2.0, 3.0])[:, None, None] * signal[None],
        dims=("x", "slice_idx", "inversion_idx"),
        coords={
            "inversion_idx": (("slice_idx", "inversion_idx"), ti_ms, {"unit": "ms"})
        },
    )
    model = curve_model(data, "inversion_idx")
    np.testing.assert_array_equal(check_curve_axis(data, model), ti_ms)
    result = run_curve_fit(data, model, CurveFitState(), execution=SERIAL)
    # Default trial grid of about 20 ms; the slices with shifted times agree,
    # which fails when one slice is fitted with the times of the other.
    np.testing.assert_allclose(result["t1"].values, t1_ms, rtol=0.02)
    np.testing.assert_allclose(
        result["t1"].sel(slice_idx=0), result["t1"].sel(slice_idx=1), rtol=1e-9
    )


def test_axis_check_needs_the_coordinate_along_the_curve():
    data = xr.DataArray(
        np.ones((2, 3)),
        dims=("slice_idx", "inversion_idx"),
        coords={"inversion_idx": ("slice_idx", [1.0, 2.0], {"unit": "ms"})},
    )
    with pytest.raises(ValueError, match="must run along 'inversion_idx'"):
        check_curve_axis(data, CURVE_MODELS["inversion_idx"])


@pytest.mark.parametrize(
    ("coord", "message"),
    [
        (("echo_idx", [0.01, 0.02, 0.04], {"unit": "ms"}), "unit"),
        (("echo_idx", [0.01, 0.01, 0.01], {"unit": "s"}), "distinct"),
        (("echo_idx", [0.01, np.nan, 0.04], {"unit": "s"}), "finite"),
    ],
)
def test_axis_check_names_the_problem(coord, message):
    data = xr.DataArray(
        np.ones((2, 3)), dims=("x", "echo_idx"), coords={"echo_idx": coord}
    )
    with pytest.raises(ValueError, match=message):
        check_curve_axis(data, CURVE_MODELS["echo_idx"])


def test_axis_check_needs_a_coordinate():
    data = xr.DataArray(np.ones((2, 3)), dims=("x", "echo_idx"))
    with pytest.raises(ValueError, match="no coordinate 'echo_idx'"):
        run_curve_fit(data, CURVE_MODELS["echo_idx"], CurveFitState())


def test_unknown_option_is_rejected():
    with pytest.raises(ValueError, match="unknown setting"):
        set_curve_fit_option(CurveFitState(), "t1_values_s", 1.0)


def test_model_signal_uses_the_model_equations():
    x = np.array([0.0, 1000.0])
    adc = model_signal(CURVE_MODELS["bvalue_idx"], {"s0": 2.0, "adc": 1e-3}, x)
    np.testing.assert_allclose(adc, [2.0, 2.0 * np.exp(-1.0)])
    t2 = model_signal(CURVE_MODELS["echo_idx"], {"s0": 1.0, "t2": 50.0}, [0.05])
    np.testing.assert_allclose(t2, [np.exp(-1.0)])
    t1 = model_signal(
        CURVE_MODELS["inversion_idx"], {"A": 1.0, "B": 0.5, "t1": 100.0}, [0.0]
    )
    np.testing.assert_allclose(t1, [-0.5])


def test_curves_hold_dense_fit_and_residual_below_signal():
    model = CURVE_MODELS["bvalue_idx"]
    x = np.array([0.0, 500.0, 1000.0])
    parameters = {"s0": 2.0, "adc": 1e-3, "rss_adc": 0.0}
    measured = model_signal(model, parameters, x) + np.array([0.0, 0.1, 0.0])
    curves = curve_fit_curves(model, parameters, x, measured, PlotState())
    names = [curve["name"] for curve in curves]
    assert names[0].startswith("Fit")
    assert len(curves[0]["x"]) == len(curves[0]["y"]) == 200
    assert names[1].startswith("Residual") and curves[2]["dash"] == "dash"
    residual = np.array(curves[1]["y"])
    # The residual keeps its shape and lies below the lowest curve sample.
    np.testing.assert_allclose(np.diff(residual), [0.1, -0.1], atol=1e-12)
    assert residual.max() < measured.min()


def test_failed_voxel_gives_no_curves():
    model = CURVE_MODELS["bvalue_idx"]
    parameters = {"s0": np.nan, "adc": np.nan}
    assert (
        curve_fit_curves(model, parameters, [0.0, 1.0], [1.0, 1.0], PlotState()) == []
    )


def test_voxel_parameters_summary_and_settings():
    result = xr.Dataset(
        {
            "adc": (("y", "x"), [[1e-3, np.nan], [2e-3, 3e-3]]),
            "s0": (("y", "x"), np.ones((2, 2))),
        }
    )
    assert voxel_parameters(result, {"y": 1, "x": 0}) == {"adc": 2e-3, "s0": 1.0}
    assert voxel_parameters(result, {})["adc"] == 1e-3
    model = CURVE_MODELS["bvalue_idx"]
    assert "3 of 4 voxels" in curve_fit_summary(model, result)
    assert "0.002 mm²/s" in curve_fit_summary(model, result)
    settings = curve_fit_settings(CurveFitState(), model)
    assert settings["offered"] and settings["model"] == "adc"
    assert settings["formula"] == "S(b) = S0 · exp(−b · ADC)"
    assert settings["method"]
    assert curve_fit_settings(CurveFitState(), None) == {
        **asdict(CurveFitState()),
        "offered": False,
    }


def _t2_signal(t2_ms):
    return _signal(
        "echo_idx",
        [0.01, 0.02, 0.04, 0.08],
        "s",
        lambda t, s: s * np.exp(-t / (t2_ms / 1000.0)),
    )


def test_maximum_t2_bounds_the_fit_and_is_validated():
    data = _t2_signal(400.0)
    model = curve_model(data, "echo_idx")
    state = CurveFitState()
    set_curve_fit_option(state, "maximum_t2_ms", 100.0)
    assert state.maximum_t2_ms == 100.0
    result = run_curve_fit(data, model, state, execution=SERIAL)
    np.testing.assert_allclose(result["t2"].values, 100.0, rtol=1e-6)
    assert "6 at the upper bound 100 ms" in curve_fit_summary(model, result)
    for value in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="max T2"):
            set_curve_fit_option(state, "maximum_t2_ms", value)


def test_test_fit_matches_the_full_fit_in_its_voxel():
    data = _t2_signal(40.0)
    model = curve_model(data, "echo_idx")
    full = run_curve_fit(data, model, CurveFitState(), execution=SERIAL)
    test = run_curve_test_fit(data, model, CurveFitState(), {"y": 1, "x": 2})
    assert test["t2"].shape == (1, 1)
    np.testing.assert_allclose(
        test["t2"].values[0, 0], full["t2"].values[1, 2], rtol=1e-9
    )
    summary = curve_test_fit_summary(model, test)
    assert summary.startswith("Test fit") and "40" in summary
    assert "upper bound" not in summary


def test_result_table_marks_the_upper_t2_bound():
    data = _t2_signal(400.0)
    model = curve_model(data, "echo_idx")
    state = CurveFitState(maximum_t2_ms=100.0)
    test = run_curve_test_fit(data, model, state, {"y": 0, "x": 0})
    assert "raise max T2" in curve_test_fit_summary(model, test)
    table = curve_fit_table(model, test, {}, test_fit=True)
    assert [c["name"] for c in table["columns"]] == ["t2", "s0", "rss_t2"]
    assert table["row"]["label"] == "test fit"
    assert table["row"]["status"][:2] == ["at_upper_bound", "estimated"]
    np.testing.assert_allclose(table["row"]["values"][0], 100.0, rtol=1e-6)
    good = run_curve_fit(_t2_signal(40.0), model, CurveFitState(), execution=SERIAL)
    row = curve_fit_table(model, good, {"y": 1, "x": 1})["row"]
    assert row["label"] == "map" and row["status"][0] == "estimated"


def test_curve_fit_run_keeps_a_copy_of_the_settings_and_restores_them():
    t2_ms = 40.0
    data = _signal(
        "echo_idx",
        [0.01, 0.02, 0.04, 0.08],
        "s",
        lambda t, s: s * np.exp(-t / (t2_ms / 1000.0)),
    )
    model = CURVE_MODELS["echo_idx"]
    state = CurveFitState(maximum_t2_ms=300.0, message="fitted")
    result = run_curve_fit(data, model, state, execution=SERIAL)
    run = curve_fit_run(state, 2, model, result)
    assert run.result is result
    assert run.settings.message == ""
    assert run.label == "2 T2 · max 300 ms"
    assert run.description.startswith("Fit 2: T2 (echo decay): 6 of 6 voxels")

    # Later changes of the tool do not reach the kept run.
    set_curve_fit_option(state, "maximum_t2_ms", 25)
    assert run.settings.maximum_t2_ms == 300.0
    restore_curve_fit_run(state, run)
    assert state.maximum_t2_ms == 300.0
    assert state.message == "Showing fit 2 (T2 (echo decay)); its settings are back."


def test_curve_fit_run_label_names_the_t1_baseline():
    model = CURVE_MODELS["inversion_idx"]
    result = xr.Dataset({"t1": ("x", [1000.0])})
    run = curve_fit_run(CurveFitState(fit_baseline=True), 1, model, result)
    assert run.label == "1 T1 · baseline"
    adc = curve_fit_run(CurveFitState(), 3, CURVE_MODELS["bvalue_idx"], result)
    assert adc.label == "3 ADC"


def _biexp_signal(slow=1e-3, fast=2e-2, fraction=0.3):
    return _signal(
        "bvalue_idx",
        [0, 10, 20, 50, 100, 200, 400, 600, 800, 1000],
        "s/mm2",
        lambda b, s: (
            s * (fraction * np.exp(-b * fast) + (1 - fraction) * np.exp(-b * slow))
        ),
    )


def test_adc_model_setting_chooses_the_biexponential_fit():
    data = _biexp_signal()
    state = CurveFitState()
    assert curve_model(data, "bvalue_idx", state).model == "adc"
    set_curve_fit_option(state, "adc_model", "biexponential")
    model = curve_model(data, "bvalue_idx", state)
    assert model is ADC_BIEXPONENTIAL_MODEL
    result = run_curve_fit(data, model, state, execution=SERIAL)
    # Noise-free two-component signal: the bounded fit recovers all parameters.
    np.testing.assert_allclose(result["adc_slow"].values, 1e-3, rtol=1e-3)
    np.testing.assert_allclose(result["adc_fast"].values, 2e-2, rtol=1e-3)
    np.testing.assert_allclose(result["f_fast"].values, 0.3, rtol=1e-3)
    parameters = voxel_parameters(result, {"y": 0, "x": 0})
    x = data["bvalue_idx"].values
    np.testing.assert_allclose(
        model_signal(model, parameters, x), data.values[0, 0], rtol=1e-6
    )
    table = curve_fit_table(model, result, {"y": 0, "x": 0})
    assert [c["name"] for c in table["columns"]][:3] == [
        "adc_slow",
        "adc_fast",
        "f_fast",
    ]
    assert table["row"]["status"][:3] == ["estimated"] * 3
    assert "f_fast 0.3" in curve_fit_summary(model, result)
    with pytest.raises(ValueError, match="ADC model"):
        set_curve_fit_option(state, "adc_model", "triexponential")


def test_biexponential_ranges_bound_the_fit():
    data = _biexp_signal()
    state = CurveFitState(adc_model="biexponential")
    set_curve_fit_option(state, "maximum_adc_slow_mm2_per_s", 5e-4)
    model = curve_model(data, "bvalue_idx", state)
    result = run_curve_fit(data, model, state, execution=SERIAL)
    np.testing.assert_allclose(result["adc_slow"].values, 5e-4, rtol=1e-6)
    table = curve_fit_table(model, result, {"y": 0, "x": 0})
    assert table["row"]["status"][0] == "at_upper_bound"
    assert "6 at the upper bound 0.0005 mm²/s" in curve_fit_summary(model, result)


def test_adc_range_bounds_the_monoexponential_fit():
    data = _signal(
        "bvalue_idx", [0, 500, 1000], "s/mm2", lambda b, s: s * np.exp(-b * 2e-3)
    )
    model = curve_model(data, "bvalue_idx")
    state = CurveFitState()
    unbounded = run_curve_fit(data, model, state, execution=SERIAL)
    assert curve_fit_table(model, unbounded, {})["row"]["status"] == ["", "", ""]
    set_curve_fit_option(state, "maximum_adc_mm2_per_s", 1e-3)
    result = run_curve_fit(data, model, state, execution=SERIAL)
    np.testing.assert_allclose(result["adc"].values, 1e-3, rtol=1e-9)
    assert curve_fit_table(model, result, {})["row"]["status"][0] == ("at_upper_bound")
    set_curve_fit_option(state, "maximum_adc_mm2_per_s", "")
    assert state.maximum_adc_mm2_per_s is None
    with pytest.raises(ValueError, match="min ADC"):
        set_curve_fit_option(state, "minimum_adc_mm2_per_s", -1e-3)


def test_minimum_t2_bounds_the_fit_from_below():
    data = _t2_signal(20.0)
    model = curve_model(data, "echo_idx")
    state = CurveFitState()
    set_curve_fit_option(state, "minimum_t2_ms", 50.0)
    result = run_curve_fit(data, model, state, execution=SERIAL)
    np.testing.assert_allclose(result["t2"].values, 50.0, rtol=1e-6)
    assert "6 at the lower bound 50 ms" in curve_fit_summary(model, result)
    test = run_curve_test_fit(data, model, state, {"y": 0, "x": 0})
    assert "lower bound 50 ms; widen the range" in curve_test_fit_summary(model, test)
    assert curve_fit_table(model, result, {})["row"]["status"][0] == ("at_lower_bound")


def test_sample_window_leaves_out_samples():
    # The signal follows the ADC only from b = 100 on; the window fits there.
    b = np.array([0, 100, 500, 1000.0])
    data = _signal(
        "bvalue_idx", b, "s/mm2", lambda b, s: s * np.exp(-b * 1e-3) * (1 + (b == 0))
    )
    model = curve_model(data, "bvalue_idx")
    state = CurveFitState()
    set_curve_fit_option(state, "axis_minimum", 100)
    result = run_curve_fit(data, model, state, execution=SERIAL)
    np.testing.assert_allclose(result["adc"].values, 1e-3, rtol=1e-9)
    assert "100– s/mm2" in curve_fit_run(state, 1, model, result).label
    set_curve_fit_option(state, "axis_minimum", 600)
    with pytest.raises(ValueError, match="at least 2 distinct"):
        run_curve_fit(data, model, state, execution=SERIAL)
    set_curve_fit_option(state, "axis_maximum", 500)
    with pytest.raises(ValueError, match="start below its end"):
        run_curve_fit(data, model, state, execution=SERIAL)


def test_t1_grid_setting_and_default():
    state = CurveFitState()
    data = _signal(
        "inversion_idx",
        [50, 200, 600, 1500],
        "ms",
        lambda t, s: s * (1 - 2 * np.exp(-t / 700.0)),
    )
    model = curve_model(data, "inversion_idx")
    default = run_curve_fit(data, model, state, execution=SERIAL)
    set_curve_fit_option(state, "maximum_t1_ms", 500.0)
    set_curve_fit_option(state, "t1_steps", 50)
    bounded = run_curve_fit(data, model, state, execution=SERIAL)
    np.testing.assert_allclose(bounded["t1"].values, 500.0)
    assert curve_fit_table(model, bounded, {})["row"]["status"][0] == ("at_upper_bound")
    assert np.all(default["t1"].values > 500.0)
    with pytest.raises(ValueError, match="T1 steps"):
        set_curve_fit_option(state, "t1_steps", 1)
    set_curve_fit_option(state, "minimum_t1_ms", 600.0)
    with pytest.raises(ValueError, match="min T1"):
        run_curve_fit(data, model, state, execution=SERIAL)


def test_every_model_shows_its_formula():
    for model in (*CURVE_MODELS.values(), ADC_BIEXPONENTIAL_MODEL):
        assert model.formula.startswith("S(") and model.method


def test_signal_threshold_reaches_the_t1_fit():
    data = _signal(
        "inversion_idx",
        [50, 200, 485, 1500],
        "ms",
        lambda t, s: s * (1 - 2 * np.exp(-t / 700.0)),
    )
    model = curve_model(data, "inversion_idx")
    state = CurveFitState()
    set_curve_fit_option(state, "signal_threshold", 100.0)
    result = run_curve_fit(data, model, state, execution=SERIAL)
    assert np.all(np.isnan(result["t1"].values))
    assert "threshold 100" in curve_fit_run(state, 1, model, result).label


def test_t2_solver_setting_reaches_the_fit_and_the_history():
    state = CurveFitState()
    set_curve_fit_option(state, "solver", "golden_section")
    data = _t2_signal(80.0)
    model = curve_model(data, "echo_idx")
    result = run_curve_fit(data, model, state, SERIAL)
    assert result.attrs["fit_prepared_options"]["solver"] == "golden_section"
    assert "golden section" in curve_fit_run(state, 1, model, result).label
    with pytest.raises(ValueError, match="solver"):
        set_curve_fit_option(state, "solver", "newton")


def _t1_signal(t1_ms=900.0):
    return _signal(
        "inversion_idx",
        [80.0, 180.0, 350.0, 650.0, 1100.0, 1800.0, 3000.0],
        "ms",
        lambda ti, s: s * (1 - 2 * np.exp(-ti / t1_ms)),
    )


def test_t1_golden_section_solver_reaches_the_fit_and_the_history():
    state = CurveFitState(fit_baseline=True)
    set_curve_fit_option(state, "solver", "golden_section")
    data = _t1_signal(900.0)
    model = curve_model(data, "inversion_idx")
    result = run_curve_fit(data, model, state, SERIAL)
    assert result.attrs["fit_prepared_options"]["solver"] == "golden_section"
    # Not limited to the default trial grid of about 20 ms.
    np.testing.assert_allclose(result["t1"].values, 900.0, rtol=1e-3)
    # Golden section always fits the baseline, so the label names the solver.
    assert curve_fit_run(state, 1, model, result).label == "1 T1 · golden section"
    assert curve_fit_settings(state, model)["solver"] == "golden_section"


def test_solver_left_from_the_other_model_maps_to_this_model_default():
    t1_model = curve_model(_t1_signal(), "inversion_idx")
    t2_model = curve_model(_t2_signal(80.0), "echo_idx")
    state = CurveFitState()  # the T2 solver "least_squares"
    assert curve_fit_settings(state, t1_model)["solver"] == "grid_search"
    t1 = run_curve_fit(_t1_signal(), t1_model, state, SERIAL)
    assert t1.attrs["fit_prepared_options"]["solver"] == "grid_search"
    set_curve_fit_option(state, "solver", "grid_search")
    assert curve_fit_settings(state, t2_model)["solver"] == "least_squares"
    t2 = run_curve_fit(_t2_signal(80.0), t2_model, state, SERIAL)
    assert t2.attrs["fit_prepared_options"]["solver"] == "least_squares"


def _rephased_state():
    state = PlotState()
    state.spectral.spec_part = "Rephased"
    return state


def _rephased_display(raw, x):
    rephased = np.real(rephase_complex_signal(raw))
    return orient_recovery_sign(rephased, x)


@pytest.mark.parametrize("phase", [0.0, 0.9, -2.4])
def test_rephased_fit_curve_uses_the_phase_and_sign_of_the_measured_curve(phase):
    model = CURVE_MODELS["inversion_idx"]
    x = np.array([80.0, 180.0, 350.0, 650.0, 1100.0, 1800.0, 3000.0])
    rotation = np.exp(1j * phase)
    parameters = {"A": 2.0 * rotation, "B": 0.1 * rotation, "t1": 900.0}
    raw = model_signal(model, parameters, x)
    measured = _rephased_display(raw, x) + np.array([0, 0, 0, 0.05, 0, 0, 0])
    curves = curve_fit_curves(
        model, parameters, x, measured, _rephased_state(), raw_measured=raw
    )
    dense = np.array(curves[0]["y"])
    # The fit shows the real recovery with its sign crossing, increasing.
    real_fit = model_signal(
        model, {"A": 2.0, "B": 0.1, "t1": 900.0}, np.asarray(curves[0]["x"])
    )
    np.testing.assert_allclose(dense, real_fit, atol=1e-9)
    # The residual is measured minus fit, so it is flat apart from the bump.
    residual = np.array(curves[1]["y"])
    np.testing.assert_allclose(np.diff(residual), [0, 0, 0.05, -0.05, 0, 0], atol=1e-9)


def test_rephased_fit_curve_without_measured_curve_estimates_its_own_phase():
    model = CURVE_MODELS["inversion_idx"]
    x = np.array([80.0, 350.0, 1100.0, 3000.0])
    parameters = {"A": -2.0j, "B": 0.0, "t1": 900.0}
    measured = model_signal(model, {"A": 2.0, "B": 0.0, "t1": 900.0}, x)
    curves = curve_fit_curves(model, parameters, x, measured, _rephased_state())
    real_fit = model_signal(
        model, {"A": 2.0, "B": 0.0, "t1": 900.0}, np.asarray(curves[0]["x"])
    )
    np.testing.assert_allclose(curves[0]["y"], real_fit, atol=1e-9)


def test_rephased_fit_curve_is_not_rotated_by_its_own_estimate():
    # A and B with different phases: the phase estimated from the measured
    # samples differs from one estimated from the 200 dense fit points, so
    # only the measured curve's rotation lines the fit up with it.
    model = CURVE_MODELS["inversion_idx"]
    x = np.array([80.0, 180.0, 350.0, 650.0, 1100.0, 1800.0, 3000.0])
    parameters = {"A": 2.0 * np.exp(0.4j), "B": 0.8 * np.exp(1.6j), "t1": 900.0}
    raw = model_signal(model, parameters, x)
    measured = _rephased_display(raw, x)
    rotation = rephase_complex_signal(raw)[-1] / raw[-1]
    rotation *= np.sign(measured[-1] / np.real(raw[-1] * rotation))
    state = _rephased_state()
    curves = curve_fit_curves(model, parameters, x, measured, state, raw_measured=raw)
    dense_x = np.asarray(curves[0]["x"])
    expected = np.real(model_signal(model, parameters, dense_x) * rotation)
    np.testing.assert_allclose(curves[0]["y"], expected, atol=1e-9)
    np.testing.assert_allclose(np.diff(curves[1]["y"]), 0.0, atol=1e-9)
    own_estimate = curve_fit_curves(model, parameters, x, measured, state)
    assert np.max(np.abs(np.asarray(own_estimate[0]["y"]) - expected)) > 0.05
