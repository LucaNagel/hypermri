"""Tests of the pyruvate-to-lactate conversion fit.

All curves are synthetic: noiseless curves from
``simulate_pyruvate_lactate_signals`` must be recovered to optimiser precision
(relative 1e-6, 1e-5 for a flat optimum), and noisy curves within the scatter predicted by the reported
standard errors.
"""

import matplotlib
import numpy as np
import pytest
import xarray as xr

from hypermri.analysis.spectroscopy import (
    fit_pyruvate_lactate_kinetics,
    plot_pyruvate_lactate_kinetics,
    simulate_pyruvate_lactate_signals,
)

matplotlib.use("Agg")

FRAME_INTERVAL_S = 2.0
TIME_S = np.arange(40) * FRAME_INTERVAL_S
TRUE = {"k_pl_per_s": 0.03, "t1_pyruvate_s": 30.0, "t1_lactate_s": 25.0}


def _curves(time_s=TIME_S, flip=(10.0, 10.0), **overrides):
    parameters = {**TRUE, **overrides}
    pyruvate, lactate = simulate_pyruvate_lactate_signals(
        time_s,
        pyruvate_flip_angle_deg=flip[0],
        lactate_flip_angle_deg=flip[1],
        initial_pyruvate=1000.0,
        **parameters,
    )
    return (
        xr.DataArray(pyruvate, dims="repetition_idx"),
        xr.DataArray(lactate, dims="repetition_idx"),
    )


def _fit(pyruvate, lactate, flip=(10.0, 10.0), **options):
    options.setdefault("frame_interval_s", FRAME_INTERVAL_S)
    return fit_pyruvate_lactate_kinetics(
        pyruvate,
        lactate,
        pyruvate_flip_angle_deg=flip[0],
        lactate_flip_angle_deg=flip[1],
        **options,
    )


def test_simulation_without_exchange_is_flip_and_t1_decay():
    flip = np.deg2rad(10.0)
    pyruvate, lactate = simulate_pyruvate_lactate_signals(
        TIME_S,
        k_pl_per_s=0.0,
        t1_pyruvate_s=30.0,
        t1_lactate_s=25.0,
        pyruvate_flip_angle_deg=10.0,
        lactate_flip_angle_deg=10.0,
        initial_pyruvate=2.0,
    )
    per_frame = np.cos(flip) * np.exp(-FRAME_INTERVAL_S / 30.0)
    expected = 2.0 * np.sin(flip) * per_frame ** np.arange(TIME_S.size)
    np.testing.assert_allclose(pyruvate, expected, rtol=1e-12)
    np.testing.assert_array_equal(lactate, 0.0)


@pytest.mark.parametrize("model", ["measured_pyruvate", "two_site"])
def test_noiseless_curves_are_recovered(model):
    pyruvate, lactate = _curves()
    result = _fit(pyruvate, lactate, model=model)

    assert str(result["fit_status"].values) == "success"
    assert float(result["k_pl_per_s"]) == pytest.approx(0.03, rel=1e-6)
    assert float(result["t1_lactate_s"]) == pytest.approx(25.0, rel=1e-6)
    np.testing.assert_allclose(
        result["model_lactate"], lactate, rtol=1e-6, atol=1e-6 * float(lactate.max())
    )
    assert result["k_pl_per_s"].attrs["units"] == "1/s"
    if model == "two_site":
        assert float(result["t1_pyruvate_s"]) == pytest.approx(30.0, rel=1e-6)
        np.testing.assert_allclose(
            result["model_pyruvate"],
            pyruvate,
            rtol=1e-6,
            atol=1e-6 * float(pyruvate.max()),
        )
    else:
        assert "model_pyruvate" not in result
        assert "t1_pyruvate_s" not in result


def test_different_flip_angles_are_recovered():
    pyruvate, lactate = _curves(flip=(5.0, 30.0))
    result = _fit(pyruvate, lactate, flip=(5.0, 30.0))

    # The large lactate flip angle leaves a flat optimum; see _SOLVER_TOLERANCE.
    assert float(result["k_pl_per_s"]) == pytest.approx(0.03, rel=1e-5)
    assert float(result["t1_lactate_s"]) == pytest.approx(25.0, rel=1e-4)


def test_reverse_conversion_is_recovered():
    pyruvate, lactate = _curves(k_lp_per_s=0.01)
    result = _fit(pyruvate, lactate, model="two_site", reverse_conversion=True)

    assert float(result["k_pl_per_s"]) == pytest.approx(0.03, rel=1e-5)
    assert float(result["k_lp_per_s"]) == pytest.approx(0.01, rel=1e-4)
    assert float(result["t1_lactate_s"]) == pytest.approx(25.0, rel=1e-5)


def test_measured_pyruvate_starts_before_bolus_peak():
    # Arbitrary rising pyruvate inflow, then the model curves: the measured
    # pyruvate model needs no bolus shape, two_site starts at the maximum.
    pyruvate, lactate = _curves()
    rising = np.array([0.2, 0.5, 0.8]) * float(pyruvate[0])
    time_s = np.arange(TIME_S.size + 3) * FRAME_INTERVAL_S
    pyruvate = xr.DataArray(np.concatenate([rising, pyruvate]), dims="repetition_idx")
    lactate = xr.DataArray(np.concatenate([[0, 0, 0], lactate]), dims="repetition_idx")
    pyruvate = pyruvate.assign_coords(time=("repetition_idx", time_s))
    lactate = lactate.assign_coords(time=("repetition_idx", time_s))

    two_site = fit_pyruvate_lactate_kinetics(
        pyruvate,
        lactate,
        pyruvate_flip_angle_deg=10.0,
        lactate_flip_angle_deg=10.0,
        model="two_site",
    )
    assert float(two_site["fit_start_time_s"]) == pytest.approx(3 * FRAME_INTERVAL_S)
    assert int(two_site["fit_frame_count"]) == TIME_S.size
    assert np.isnan(two_site["model_lactate"][:3]).all()
    assert float(two_site["k_pl_per_s"]) == pytest.approx(0.03, rel=1e-6)

    measured = fit_pyruvate_lactate_kinetics(
        pyruvate,
        lactate,
        pyruvate_flip_angle_deg=10.0,
        lactate_flip_angle_deg=10.0,
        start_time_s=3 * FRAME_INTERVAL_S,
    )
    assert float(measured["k_pl_per_s"]) == pytest.approx(0.03, rel=1e-6)


def test_fixed_t1_is_reported_without_standard_error():
    pyruvate, lactate = _curves()
    result = _fit(pyruvate, lactate, t1_lactate_s=25.0)

    assert float(result["t1_lactate_s"]) == 25.0
    assert np.isnan(float(result["t1_lactate_std_s"]))
    assert float(result["k_pl_per_s"]) == pytest.approx(0.03, rel=1e-6)
    assert result.attrs["t1_lactate_fixed_s"] == 25.0


def test_noisy_fits_scatter_as_reported_standard_error():
    pyruvate, lactate = _curves()
    rng = np.random.default_rng(1)
    noise_sigma = 0.5  # pyruvate peak signal about 170, lactate peak about 30
    estimates, errors = [], []
    for _ in range(40):
        result = _fit(
            pyruvate + rng.normal(0, noise_sigma, TIME_S.size),
            lactate + rng.normal(0, noise_sigma, TIME_S.size),
        )
        estimates.append(float(result["k_pl_per_s"]))
        errors.append(float(result["k_pl_std_per_s"]))

    # The mean of 40 fits lies within 4 standard errors of the mean, and the
    # reported error matches the observed scatter within 40 %.
    scatter = np.std(estimates, ddof=1)
    assert abs(np.mean(estimates) - 0.03) < 4 * scatter / np.sqrt(len(estimates))
    assert np.median(errors) == pytest.approx(scatter, rel=0.4)


def test_each_curve_of_a_map_is_fitted_with_its_coordinates():
    curves = [_curves(k_pl_per_s=rate) for rate in (0.01, 0.05)]
    pyruvate = xr.concat([pair[0] for pair in curves] + [curves[0][0]], dim="x")
    lactate = xr.concat([pair[1] for pair in curves] + [curves[0][1]], dim="x")
    pyruvate = pyruvate.assign_coords(x=[1.0, 2.0, 3.0]).transpose(
        "repetition_idx", "x"
    )
    lactate = lactate.assign_coords(x=[1.0, 2.0, 3.0]).copy()
    lactate[2, 5] = np.nan
    original = lactate.copy()

    result = _fit(pyruvate, lactate)

    assert result["k_pl_per_s"].dims == ("x",)
    np.testing.assert_array_equal(result["x"], [1.0, 2.0, 3.0])
    assert result["model_lactate"].dims == ("x", "repetition_idx")
    np.testing.assert_allclose(result["k_pl_per_s"][:2], [0.01, 0.05], rtol=1e-6)
    assert list(result["fit_status"].values) == ["success", "success", "non_finite"]
    assert np.isnan(float(result["k_pl_per_s"][2]))
    xr.testing.assert_identical(lactate, original)


def test_too_few_frames_is_a_status():
    pyruvate, lactate = _curves()
    result = _fit(pyruvate, lactate, start_time_s=TIME_S[-3])

    assert str(result["fit_status"].values) == "too_few_frames"
    assert np.isnan(float(result["k_pl_per_s"]))


def test_frame_times_come_from_one_source():
    pyruvate, lactate = _curves()
    with pytest.raises(ValueError, match="needs the frame times"):
        fit_pyruvate_lactate_kinetics(
            pyruvate, lactate, pyruvate_flip_angle_deg=10, lactate_flip_angle_deg=10
        )

    timed = [
        data.assign_coords(time=("repetition_idx", TIME_S))
        for data in (pyruvate, lactate)
    ]
    with pytest.raises(ValueError, match="omit frame_interval_s"):
        _fit(*timed)
    result = _fit(*timed, frame_interval_s=None)
    assert float(result["k_pl_per_s"]) == pytest.approx(0.03, rel=1e-6)

    in_ms = [data.assign_coords(time=data["time"] * 1000) for data in timed]
    for data in in_ms:
        data["time"].attrs["units"] = "ms"
    with pytest.raises(ValueError, match="in seconds"):
        _fit(*in_ms, frame_interval_s=None)


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ({"model": "three_site"}, ValueError, "unsupported"),
        ({"reverse_conversion": True}, ValueError, "model='two_site'"),
        ({"flip": (90.0, 10.0)}, ValueError, "between 0 and 90"),
        ({"t1_bounds_s": (50.0, 10.0)}, ValueError, "t1_bounds_s"),
        ({"t1_lactate_s": -1.0}, ValueError, "t1_lactate_s"),
    ],
)
def test_invalid_options_are_rejected(change, error, message):
    pyruvate, lactate = _curves()
    with pytest.raises(error, match=message):
        _fit(pyruvate, lactate, **change)


def test_invalid_curves_are_rejected():
    pyruvate, lactate = _curves()
    with pytest.raises(TypeError, match="complex"):
        _fit(pyruvate.astype(complex), lactate)
    with pytest.raises(ValueError, match="same dimensions"):
        _fit(pyruvate, lactate[:-1])
    with pytest.raises(ValueError, match="no time dimension"):
        _fit(pyruvate, lactate, time_dim="frame")


def test_result_holds_the_input_curves_and_frame_times():
    pyruvate, lactate = _curves()
    pyruvate.attrs["units"] = "a.u."
    result = _fit(pyruvate, lactate)

    np.testing.assert_array_equal(result["signal_pyruvate"], pyruvate)
    np.testing.assert_array_equal(result["signal_lactate"], lactate)
    np.testing.assert_allclose(result["frame_time_s"], TIME_S)
    assert result["frame_time_s"].dims == ("repetition_idx",)
    assert result["frame_time_s"].attrs["units"] == "s"
    assert result["signal_lactate"].attrs["units"] == "a.u."


def test_lactate_with_other_dimension_order_is_paired_by_name():
    rates = np.array([[0.01, 0.02, 0.03], [0.04, 0.05, 0.06]])
    pairs = [[_curves(k_pl_per_s=rate) for rate in row] for row in rates]
    pyruvate = xr.concat(
        [xr.concat([pair[0] for pair in row], dim="y") for row in pairs], dim="x"
    )
    lactate = xr.concat(
        [xr.concat([pair[1] for pair in row], dim="y") for row in pairs], dim="x"
    )
    result = _fit(pyruvate, lactate.transpose("y", "repetition_idx", "x"))

    assert result["k_pl_per_s"].dims == ("x", "y")
    # Noise-free curves: recovery limited only by the optimizer tolerance.
    np.testing.assert_allclose(result["k_pl_per_s"], rates, rtol=1e-4)


def test_plot_draws_measured_and_modelled_curves():
    import matplotlib.pyplot as plt

    pyruvate, lactate = _curves()
    result = _fit(pyruvate, lactate, model="two_site")
    figure = plot_pyruvate_lactate_kinetics(result)

    pyruvate_ax, lactate_ax = figure.axes
    assert [line.get_label() for line in pyruvate_ax.lines] == [
        "pyruvate",
        "pyruvate model",
        "fit start",
    ]
    assert [line.get_label() for line in lactate_ax.lines] == [
        "lactate",
        "lactate model",
    ]
    np.testing.assert_allclose(lactate_ax.lines[0].get_xdata(), TIME_S)
    np.testing.assert_allclose(lactate_ax.lines[1].get_ydata(), result["model_lactate"])
    assert pyruvate_ax.get_title().startswith("kPL 0.03 ±")
    assert len(lactate_ax.get_legend().get_texts()) == 5
    plt.close(figure)


def test_plot_of_a_map_shows_the_curves_with_most_lactate():
    import matplotlib.pyplot as plt

    curves = [_curves(k_pl_per_s=rate) for rate in (0.01, 0.05, 0.03)]
    pyruvate = xr.concat([pair[0] for pair in curves], dim="x")
    lactate = xr.concat([pair[1] for pair in curves], dim="x")
    pyruvate = pyruvate.assign_coords(x=[1.5, 2.5, 3.5])
    lactate = lactate.assign_coords(x=[1.5, 2.5, 3.5])
    result = _fit(pyruvate, lactate)

    figure = plot_pyruvate_lactate_kinetics(result, max_curves=2)
    titles = [ax.get_title() for ax in figure.axes if ax.get_title()]
    # The faster rates make more lactate: x=2.5 (0.05) and x=3.5 (0.03).
    assert [title.split("\n")[0] for title in titles] == ["x=2.5", "x=3.5"]
    assert "2 of 3 curves" in figure._suptitle.get_text()
    plt.close(figure)

    with pytest.raises(ValueError, match="max_curves"):
        plot_pyruvate_lactate_kinetics(result, max_curves=0)


def test_plot_option_shows_the_figure(monkeypatch):
    import matplotlib.pyplot as plt

    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    pyruvate, lactate = _curves()
    result = _fit(pyruvate, lactate, plot=True)

    assert len(shown) == 1
    assert float(result["k_pl_per_s"]) == pytest.approx(0.03, rel=1e-6)
    plt.close("all")
