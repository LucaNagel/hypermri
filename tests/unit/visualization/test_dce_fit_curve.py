"""The viewer draws a Tofts DCE fit in signal units and marks the left-out frames.

The fixture is invented: four voxels along ``read_idx`` with standard Tofts
tissue curves (Ktrans 0.002-0.02 1/s, ve 0.2-0.5) under a gamma-variate plus
plateau AIF in mM, converted to SPGR signal with S0 = 1000 a.u., T10 = 1.4 s,
TR = 5 ms, flip angle 15 deg and r1 = 3.5 1/(mM s), sampled every 2 s for
60 frames, with Gaussian noise of 2 a.u. (seeded). The fit drops frame 0 and
uses 10 baseline frames for S0.

Tolerances: the reconstructed fit follows the noisy signal within 2 % of its
peak (noise is 2 a.u. on a peak of about 3300 a.u.); marker positions and
values are exact because they only select frames of the displayed curve.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import interp1d

from hypermri.analysis.dce.conversions import concentration_to_signal
from hypermri.analysis.dce.fitting import run_dce_pipeline
from hypermri.analysis.dce.models.tofts import tofts_model_1comp
from hypermri.visualization.render_data import PlotDataModel
from hypermri.visualization.state import PlotState

N_FRAMES = 60
N_PRECONTRAST = 10


@pytest.fixture(scope="module")
def dce_fit():
    time_s = np.arange(N_FRAMES) * 2.0
    t = np.clip(time_s - 20.0, 0.0, None)
    aif_mM = 5.0 * (t / 8.0) * np.exp(1.0 - t / 8.0) + 0.8 * (1.0 - np.exp(-t / 60.0))
    plasma = interp1d(time_s, aif_mM, fill_value="extrapolate")
    ktrans = np.array([0.002, 0.005, 0.010, 0.020])
    ve = np.array([0.2, 0.3, 0.4, 0.5])
    tissue_mM = np.stack(
        [
            tofts_model_1comp(time_s, k, k / v, plasma)
            for k, v in zip(ktrans, ve, strict=True)
        ]
    )
    signal = concentration_to_signal(
        tissue_mM, S_0=1000.0, T10_s=1.4, TR_s=0.005, flip_angle_deg=15.0, r1=3.5
    )
    signal += np.random.default_rng(20261215).normal(0.0, 2.0, signal.shape)
    spatial = {"read_idx": np.arange(4), "phase_idx": [0], "slice_idx": [0]}
    dce = xr.DataArray(
        signal.reshape(4, 1, 1, -1),
        dims=("read_idx", "phase_idx", "slice_idx", "repetition_idx"),
        coords={**spatial, "repetition_idx": np.arange(N_FRAMES)},
    )
    t1_ms = xr.DataArray(
        np.full((4, 1, 1), 1400.0),
        dims=("read_idx", "phase_idx", "slice_idx"),
        coords=spatial,
        attrs={"units": "ms"},
    )
    keep = np.arange(1, N_FRAMES)
    result = run_dce_pipeline(
        dce_data=dce,
        fitted_t1=t1_ms,
        aif_signal_concentration=aif_mM,
        time_points_s=time_s,
        tr_s=0.005,
        fa_deg=15.0,
        fit_type="standard_tofts",
        fit_params_pk={"n_precontrast": N_PRECONTRAST, "fit_indices": keep},
        use_multiprocessing=False,
    )
    return dce, result


def _payload(dce, result, *, fit_npoints=None):
    state = PlotState()
    state.spatial.slice_indices = {"read_idx": 2, "slice_idx": 0, "phase_idx": 0}
    state.spectral.fit_npoints = fit_npoints
    model = PlotDataModel(SimpleNamespace(primary_data=dce))
    return model.get_render_payload(dce, state, overlays={"dce_fit": result})


def test_pipeline_records_baseline_frames(dce_fit):
    _, result = dce_fit
    assert result.attrs["n_precontrast"] == N_PRECONTRAST
    assert not bool(result["fit_window_mask"].values[0])


def test_tofts_fit_is_drawn_in_signal_units(dce_fit):
    dce, result = dce_fit
    payload = _payload(dce, result)
    measured = np.asarray(payload.spectral_y, dtype=float)
    fit = np.asarray(payload.overlays["Fit"], dtype=float)
    assert fit.shape == measured.shape == (N_FRAMES,)
    np.testing.assert_allclose(fit, measured, atol=0.02 * measured.max())


def test_dense_fit_axis_follows_the_frames(dce_fit):
    dce, result = dce_fit
    payload = _payload(dce, result, fit_npoints=200)
    fit = np.asarray(payload.overlays["Fit"], dtype=float)
    x = np.asarray(payload.metadata["fit_x_axis"], dtype=float)
    assert fit.shape == x.shape == (200,)
    display_x = np.asarray(payload.spectral_x, dtype=float)
    assert x[0] == pytest.approx(display_x.min())
    assert x[-1] == pytest.approx(display_x.max())
    measured = np.asarray(payload.spectral_y, dtype=float)
    np.testing.assert_allclose(
        np.interp(display_x, x, fit), measured, atol=0.02 * measured.max()
    )


def test_left_out_and_baseline_frames_are_marked(dce_fit):
    dce, result = dce_fit
    payload = _payload(dce, result)
    measured = np.asarray(payload.spectral_y, dtype=float)
    display_x = np.asarray(payload.spectral_x, dtype=float)

    excluded = np.asarray(payload.overlays["Excluded from fit"], dtype=float)
    np.testing.assert_array_equal(excluded, measured[:1])
    np.testing.assert_array_equal(
        payload.metadata["overlay_x_Excluded from fit"], display_x[:1]
    )
    baseline = np.asarray(payload.overlays["S0 baseline"], dtype=float)
    np.testing.assert_array_equal(baseline, measured[:N_PRECONTRAST])
    np.testing.assert_array_equal(
        payload.metadata["overlay_x_S0 baseline"], display_x[:N_PRECONTRAST]
    )
    assert set(payload.metadata["overlay_markers"]) == {
        "Excluded from fit",
        "S0 baseline",
    }


def test_curve_panel_gets_fit_line_and_frame_markers(dce_fit):
    pytest.importorskip("anywidget")
    from hypermri.visualization.scan_view import plot_scan

    dce, result = dce_fit
    state = PlotState()
    state.spatial.slice_indices = {"read_idx": 2, "slice_idx": 0, "phase_idx": 0}
    view = plot_scan(dce, overlay=result, state=state)

    curves = {curve["name"]: curve for curve in view._fit_curves["curves"]}
    assert "marker" not in curves["Fit"]
    assert len(curves["Fit"]["y"]) == N_FRAMES
    assert curves["Excluded from fit"]["marker"] == "x"
    assert len(curves["Excluded from fit"]["x"]) == 1
    assert curves["S0 baseline"]["marker"] == "circle-open"
    assert len(curves["S0 baseline"]["x"]) == N_PRECONTRAST
