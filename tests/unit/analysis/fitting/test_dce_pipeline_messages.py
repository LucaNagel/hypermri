"""The DCE pipeline prints one line per processing step unless ``verbose=False``.

The fixture is invented: four voxels along ``read_idx`` with standard Tofts
tissue curves (Ktrans 0.002-0.02 1/s, ve 0.2-0.5) under a gamma-variate plus
plateau AIF in mM, converted to SPGR signal with S0 = 1000 a.u., T10 = 1.4 s,
TR = 5 ms, flip angle 15 deg and r1 = 3.5 1/(mM s), sampled every 2 s for
30 frames, without noise. The messages are compared as text; the fitted maps
with and without messages are compared exactly because both runs take the
same deterministic serial path.
"""

import numpy as np
import xarray as xr
from scipy.interpolate import interp1d

from hypermri.analysis.dce.conversions import concentration_to_signal
from hypermri.analysis.dce.fitting import run_dce_pipeline
from hypermri.analysis.dce.models.tofts import tofts_model_1comp

N_FRAMES = 30


def _inputs():
    time_s = np.arange(N_FRAMES) * 2.0
    t = np.clip(time_s - 10.0, 0.0, None)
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
    aif_mask = xr.zeros_like(t1_ms, dtype=bool)
    aif_mask[3, 0, 0] = True
    return dce, t1_ms, time_s, aif_mM, aif_mask


def _run(dce, t1_ms, time_s, **options):
    return run_dce_pipeline(
        dce_data=dce,
        fitted_t1=t1_ms,
        time_points_s=time_s,
        tr_s=0.005,
        fa_deg=15.0,
        r1=3.5,
        fit_type="standard_tofts",
        fit_params_pk={"n_precontrast": 5},
        use_multiprocessing=False,
        **options,
    )


def test_pipeline_prints_its_steps_in_order_by_default(capsys):
    dce, t1_ms, time_s, aif_mM, _ = _inputs()
    _run(dce, t1_ms, time_s, aif_signal_concentration=aif_mM)
    lines = [
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith(("DCE pipeline:", "T1 alignment:"))
    ]
    assert lines == [
        "DCE pipeline: read DCE data from the DataArray (sizes {'read_idx': 4, "
        "'phase_idx': 1, 'slice_idx': 1, 'repetition_idx': 30}).",
        "DCE pipeline: aligning the T1 map to the DCE slices.",
        "T1 alignment: matched DCE slices [0] to T1 slices [0].",
        "T1 alignment: using the given fitted T1 map.",
        "DCE pipeline: computing S0 from the mean of the first 5 frames.",
        "DCE pipeline: prepared the AIF (given AIF concentration).",
        "DCE pipeline: converting signal to concentration (spgr, r1=3.5).",
        "DCE pipeline: fitting the standard_tofts model to 4 voxels.",
        "DCE pipeline: computing fit quality metrics.",
        "DCE pipeline: done.",
    ]


def test_pipeline_names_complex_input_and_aif_mask_voxels(capsys):
    dce, t1_ms, time_s, _, aif_mask = _inputs()
    _run(dce.astype(np.complex128), t1_ms, time_s, aif_mask=aif_mask)
    out = capsys.readouterr().out
    assert "DCE pipeline: taking the magnitude of the complex DCE signal." in out
    assert (
        "DCE pipeline: prepared the AIF (mean signal in the AIF mask, 1 voxel)." in out
    )


def test_verbose_false_prints_no_steps_and_keeps_the_result(capsys):
    dce, t1_ms, time_s, aif_mM, _ = _inputs()
    loud = _run(dce, t1_ms, time_s, aif_signal_concentration=aif_mM)
    capsys.readouterr()
    quiet = _run(dce, t1_ms, time_s, aif_signal_concentration=aif_mM, verbose=False)
    out = capsys.readouterr().out
    assert "DCE pipeline:" not in out
    assert "T1 alignment:" not in out
    xr.testing.assert_identical(loud["Ktrans_1comp"], quiet["Ktrans_1comp"])
    xr.testing.assert_identical(loud["ve_1comp"], quiet["ve_1comp"])
