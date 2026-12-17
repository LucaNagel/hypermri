---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# DCE fitting

{func}`~hypermri.analysis.dce.fitting.run_dce_pipeline` turns a dynamic
contrast-enhanced (DCE) image series into kinetic parameter maps. It runs
these steps:

1. Estimate the baseline signal S0 from the first frames.
2. Convert signal to concentration with a T1 map.
3. Build the arterial input function (AIF).
4. Fit one model in every voxel.

This tutorial fits synthetic data with known parameters and needs no
downloaded data. The methods themselves are described in the cited papers.

## Models

| `fit_type` | Model | AIF | Main outputs | Reference |
| --- | --- | --- | --- | --- |
| `"standard_tofts"` | Standard Tofts | yes | `Ktrans_1comp`, `kep_1comp` (1/s), `ve_1comp` | [Tofts 1999](https://doi.org/10.1002/(SICI)1522-2586(199909)10:3<223::AID-JMRI2>3.0.CO;2-S) |
| `"extended_tofts"` | Extended Tofts (with plasma volume) | yes | `Ktrans_2comp`, `kep_2comp` (1/s), `vp_2comp`, `ve_2comp` | [Tofts 1999](https://doi.org/10.1002/(SICI)1522-2586(199909)10:3<223::AID-JMRI2>3.0.CO;2-S) |
| `"tofts"` | both Tofts variants; the quality maps use the one with the smaller residual sum of squares | yes | all of the above, plus `selected_tofts_model` | |
| `"patlak"` | Patlak (irreversible uptake) | yes | `K_trans` (1/s), `Vp` | [Patlak 1983](https://doi.org/10.1038/jcbfm.1983.1) |
| `"sourbron"` | Renal two-compartment model | yes | `vp`, `Ft` (1/s), `Tt` (s); optional `Tp` (s) | [Sourbron 2008](https://doi.org/10.1097/RLI.0b013e31815597c5) |
| `"2c_irf"` | Renal two-compartment impulse response | yes | `GFR`, `RPF` (1/s), delays and dispersion | [Chen 2014](https://doi.org/10.1371/journal.pone.0105087) |
| `"empirical_log_logistic"` | Curve shape only, no kinetics | no | arrival, rise and peak times (s), washout rate (1/s) | |

Names ending in `_1comp` belong to the one-compartment fit (standard Tofts),
names ending in `_2comp` to the two-compartment fit (extended Tofts). With the
default `fit_type="tofts"` both fits run and the result holds both sets of
names. `ve_1comp = Ktrans_1comp / kep_1comp` is derived, not fitted.

The reduced Sourbron model and extended Tofts give the same curve, with
`Ft = Ktrans_2comp`, `Tt = 1/kep_2comp` and `vp = vp_2comp`. Only the renal
pipeline also reports an extended Tofts fit under these kidney names
(`Ft`, `Tt`, `vp`, `kidney_*`, `tubular_*`); they are copies or unit
conversions of the same three fitted numbers, not separate fits.

## Synthetic data

Four voxels with known Ktrans and ve follow the standard Tofts model. A
simple AIF drives them. The concentrations become spoiled gradient-echo
signals with S0 = 1000, T1 = 1.4 s, TR = 5 ms and a flip angle of 15°. Seeded
Gaussian noise is added.

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.interpolate import interp1d

from hypermri.analysis.dce.conversions import concentration_to_signal
from hypermri.analysis.dce.fitting import run_dce_pipeline
from hypermri.analysis.dce.models.tofts import tofts_model_1comp

time_s = np.arange(60) * 2.0
t = np.clip(time_s - 20.0, 0.0, None)
aif_mM = 5.0 * (t / 8.0) * np.exp(1.0 - t / 8.0) + 0.8 * (1.0 - np.exp(-t / 60.0))
plasma = interp1d(time_s, aif_mM, fill_value="extrapolate")

true_ktrans = np.array([0.002, 0.005, 0.010, 0.020])  # 1/s
true_ve = np.array([0.2, 0.3, 0.4, 0.5])
tissue_mM = np.stack(
    [tofts_model_1comp(time_s, k, k / v, plasma) for k, v in zip(true_ktrans, true_ve)]
)
tr_s, fa_deg, t1_s = 0.005, 15.0, 1.4
signal = concentration_to_signal(
    tissue_mM, S_0=1000.0, T10_s=t1_s, TR_s=tr_s, flip_angle_deg=fa_deg, r1=3.5
)
signal += np.random.default_rng(20261215).normal(0.0, 2.0, signal.shape)

spatial = {"read_idx": np.arange(4), "phase_idx": [0], "slice_idx": [0]}
dce = xr.DataArray(
    signal.reshape(4, 1, 1, -1),
    dims=("read_idx", "phase_idx", "slice_idx", "repetition_idx"),
    coords={**spatial, "repetition_idx": np.arange(time_s.size)},
)
t1_map_ms = xr.DataArray(
    np.full((4, 1, 1), t1_s * 1000.0),
    dims=("read_idx", "phase_idx", "slice_idx"),
    coords=spatial,
    attrs={"units": "ms"},
)
```

## Fit

The T1 map is given here as `fitted_t1`, and the AIF directly as a
concentration curve. While it runs, the pipeline prints one
`DCE pipeline: ...` line per step (which slices of the DCE and T1 data were
matched, how many frames give S0, where the AIF comes from, how many voxels
are fitted); `verbose=False` turns these lines off:

```{code-cell} ipython3
result = run_dce_pipeline(
    dce_data=dce,
    fitted_t1=t1_map_ms,
    aif_signal_concentration=aif_mM,
    time_points_s=time_s,
    tr_s=tr_s,
    fa_deg=fa_deg,
    fit_type="standard_tofts",
    fit_params_pk={"n_precontrast": 10},
    use_multiprocessing=False,
)
print("Ktrans fitted:", result["Ktrans_1comp"].squeeze().values.round(4))
print("Ktrans true:  ", true_ktrans)
print("ve fitted:    ", result["ve_1comp"].squeeze().values.round(3))
print("ve true:      ", true_ve)
```

```{code-cell} ipython3
voxel = 2
fitted = tofts_model_1comp(
    time_s,
    float(result["Ktrans_1comp"].isel(read_idx=voxel).squeeze()),
    float(result["kep_1comp"].isel(read_idx=voxel).squeeze()),
    plasma,
)
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(time_s, aif_mM, color="0.6", label="AIF")
ax.plot(time_s, result["concentration_map"].isel(read_idx=voxel).squeeze(), "o",
        ms=3, label="tissue (from signal)")
ax.plot(time_s, fitted, label="standard Tofts fit")
ax.set(xlabel="time (s)", ylabel="concentration (mM)")
ax.legend()
plt.show()
```

## Real data

A loaded scan supplies TR, flip angle and the time axis itself. The AIF can
come from a mask, a single voxel or a curve:

```python
result = run_dce_pipeline(
    dce_scan=dce_scan,               # or dce_data=... with tr_s, fa_deg, time_points_s
    t1_scan=t1_scan,                 # inversion recovery; or fitted_t1=a T1 map in ms
    aif_mask=dce_scan.masks["AIF"],  # or aif_voxel=, aif_signal=, aif_signal_concentration=
    fit_type="standard_tofts",
)
```

Things to check with real data:

- **Complex data.** A complex DCE series is reduced to its magnitude before
  anything else; the phase is not used. `result.attrs["dce_signal_was_complex"]`
  records this.
- **T1.** `t1_data` and `t1_scan` must be inversion-recovery data with an
  `inversion_idx` dimension (inversion times in ms). Pass any other T1 map as
  `fitted_t1`.
- **Size-1 dimensions.** Dimensions of size 1 in the input, such as
  `echo_idx` or `waterfat_idx`, stay in the output. `result.squeeze()`
  removes them.
- **Which model.** `fit_type="tofts"` fits both Tofts variants and returns
  every name of both. If you need only one, choose `"standard_tofts"` or
  `"extended_tofts"`.

## Options

Model options go in `fit_params_pk` as a dictionary.

**Baseline S0.** S0 is the mean of the first `n_precontrast` frames
(default 5), taken before contrast arrives. The same frames set the AIF
baseline. The result holds `s0_map` and its standard deviation `s0_std_map`,
and `attrs["n_precontrast"]` records the number of frames.

### Leaving out time points

There are two ways, and they differ in what the frames still affect.

**Leaving frames out of the fit only.** These keys choose the frames the
kinetic model is fitted to. All selections are combined; a frame is fitted
only if every selection includes it. `fit_window_mask` in the result shows
which frames were used.

| Key | Effect |
| --- | --- |
| `fit_indices` | Fit only these frame indices. |
| `fit_start_index`, `fit_end_index` | Index range; the end is exclusive. |
| `fit_start_time_s`, `fit_end_time_s` | Time range in s; both ends are included. |
| `fit_times_s` | Fit only the frames nearest to these times. |

The frames left out still count for S0 and the AIF baseline whenever they
are among the first `n_precontrast` frames. This suits frames that are
valid but not wanted in the fit, for example a late washout phase. It does
not suit a corrupted frame at the start, such as a first frame before the
signal reached steady state.

**Removing frames from the data.** Cut the frames out of the DCE series
before the pipeline sees them, and pass the matching acquisition times. Then
S0, the AIF and the fit use only the remaining frames. Gaps in the time
axis are allowed: the times give the real spacing.

The example makes the first frame twice as bright, as a first frame before
steady state often is, and compares both ways:

```{code-cell} ipython3
bad_first = dce.copy()
bad_first[..., 0] *= 2.0
keep = np.arange(1, time_s.size)  # every frame except frame 0

only_fit = run_dce_pipeline(
    dce_data=bad_first,
    fitted_t1=t1_map_ms,
    aif_signal_concentration=aif_mM,
    time_points_s=time_s,
    tr_s=tr_s,
    fa_deg=fa_deg,
    fit_type="standard_tofts",
    fit_params_pk={"n_precontrast": 10, "fit_indices": keep},
    use_multiprocessing=False,
    verbose=False,
)
removed = run_dce_pipeline(
    dce_data=bad_first.isel(repetition_idx=keep),
    fitted_t1=t1_map_ms,
    aif_signal_concentration=aif_mM[keep],
    time_points_s=time_s[keep],
    tr_s=tr_s,
    fa_deg=fa_deg,
    fit_type="standard_tofts",
    fit_params_pk={"n_precontrast": 10},
    use_multiprocessing=False,
    verbose=False,
)
print("S0, fit_indices:   ", only_fit["s0_map"].squeeze().values.round(0))
print("S0, frame removed: ", removed["s0_map"].squeeze().values.round(0))
print("Ktrans, fit_indices:  ", only_fit["Ktrans_1comp"].squeeze().values.round(4))
print("Ktrans, frame removed:", removed["Ktrans_1comp"].squeeze().values.round(4))
print("Ktrans true:          ", true_ktrans)
```

With `fit_indices`, the bright frame raises S0 by about 10 %, and every
concentration and Ktrans with it. Removing the frame gives the true values.

For a loaded scan, take its data and pass TR, flip angle and the times
explicitly, because a cut DataArray no longer matches the scan's time axis.
An AIF from `aif_mask` is taken from the cut data, so it needs no cut of its
own; an AIF given as an array (`aif_signal`, `aif_signal_concentration`)
must be cut with the same indices:

```python
keep = np.arange(1, dce_scan.primary_data.sizes["repetition_idx"])
dce_cut = dce_scan.primary_data.isel(repetition_idx=keep)
result = run_dce_pipeline(
    dce_data=dce_cut,
    t1_scan=t1_scan,
    time_points_s=np.asarray(dce_scan.frame_time_s)[keep],
    tr_s=dce_scan.repetition_time_ms / 1000.0,
    fa_deg=dce_scan.flipangle_deg,
    fit_type="standard_tofts",
    aif_mask=dce_scan.masks["AIF"],
    fit_params_pk={"n_precontrast": 20},
)
```

`n_precontrast` now counts from the first remaining frame.

### Checking the fit in the viewer

With a Tofts result as overlay, the curve panel shows the fitted curve of
the selected voxel in signal units over the measured signal. Crosses mark
the frames left out of the fit, open circles the baseline frames that set
S0. For a fit of the whole scan, use `dce_scan.plot(overlay=result)`. For a fit
of cut data, show the same cut data, so that the frames match:

```python
from hypermri.visualization import PlotOptions, plot

plot(dce_cut, PlotOptions(overlay=result), scan=dce_scan)
```

The other DCE models fit concentrations, so the viewer draws no fitted
curve for them.

### Further options

**Signal to concentration.**

- `r1`: relaxivity in 1/(mM s); the default is 3.5.
- `signal_to_concentration_mode`:
  - `"spgr"` (default): exact spoiled gradient-echo conversion
    ([Schabel & Parker 2008](https://doi.org/10.1088/0031-9155/53/9/010));
  - `"signal_enhancement"` and `"relative_signal_enhancement"`: linear
    approximations, scaled with `signal_to_concentration_scale`.

**AIF.**

- `aif_t1_ms`: blood T1 for converting the AIF signal.
- `aif_convert_blood_to_plasma=True` with `aif_hematocrit` (default 0.41):
  converts a blood AIF into a plasma AIF.

**Fit quality.** Every result holds these maps:

- `rss`, `rmse`, `r_squared`, `aic`, `bic`: fit quality on the fitted
  frames;
- `converged`, `failed`, `hit_bound`, `insufficient_signal`: status flags.

The full list of options and outputs of each model is in
{doc}`../api/analysis/dce`.
