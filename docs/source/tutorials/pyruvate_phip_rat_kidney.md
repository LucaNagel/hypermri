---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
language_info:
  name: python
  pygments_lexer: ipython3
---

# Hyperpolarized pyruvate (PHIP) slice spectroscopy in vivo

This tutorial loads preclinical Bruker ParaVision 7 data, fits the
hyperpolarized [1-13C] spectra and compares four injections in the same
animal. It reproduces the analysis of the four PHIP-polarized pyruvate
injections into a healthy rat in
[Nagel et al., Adv. Sci. 2023](https://doi.org/10.1002/advs.202303441)
(fig. 5 a-c): dynamic slice spectroscopy over the kidneys, a T2-weighted
anatomy and the physiology of the animal.

The example data are on Zenodo
([doi:10.5281/zenodo.24862308](https://doi.org/10.5281/zenodo.24862308),
CC-BY-4.0). Two viewers are embedded as saved views that work without
Python; the spectral fit tool and the sliders that need new data from Python work only
in Jupyter.

## Import

```{code-cell} ipython3
import hypermri as hm
import matplotlib.pyplot as plt
import numpy as np
# Use this to make the figures interactive in Jupyter Notebook:
# %matplotlib widget
```

## Data loading

`fetch_example_data` downloads the example study (about 52 MB) on first
use. For your own data, set `path` to the study
folder and use your own scan numbers. The `Key` column is the experiment
number `E` in ParaVision.

```{code-cell} ipython3
:tags: [remove-stderr]

from hypermri.datasets import fetch_example_data

path = fetch_example_data("hp_pyruvate_phip_rat_kidney", quiet=True)
study = hm.Study(path, verbose=False)
study.dataframe.drop(columns="ScanObject")
```

The study folder also contains the breathing rate and temperature of the
animal, recorded with PC-SAM. `study.plot_physiology()` shows them together
with the scans:

```python
study.plot_physiology()
```

```{code-cell} ipython3
:tags: [remove-input, remove-stderr]

# Static version: plot_physiology would switch the page to interactive figures.
from hypermri.utils.io.loaders import load_scan_timing
from hypermri.visualization.physiology import draw_physiology

scan_times = load_scan_timing(scans=study)
physiology = study.physiology
draw_physiology(
    plt.figure(figsize=(10.5, 6.2)),
    physiology,
    scan_times=scan_times,
    start=physiology["Timestamp"].min(),
    end=physiology["Timestamp"].max(),
    signals=["Resp/m", "°C"],
);
```

The scans are selected by their key. We need the four slice spectroscopy
scans, one per injection, and a T2-weighted reference that shows where the
slice lies in the anatomy:

```{code-cell} ipython3
# Slice spectroscopy of the four PHIP pyruvate injections ("shots")
nspect_1 = study[5]
nspect_2 = study[27]
nspect_3 = study[29]
nspect_4 = study[32]
shots = [nspect_1, nspect_2, nspect_3, nspect_4]

# T2-weighted anatomical reference
t2_ref = study[35]
```

## Looking at the spectra

`plot` opens the viewer. With `anatomy=` it also shows where the slice lies in
the T2 image; the slider `anatomy slice_idx` goes through its slices. Click into
the spectrum to see the time course of that frequency, or drag across the
spectrum for the time course of a frequency range. The slider
`repetition_idx` selects the time point.

```python
nspect_2.plot(anatomy=t2_ref)
```

The saved view below works without Python: move the `repetition_idx` slider,
and click into the spectrum or drag over a peak to see the time course of that
spectral point or range. In a notebook the viewer can also change the
anatomy slice, the view plane and the processing:

````{only} phip_views
```{raw} html
<iframe class="hm-snapshot" src="../_static/generated/phip_nspect_t2.html" loading="lazy"
        title="Second PHIP pyruvate shot on the T2 reference"></iframe>
```
````

The first repetitions show only the [13C]urea phantom. Then hyperpolarized
[1-13C]pyruvate (about 171.1 ppm) flows in and is converted to
[1-13C]lactate (about 183.4 ppm), [1-13C]alanine (179.6 ppm) and
[1-13C]pyruvate hydrate (about 176.8 ppm).

## Fitting in the viewer

The spectral fit tool of the viewer shows the fit live and lets you change the fit
parameters on the go. Run the cell below and choose `tool` → `spectral fit`; the
checkbox `Tutorial` explains the tool.

1. Click on the pyruvate peak (171.2 ppm) in the spectrum.
2. Click `Add at cursor` to add a line with the selected frequency as start
   value, and optionally rename it from `manual_1` to `Pyruvate`.
3. Click `Run fit`. The fitted curve is drawn in red, the residual below the
   spectrum and the amplitude of the line over time on the right.
4. Move the `repetition_idx` slider to a repetition with a clear lactate peak
   at about 183.4 ppm, add it with `Add at cursor`, name it `Lactate` and run
   the fit again.
5. Repeat for the other metabolites.

`History` returns to earlier fits, `range Hz` sets the search range of a line,
`fix` freezes frequency or T2 after a fit, `Advanced` couples T2 values, and
the line shape can be `Lorentzian` or `Voigt`.

```python
nspect_1.plot(anatomy=t2_ref)
```

## Finding the peaks

The rest of this tutorial fits from code. First we find the start
frequencies of the five lines in the spectrum averaged over all
repetitions. Without further settings, `find_npeaks_nd` returns the five
highest peaks, which can include noise. A minimum prominence of 5000 keeps only
the peaks that stand out clearly:

```{code-cell} ipython3
from hypermri.analysis.spectroscopy.peaks import find_npeaks_nd

mean_spec = nspect_2.data.mean("repetition_idx").isel(channel_idx=0).squeeze()
prominence = 5e3

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(nspect_2.data.freq_axis_ppm.squeeze(), np.abs(mean_spec), label="mean spectrum")
ax.axhline(prominence, color="r", linestyle="--", label="prominence threshold")
ax.set_xlabel("chemical shift (ppm)")
ax.invert_xaxis()
ax.legend();
```

`find_peaks_params` takes the options of `scipy.signal.find_peaks`, which
`find_npeaks_nd` uses internally:

```{code-cell} ipython3
peak_indices = find_npeaks_nd(
    data=mean_spec,
    npeaks=5,
    freq_range=nspect_2.data.freq_axis_ppm,
    plot=True,
    find_peaks_params={"prominence": prominence},
)
```

The peaks are sorted by height. Their frequencies in Hz are the start values
of the fit:

```{code-cell} ipython3
freq_axis_hz = nspect_2.data.freq_axis_hz
start_freqs_hz = {
    "Pyruvate": freq_axis_hz[peak_indices[0]],
    "Lactate": freq_axis_hz[peak_indices[1]],
    "Alanine": freq_axis_hz[peak_indices[3]],
    "Pyruvatehydrate": freq_axis_hz[peak_indices[-1]],
    "Urea": freq_axis_hz[peak_indices[2]],
}
for name, freq in start_freqs_hz.items():
    print(f"{name}: {freq:.2f} Hz")
```

## Fitting the spectra

The coil has two receive channels, and only the first one (`channel_idx` 0)
holds the signal; the second one is about 60 times weaker. The fit therefore
uses only the first channel, which halves its run time. `[0]` in square
brackets keeps `channel_idx` as a dimension of length one:

```{code-cell} ipython3
signal_channel = [0]
```

`def_fit_params` turns the settings into an xarray Dataset with the
dimensions and coordinates of the data, so that different voxels could also
get different bounds. Each line may move by up to 40 Hz from its start
frequency, and its T2* lies between 10 and 60 ms. The fit searches
frequency and T2* of one line after the other on a grid: `npoints` sets the
grid points per search and `rep_fitting` the number of passes over all
lines. The defaults are 31 points and 5 passes; 11 points and 3 passes are
enough for these clearly separated lines and make the fit several times
faster:

```{code-cell} ipython3
from hypermri.analysis.spectroscopy.fitting import def_fit_params, fit_spectrum

metabolites = list(start_freqs_hz)
fit_params = def_fit_params(
    data=nspect_2.data.isel(channel_idx=signal_channel),
    fit_params={
        "metabs": metabolites,
        "metabs_freqs_hz": list(start_freqs_hz.values()),
        "min_t2_s": [0.01] * len(metabolites),
        "max_t2_s": [0.06] * len(metabolites),
        "metabs_freq_ranges": [40] * len(metabolites),
        "npoints": 11,
        "rep_fitting": 3,
    },
)
fit_params
```

`fit_spectrum` fits every repetition of the selected channel. The result is
again an xarray Dataset with the coordinates of the data. On a laptop one fit
of a scan takes about 7 seconds; on Binder, which gives a session one CPU,
about 40 seconds. This tutorial fits each of the four shots once (the
stack below fits them again), about 5 minutes on Binder.

```{code-cell} ipython3
fit_results = fit_spectrum(
    data=nspect_2.data.isel(channel_idx=signal_channel), fit_params=fit_params
)
list(fit_results.data_vars)
```

With `overlay=` the viewer draws the fitted spectrum over the measured one
and, next to it, the fitted amplitude of every metabolite over time; the
`repetition_idx` slider shows how well the fit follows each time point:

```python
nspect_2.plot(overlay=fit_results, anatomy=t2_ref)
```

````{only} phip_views
The saved view of this fit works without Python; move the `repetition_idx`
slider to compare fit and measurement at each time point:

```{raw} html
<iframe class="hm-snapshot" src="../_static/generated/phip_nspect_fit.html" loading="lazy"
        title="Second PHIP shot with its fit on the T2 reference"></iframe>
```
````

Among others, `fit_amps` holds the complex amplitudes of the lines (in the
time domain, like the FID), `fit_t2s` the T2* in seconds, `fit_freqs` and
`fit_freqs_ppm` the frequencies and `fit_fwhm_hz` the line widths.
The fitted properties of pyruvate over time:

```{code-cell} ipython3
time = nspect_2.data.time
pyruvate = fit_results.sel(metabolite="Pyruvate").isel(channel_idx=0).squeeze()
amplitude = pyruvate["fit_amps"]

fig, ax = plt.subplots(5, 1, figsize=(10, 10), sharex=True)
ax[0].plot(time, np.real(amplitude), label="real")
ax[0].plot(time, np.imag(amplitude), label="imaginary")
ax[0].plot(time, np.abs(amplitude), label="magnitude")
ax[0].legend(loc="upper right")
ax[0].set_ylabel("amplitude (a.u.)")
ax[1].plot(time, pyruvate["fit_t2s"])
ax[1].set_ylabel("T2* (s)")
ax[2].plot(time, pyruvate["fit_freqs"])
ax[2].set_ylabel("frequency (Hz)")
ax[3].plot(time, pyruvate["fit_freqs_ppm"])
ax[3].set_ylabel("frequency (ppm)")
ax[4].plot(time, pyruvate["fit_fwhm_hz"])
ax[4].set_ylabel("FWHM (Hz)")
ax[4].set_xlabel("time (s)")
ax[0].set_title("Pyruvate")
fig.tight_layout()
```

And the amplitude, T2* and frequency of all metabolites:

```{code-cell} ipython3
fig, ax = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
for name in metabolites:
    line = fit_results.sel(metabolite=name).isel(channel_idx=0).squeeze()
    ax[0].plot(time, np.abs(line["fit_amps"]), label=f"[1-13C]{name}")
    ax[1].plot(time, line["fit_t2s"])
    ax[2].plot(time, line["fit_freqs"])
ax[0].set_xlim(10, 100)
ax[0].legend()
ax[0].set_ylabel("amplitude (a.u.)")
ax[1].set_ylabel("T2* (s)")
ax[2].set_ylabel("frequency (Hz)")
ax[2].set_xlabel("time (s)")
fig.tight_layout()
```

## Comparing the four injections

The same fit parameters fit the other three shots; the second shot keeps
its fit from above:

```{code-cell} ipython3
shot_fits = [
    fit_results
    if shot is nspect_2
    else fit_spectrum(
        data=shot.data.isel(channel_idx=signal_channel), fit_params=fit_params
    )
    for shot in shots
]
```

To compare the signal between the shots, we divide it by the noise. The first
seven repetitions contain no hyperpolarized signal and serve as noise frames,
but every spectrum also contains the urea of the thermal reference phantom.
Leaving out the first 200 points of the spectrum removes it:

```{code-cell} ipython3
fid_0 = nspect_1.data.isel(repetition_idx=0, channel_idx=0).squeeze()

fig, ax = plt.subplots(2, 1, figsize=(8, 5))
ax[0].plot(np.abs(fid_0))
ax[0].set_title("full spectrum")
ax[1].plot(np.abs(fid_0.isel(acquisition_idx=slice(200, -1))))
ax[1].set_title("spectrum without urea")
ax[1].set_xlabel("acquisition_idx − 200")
fig.tight_layout()
```

`estimate_noise` with `method="noise_frames"` estimates the noise from these
frames. The data are spectra, but the fitted amplitudes are FID amplitudes,
so `return_signal_domain="temporal"` returns the noise level in the time
domain:

```{code-cell} ipython3
from hypermri.analysis.spectroscopy import estimate_noise

sigmas = [
    estimate_noise(
        shot.data.isel(acquisition_idx=slice(200, -1), channel_idx=0),
        method="noise_frames",
        selection=list(range(7)),
        selection_dim="repetition_idx",
        return_signal_domain="temporal",
    )
    for shot in shots
]
sigmas
```

The signal-to-noise ratio (SNR) of the fitted pyruvate and lactate amplitudes:

```{code-cell} ipython3
def fitted_snr(fit, metabolite, sigma):
    """SNR of one fitted metabolite over time, first channel."""
    amplitude = fit["fit_amps"].sel(metabolite=metabolite).isel(channel_idx=0)
    return np.abs(amplitude.squeeze()) / sigma

snr_pyr = [fitted_snr(fit, "Pyruvate", s) for fit, s in zip(shot_fits, sigmas)]
snr_lac = [fitted_snr(fit, "Lactate", s) for fit, s in zip(shot_fits, sigmas)]

fig, ax = plt.subplots(3, 2, figsize=(10, 10), sharex=True)
for number, (fit, pyr, lac) in enumerate(zip(shot_fits, snr_pyr, snr_lac), 1):
    label = f"shot {number}"
    peak = np.max(pyr)
    ax[0, 0].plot(fit.time, pyr, label=label)
    ax[0, 1].plot(fit.time, lac, label=label)
    ax[1, 0].plot(fit.time, pyr / peak, label=label)
    ax[1, 1].plot(fit.time, lac / peak, label=label)
    ax[2, 0].plot(fit.time, np.cumsum(pyr / peak), label=label)
    ax[2, 1].plot(fit.time, np.cumsum(lac / peak), label=label)
ax[0, 0].set_xlim(10, 150)
for row, title in enumerate(["SNR", "SNR / max. pyruvate SNR", "cumulative"]):
    ax[row, 0].set_title(f"Pyruvate: {title}")
    ax[row, 1].set_title(f"Lactate: {title}")
ax[0, 0].legend()
ax[2, 0].set_xlabel("time (s)")
ax[2, 1].set_xlabel("time (s)")
fig.tight_layout()
```

The ratio of the areas under the lactate and pyruvate curves (AUC ratio) for
each shot:

```{code-cell} ipython3
aucr = [float(np.sum(lac) / np.sum(pyr)) for pyr, lac in zip(snr_pyr, snr_lac)]
for number, ratio in enumerate(aucr, 1):
    print(f"Lactate/pyruvate AUC ratio (shot {number}): {ratio:.3f}")

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar([1, 2, 3, 4], aucr)
ax.axhline(np.mean(aucr), color="r", linestyle="--")
ax.set_xlabel("shot")
ax.set_ylabel("lactate/pyruvate AUC ratio");
```

## Stacking the scans

`stack_scans_from_study` puts the four scans into one data set with a new
dimension, here `run_idx`:

```{code-cell} ipython3
from hypermri.utils.study.manipulation import stack_scans_from_study

run_data_stacked = stack_scans_from_study(
    study=study,
    scan_indices=[5, 27, 29, 32],
    stack_dim_name="run_idx",
    average_repetitions=False,
)
run_data_stacked.data.dims
```

The viewer gets a `run_idx` slider to switch between the shots, and one fit
covers all of them:

```{code-cell} ipython3
:tags: [skip-execution]

fit_results_stacked = fit_spectrum(
    data=run_data_stacked.data.isel(channel_idx=signal_channel),
    fit_params=fit_params,
)
```

```python
from hypermri.visualization.state import PlotState

state = PlotState()
state.spectral.time_course_window = (0, 50)
run_data_stacked.plot(overlay=fit_results_stacked, state=state)
```

`````{only} phip_fit_view
The saved view shows the four shots with their fitted spectra and the fitted
amplitude of every metabolite over time; the `run_idx` slider chooses the
shot and `repetition_idx` the time point:

````{only} phip_views
```{raw} html
<iframe class="hm-snapshot" src="../_static/generated/phip_stacked_fit.html" loading="lazy"
        title="Stacked PHIP shots with their fitted spectra"></iframe>
```
````
`````

## Kinetic modelling

`fit_pyruvate_lactate_kinetics` fits a model of the conversion of pyruvate to
lactate to the fitted time courses and returns the rate constant k_PL.
The flip angle corrects for the signal used up by each excitation.
Here the two-site exchange model:

```{code-cell} ipython3
from hypermri.analysis.spectroscopy import fit_pyruvate_lactate_kinetics

amps = np.abs(fit_results["fit_amps"])
k_two_site = fit_pyruvate_lactate_kinetics(
    amps.sel(metabolite="Pyruvate"),
    amps.sel(metabolite="Lactate"),
    model="two_site",
    pyruvate_flip_angle_deg=nspect_1.flipangle_deg,
    lactate_flip_angle_deg=nspect_1.flipangle_deg,
    plot=True,
)
```

The default model, for all four shots:

```{code-cell} ipython3
kinetics = [
    fit_pyruvate_lactate_kinetics(
        np.abs(fit["fit_amps"].sel(metabolite="Pyruvate").isel(channel_idx=0)),
        np.abs(fit["fit_amps"].sel(metabolite="Lactate").isel(channel_idx=0)),
        pyruvate_flip_angle_deg=nspect_1.flipangle_deg,
        lactate_flip_angle_deg=nspect_1.flipangle_deg,
    )
    for fit in shot_fits
]
kpl = np.array([float(k["k_pl_per_s"].squeeze()) for k in kinetics])
kpl_std = np.array([float(k["k_pl_std_per_s"].squeeze()) for k in kinetics])
for number, (value, std) in enumerate(zip(kpl, kpl_std), 1):
    print(f"k_PL (shot {number}): ({1e3 * value:.1f} ± {1e3 * std:.1f}) × 10⁻³ 1/s")

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar([1, 2, 3, 4], 1e3 * kpl, yerr=1e3 * kpl_std, capsize=5)
ax.axhline(1e3 * np.mean(kpl), color="r", linestyle="--")
ax.set_xlabel("shot")
ax.set_ylabel("k_PL (10⁻³ 1/s)");
```

Finally, how the AUC ratio and k_PL of the four shots correlate:

```{code-cell} ipython3
from scipy.stats import linregress

result = linregress(aucr, kpl)
x = np.linspace(min(aucr) - 0.02, max(aucr) + 0.02, 100)

fig, ax = plt.subplots(figsize=(6, 4))
for number, (xi, yi) in enumerate(zip(aucr, kpl), 1):
    ax.scatter(xi, 1e3 * yi, label=f"shot {number}")
ax.plot(x, 1e3 * (result.intercept + result.slope * x), "r--",
        label=f"linear fit, R² = {result.rvalue**2:.2f}")
ax.set_xlabel("lactate/pyruvate AUC ratio")
ax.set_ylabel("k_PL (10⁻³ 1/s)")
ax.legend();
```
