---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Fitting in the viewer

The viewer fits models to the data of every voxel and shows the result as a
map over the image. Each fit tool calls one function of
{mod}`hypermri.analysis`, so the same fit can be run in a script:

| Tool | Data | Model | Function |
| --- | --- | --- | --- |
| `quantitative_fit` | b-value series | ADC, monoexponential | {func}`~hypermri.analysis.quantitative.fit_adc` |
| `quantitative_fit` | echo series | T2, monoexponential | {func}`~hypermri.analysis.quantitative.fit_t2` |
| `quantitative_fit` | inversion series | T1, inversion recovery | {func}`~hypermri.analysis.quantitative.fit_t1` |
| `ideal` | complex multi-echo images | chemical components and field offset | {func}`~hypermri.analysis.quantitative.fit_ideal` |
| `spectral_fit` | spectra | sum of Lorentzian lines | {func}`~hypermri.analysis.spectroscopy.fit_spectrum` |
| `kinetics` | fitted pyruvate and lactate | conversion rate kPL | {func}`~hypermri.analysis.spectroscopy.fit_pyruvate_lactate_kinetics` |

For every model this page shows the equation, the options and results with
their units, a fit of a small simulated map whose true values are known, and
the steps in the viewer. It needs no downloaded data. The `signal_decay`
tool of the viewer chooses a filter for CSI raw data and fits no model; it
is not covered here.

## Simulated maps

All image series below are 4 × 4 voxels along `read_idx` and `phase_idx`,
with the sampled quantity as a third dimension. Its coordinate carries the
sampling values and their unit, which the fits check. `S0` varies from 500
to 1000 over the map, and Gaussian noise with a standard deviation of 5 is
added. Fitting 16 voxels in one process is faster than starting workers, so
the fits run with `use_multiprocessing=False`; the viewer uses all CPU cores.

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hypermri.analysis.fitting.execution import ExecutionConfig

rng = np.random.default_rng(20261209)
serial = ExecutionConfig(use_multiprocessing=False)
s0 = np.linspace(500.0, 1000.0, 16).reshape(4, 4)
noise_sigma = 5.0


def image_series(dim, values, unit, signal):
    """Return a 4 x 4 image series along ``dim`` with noise added."""
    noisy = signal + noise_sigma * rng.standard_normal(signal.shape)
    return xr.DataArray(
        noisy,
        dims=("read_idx", "phase_idx", dim),
        coords={dim: (dim, np.asarray(values, dtype=float), {"unit": unit})},
    )


def compare(name, true, fitted, unit=""):
    """Print the largest deviation of a fitted map from the true map."""
    error = np.max(np.abs(np.asarray(fitted) - true) / true)
    print(f"{name}: true {true.min():g} to {true.max():g} {unit}".rstrip() + ", "
          f"largest relative error {100 * error:.1f} %")


def plot_voxel(axis, data, model_axis, model, xlabel):
    """Plot the data of one voxel and the fitted model."""
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(axis, data, "o", color="0.4", label="data")
    ax.plot(model_axis, model, color="C0", label="fit")
    ax.set(xlabel=xlabel, ylabel="signal (a.u.)")
    ax.legend(frameon=False)
    fig.tight_layout()
```

The viewer steps are shown as plain code: they open the interactive viewer,
which needs a running Jupyter kernel.

## ADC (diffusion)

The signal falls exponentially with the diffusion weighting $b$:

$$
S(b) = S_0 \, e^{-b \cdot \mathrm{ADC}}
$$

with $b$ in s/mm² and the apparent diffusion coefficient ADC in mm²/s.
{func}`~hypermri.analysis.quantitative.fit_adc` fits the logarithm of the
magnitude with a straight line (log-linear least squares). The b-values come
from the coordinate of `bvalue_idx`, which must have the unit `s/mm2`.

| Option ({class}`~hypermri.analysis.quantitative.ADCFitOptions`) | Default | Meaning |
| --- | --- | --- |
| `signal_threshold` | `0` | samples with a magnitude at or below it are left out (signal units); with `0` only zeros, which have no logarithm |
| `b_values_s_per_mm2` | from the coordinate | b-values in s/mm², kept in the result's settings |
| `dynamic_dim` | `"bvalue_idx"` | dimension of the b-values |
| `execution` | all CPU cores | parallel execution |

| Result | Unit | Meaning |
| --- | --- | --- |
| `adc` | mm²/s | apparent diffusion coefficient; NaN if negative |
| `s0` | signal | signal at $b = 0$ |
| `rss_adc` | – | residual sum of squares of the logarithm |

```{code-cell} ipython3
from hypermri.analysis.fitting.models.quantitative.adc import monoexponential_adc_model
from hypermri.analysis.quantitative import ADCFitOptions, fit_adc

b_values = np.array([0, 100, 300, 600, 1000])  # s/mm²
adc_true = np.linspace(0.5e-3, 2.5e-3, 16).reshape(4, 4)  # mm²/s
dwi = image_series(
    "bvalue_idx", b_values, "s/mm2",
    s0[..., None] * np.exp(-b_values * adc_true[..., None]),
)

adc_result = fit_adc(dwi, ADCFitOptions(execution=serial))
compare("ADC", adc_true, adc_result.adc, "mm²/s")
```

The fitted model of one voxel, evaluated with the model function of the
package:

```{code-cell} ipython3
voxel = {"read_idx": 1, "phase_idx": 2}
b_fine = np.linspace(0, 1000, 101)
plot_voxel(
    b_values, dwi.isel(voxel), b_fine,
    monoexponential_adc_model(
        b_fine, adc_result.s0.isel(voxel), adc_result.adc.isel(voxel)
    ),
    "b (s/mm²)",
)
```

In the viewer, the curve axis selects the model: with `bvalue_idx` the
`quantitative_fit` tool offers ADC and is listed as "ADC fit" in the tool menu
("T2 fit" along echoes, "T1 fit" along inversion times).

```python
from hypermri.visualization import PlotOptions, plot

view = plot(dwi, PlotOptions(curve_dim="bvalue_idx"))
view.tool = "quantitative_fit"
```

**Test fit** fits only the selected voxel and draws the fitted curve over
its data, so the settings can be checked first. **Run fit** fits all voxels;
the ADC map becomes the overlay `quantitative_fit`, and every run is kept in the
**History** row. `view.quantitative_fit_result` holds the result of the last run,
the same dataset as `fit_adc` returns.

## T2 (echo decay)

A multi-echo series decays with the transverse relaxation time $T_2$:

$$
S(t) = S_0 \, e^{-t / T_2}
$$

with the echo time $t$ in s and $T_2$ reported in ms.
{func}`~hypermri.analysis.quantitative.fit_t2` fits the magnitude with
nonlinear least squares in signal space, without an offset. A log-linear fit
gives the start values. The bounds are $S_0 \ge 0$ and
$0 < T_2 \le$ `maximum_t2_ms`. The echo times come from the coordinate of
`echo_idx`, which must have the unit `s`; at least two echoes per voxel,
at different echo times, must lie above the threshold.

| Option ({class}`~hypermri.analysis.quantitative.T2FitOptions`) | Default | Meaning |
| --- | --- | --- |
| `signal_threshold` | `0` | echoes with a magnitude at or below it are left out (signal units); with `0` only zeros |
| `maximum_t2_ms` | `5000` | upper bound of T2 in ms |
| `dynamic_dim` | `"echo_idx"` | dimension of the echo times |
| `execution` | all CPU cores | parallel execution |

| Result | Unit | Meaning |
| --- | --- | --- |
| `t2` | ms | transverse relaxation time |
| `s0` | signal | signal at $t = 0$ |
| `rss_t2` | signal² | residual sum of squares |
| `echo_times_s` | s | echo times, for the reconstruction |

```{code-cell} ipython3
from hypermri.analysis.fitting.models.quantitative.t2 import monoexponential_t2_model
from hypermri.analysis.quantitative import T2FitOptions, fit_t2

echo_times_s = np.array([0.01, 0.02, 0.04, 0.06, 0.08, 0.12])
t2_true = np.linspace(30.0, 90.0, 16).reshape(4, 4)  # ms
echoes = image_series(
    "echo_idx", echo_times_s, "s",
    s0[..., None] * np.exp(-echo_times_s / (t2_true[..., None] / 1000)),
)

t2_result = fit_t2(echoes, T2FitOptions(maximum_t2_ms=1000.0, execution=serial))
compare("T2", t2_true, t2_result.t2, "ms")
```

```{code-cell} ipython3
t_fine = np.linspace(0, 0.12, 101)
plot_voxel(
    1e3 * echo_times_s, echoes.isel(voxel), 1e3 * t_fine,
    monoexponential_t2_model(t_fine, t2_result.s0.isel(voxel), t2_result.t2.isel(voxel)),
    "echo time (ms)",
)
```

```python
view = plot(echoes, PlotOptions(curve_dim="echo_idx"))
view.tool = "quantitative_fit"
```

The tool shows the input **max T2 ms** (`maximum_t2_ms`). A voxel whose T2
lies at this bound decays more slowly than the bound allows; its T2 is only
a lower limit. With `echo_idx` as curve axis the viewer also offers the
IDEAL tool (below).

## T1 (inversion recovery)

After an inversion pulse the longitudinal magnetisation recovers with $T_1$:

$$
S(\mathrm{TI}) = A \left(1 - 2\, e^{-\mathrm{TI} / T_1}\right) + B
$$

with the inversion time TI and $T_1$ in ms. {func}`~hypermri.analysis.quantitative.fit_t1`
tries every $T_1$ of a grid and solves for $A$ and $B$ by linear least
squares at each; the $T_1$ with the smallest residual wins. The signal is
fitted as given (real or complex), so the sign of the inverted signal
matters. The inversion times come from the coordinate of `inversion_idx`,
which must have the unit `ms`.

| Option ({class}`~hypermri.analysis.quantitative.T1FitOptions`) | Default | Meaning |
| --- | --- | --- |
| `t1_values_s` | 500 values from 0.01 to 10 s | trial grid of T1 in s; its spacing limits the precision |
| `fit_baseline` | `False` | fit the offset $B$; otherwise $B = 0$ |
| `weight_by_signal` | `False` | weight the residuals by the signal |
| `bounds_a`, `bounds_b` | unbounded | bounds of $A$ and $B$ in signal units |
| `dynamic_dim` | `"inversion_idx"` | dimension of the inversion times |
| `execution` | all CPU cores | parallel execution |

| Result | Unit | Meaning |
| --- | --- | --- |
| `t1` | ms | longitudinal relaxation time |
| `A`, `B` | signal | amplitude and offset |
| `rss_t1` | signal² | residual sum of squares |
| `inversion_times_ms` | ms | inversion times, for the reconstruction |

```{code-cell} ipython3
from hypermri.analysis.fitting.models.quantitative.t1 import inversion_recovery_model
from hypermri.analysis.quantitative import T1FitOptions, fit_t1

inversion_times_ms = np.array([50, 150, 300, 600, 1000, 2000, 4000])
t1_true = np.linspace(400.0, 1600.0, 16).reshape(4, 4)  # ms
inversion = image_series(
    "inversion_idx", inversion_times_ms, "ms",
    s0[..., None] * (1 - 2 * np.exp(-inversion_times_ms / t1_true[..., None])),
)

t1_grid_s = np.arange(0.1, 3.0, 0.002)
t1_result = fit_t1(inversion, T1FitOptions(t1_values_s=t1_grid_s, execution=serial))
compare("T1", t1_true, t1_result.t1, "ms")
```

```{code-cell} ipython3
ti_fine = np.linspace(0, 4000, 201)
plot_voxel(
    inversion_times_ms, inversion.isel(voxel), ti_fine,
    inversion_recovery_model(
        ti_fine,
        a=t1_result.A.isel(voxel),
        b=t1_result.B.isel(voxel),
        t1_ms=t1_result.t1.isel(voxel),
    ),
    "inversion time (ms)",
)
```

```python
view = plot(inversion, PlotOptions(curve_dim="inversion_idx"))
view.tool = "quantitative_fit"
```

The viewer uses the default grid (steps of 20 ms) and shows the checkbox
**baseline** (`fit_baseline`).

## IDEAL (chemical components)

IDEAL separates components of known frequency, for example the
hyperpolarized metabolites pyruvate and lactate, in complex images taken at
several echo times. Each voxel is modelled as

$$
S(t_n) = \sum_m \rho_m \, e^{2 \pi i (f_m + \Delta f)\, t_n},
\qquad t_n = \left(n - \tfrac{N-1}{2}\right) \Delta t
$$

with the complex amplitude $\rho_m$ of component $m$, its frequency $f_m$
relative to the reference in Hz, one field offset $\Delta f$ in Hz per voxel,
and $N$ echoes centred around zero with spacing $\Delta t$ in s.
{func}`~hypermri.analysis.quantitative.fit_ideal` solves for the amplitudes
by linear least squares and for $\Delta f$ iteratively.

| Option ({class}`~hypermri.analysis.quantitative.IDEALFitOptions`) | Default | Meaning |
| --- | --- | --- |
| `relative_frequencies_hz` | required | $f_m$ in Hz |
| `echo_spacing_s` | required | $\Delta t$ in s |
| `metabolite_names` | numbered | one name per frequency |
| `solve_for` | both | `"Field_offset"` and/or `"Theta"`, an alternating modulation of bipolar read-outs |
| `init_f_offset_hz` | `0` | start value of $\Delta f$ in Hz |
| `max_iterations` | `25` | iterations per voxel |
| `execution` | all CPU cores | parallel execution |

| Result | Unit | Meaning |
| --- | --- | --- |
| `fit_amps` | signal (complex) | $\rho_m$, along the dimension `metabolite` |
| `field_offset` | Hz | $\Delta f$ |

```{code-cell} ipython3
from hypermri.analysis.quantitative import IDEALFitOptions, fit_ideal

frequencies_hz = (0.0, 390.0)
echo_spacing_s = 0.0008
n_echoes = 8
offset_true_hz = 15.0
t_n = (np.arange(n_echoes) - (n_echoes - 1) / 2) * echo_spacing_s

rho_true = np.stack([s0 / 1000, np.linspace(0.05, 0.5, 16).reshape(4, 4)], axis=-1)
phases = np.exp(
    2j * np.pi * (np.array(frequencies_hz)[:, None] + offset_true_hz) * t_n
)
signal = np.einsum("rpm,mt->rpt", rho_true, phases)
noise = 0.005 * (rng.standard_normal(signal.shape) + 1j * rng.standard_normal(signal.shape))
multi_echo = xr.DataArray(
    signal + noise,
    dims=("read_idx", "phase_idx", "echo_idx"),
    coords={"echo_idx": ("echo_idx", np.arange(n_echoes) * echo_spacing_s, {"unit": "s"})},
)
```

The solver reports its progress, so its output is folded away here:

```{code-cell} ipython3
:tags: [hide-output]

ideal_result = fit_ideal(
    multi_echo,
    IDEALFitOptions(
        relative_frequencies_hz=frequencies_hz,
        echo_spacing_s=echo_spacing_s,
        metabolite_names=("pyruvate", "lactate"),
        solve_for=("Field_offset",),
        execution=serial,
    ),
)
```

```{code-cell} ipython3
amplitudes = np.abs(ideal_result.fit_amps)
compare("pyruvate", rho_true[..., 0], amplitudes.sel(metabolite="pyruvate"))
compare("lactate", rho_true[..., 1], amplitudes.sel(metabolite="lactate"))
print(f"field offset: {float(ideal_result.field_offset.mean()):.2f} Hz "
      f"(true {offset_true_hz} Hz)")
```

```python
view = plot(multi_echo, PlotOptions(curve_dim="echo_idx"))
view.tool = "ideal"
```

Enter the component names (`pyruvate, lactate`) and their frequencies in Hz
(`0, 390`). The echo spacing is read from the echo axis when its coordinate
is in s or ms and equally spaced; otherwise enter it in ms. The checkboxes
choose whether the field offset and Theta are fitted. **Run IDEAL** fits all
voxels; the maps of every component and of the field offset become the
overlay `ideal`, and `view.ideal_result` holds the result.

## Spectral lines

The `spectral_fit` tool fits the spectrum of every voxel of spectroscopic data. The
free induction decay (FID) is modelled as a sum of damped complex
exponentials, which are Lorentzian lines in the spectrum:

$$
s(t) = \sum_m a_m \, e^{2 \pi i f_m t} \, e^{-t / T_{2,m}^*}
$$

with the complex amplitude $a_m$ of line $m$ (its area and phase), its
frequency $f_m$ in Hz and its decay time $T_{2,m}^*$ in s.
{func}`~hypermri.analysis.spectroscopy.fit_spectrum` fits frequencies and
T2* by nonlinear least squares within the given ranges and the amplitudes by
linear least squares. {doc}`spectroscopy_fitting` explains the options,
noise and uncertainties in detail; here a 2 × 2 map of FIDs:

| Option | Unit | Meaning |
| --- | --- | --- |
| `spectral_dim` | – | dimension of the FID samples |
| `metabs` | – | names of the lines |
| `metabs_freqs_hz` | Hz | start frequency of each line |
| `initial_t2s_s` | s | start T2* of each line |
| `metabs_freq_ranges` | Hz | how far a frequency may move from its start |
| `metabs_t2_ranges` | s | how far T2* may move from its start |

| Result | Unit | Meaning |
| --- | --- | --- |
| `fit_amps` | signal (complex) | $a_m$ |
| `fit_freqs` | Hz | $f_m$ |
| `fit_t2s` | s | $T_{2,m}^*$ |

```{code-cell} ipython3
from hypermri.analysis.fitting.spectroscopy import reconstruct_fitted_signal
from hypermri.analysis.spectroscopy import fit_spectrum
from hypermri.analysis.spectroscopy.signals import generate_fid

dwell_time_s = 0.0004
time_s = np.arange(256) * dwell_time_s
lactate_true = np.array([[0.1, 0.2], [0.3, 0.4]])
fids = np.empty((2, 2, time_s.size), complex)
for index in np.ndindex(2, 2):
    fids[index] = generate_fid(
        time_axis_s=time_s,
        amplitude=np.array([1.0, lactate_true[index]]),
        freq_hz=np.array([0.0, 920.0]),
        t2_s=np.array([0.025, 0.020]),
    )
fids += 0.02 * (rng.standard_normal(fids.shape) + 1j * rng.standard_normal(fids.shape))
csi_fids = xr.DataArray(
    fids,
    dims=("read_idx", "phase_idx", "sample"),
    coords={"sample": time_s},
    attrs={"signal_domain": "temporal"},
)

spectral_result = fit_spectrum(
    csi_fids,
    {
        "spectral_dim": "sample",
        "metabs": ["pyruvate", "lactate"],
        "metabs_freqs_hz": [3.0, 915.0],
        "initial_t2s_s": [0.02, 0.02],
        "metabs_freq_ranges": 20.0,
        "metabs_t2_ranges": 0.02,
    },
)
compare("lactate", lactate_true,
        np.abs(spectral_result.fit_amps.sel(metabolite="lactate")))
```

```{code-cell} ipython3
model = reconstruct_fitted_signal(spectral_result, csi_fids)
frequency_hz = np.fft.fftshift(np.fft.fftfreq(time_s.size, d=dwell_time_s))


def spectrum(fid):
    return np.fft.fftshift(np.fft.fft(np.asarray(fid))).real


plot_voxel(
    frequency_hz, spectrum(csi_fids.isel(read_idx=1, phase_idx=1)),
    frequency_hz, spectrum(model.isel(read_idx=1, phase_idx=1)),
    "frequency (Hz)",
)
```

The viewer's spectral fit tool ("spectral fit" in the tool menu) works on
scans with a spectral dimension, for example the CSI scan of {doc}`viewer`:

```python
view = csi.plot(anatomy=rare)
view.tool = "spectral_fit"
```

The tool finds the lines of the spectrum automatically or takes lines added
at the spectral cursor; their names, start frequencies (Hz) and T2* (ms) are
edited in its table. **Fit** fits all voxels; the amplitude, frequency and
T2* maps become overlays, the fitted spectrum is drawn over the data of the
selected voxel, and **Save** keeps the result on the scan
(`view.save_fit("name")`).

## Pyruvate-to-lactate conversion (kPL)

After a spectral fit of a dynamic acquisition, the fitted amplitudes of
pyruvate $P$ and lactate $L$ form two curves over time. The conversion is
modelled by

$$
\frac{dP}{dt} = -\left(k_{PL} + \frac{1}{T_{1,P}}\right) P + k_{LP} L,
\qquad
\frac{dL}{dt} = k_{PL} P - \left(k_{LP} + \frac{1}{T_{1,L}}\right) L
$$

with the rates $k_{PL}$, $k_{LP}$ in 1/s and the relaxation times
$T_{1,P}$, $T_{1,L}$ in s. Each excitation with flip angle $\theta$ reads
the signal $\sin\theta \, M$ and leaves $\cos\theta \, M$.
{func}`~hypermri.analysis.spectroscopy.fit_pyruvate_lactate_kinetics` fits
these equations with nonlinear least squares. The default model
`"measured_pyruvate"` takes the measured pyruvate as input and fits lactate
only; `"two_site"` fits both curves.

| Option | Default | Meaning |
| --- | --- | --- |
| `pyruvate_flip_angle_deg`, `lactate_flip_angle_deg` | required | flip angle per excitation in degrees |
| `model` | `"measured_pyruvate"` | or `"two_site"` |
| `reverse_conversion` | `False` | also fit $k_{LP}$ |
| `t1_pyruvate_s`, `t1_lactate_s` | fitted | fixed T1 values in s |
| `t1_bounds_s` | `(5, 120)` | bounds of fitted T1 values in s |
| `start_time_s` | first frame | first frame of the fit |
| `frame_interval_s` | from the time coordinate | time between frames in s |

| Result | Unit | Meaning |
| --- | --- | --- |
| `k_pl_per_s`, `k_pl_std_per_s` | 1/s | $k_{PL}$ and its standard error |
| `t1_lactate_s`, `t1_lactate_std_s` | s | $T_{1,L}$ and its standard error |
| `model_lactate` | signal | fitted lactate curve |
| `fit_status` | – | `"success"` or the reason of a failure |

{func}`~hypermri.analysis.spectroscopy.simulate_pyruvate_lactate_signals`
evaluates the same model, here for curves with known $k_{PL}$:

```{code-cell} ipython3
from hypermri.analysis.spectroscopy import (
    fit_pyruvate_lactate_kinetics,
    simulate_pyruvate_lactate_signals,
)

frame_time_s = np.arange(30) * 2.0
pyruvate, lactate = simulate_pyruvate_lactate_signals(
    frame_time_s,
    k_pl_per_s=0.03,
    t1_pyruvate_s=30.0,
    t1_lactate_s=25.0,
    pyruvate_flip_angle_deg=10.0,
    lactate_flip_angle_deg=10.0,
    initial_pyruvate=1000.0,
)
coords = {"repetition_idx": frame_time_s}
pyruvate = xr.DataArray(pyruvate + rng.normal(0, 1, 30), dims="repetition_idx", coords=coords)
lactate = xr.DataArray(lactate + rng.normal(0, 1, 30), dims="repetition_idx", coords=coords)

kinetics = fit_pyruvate_lactate_kinetics(
    pyruvate,
    lactate,
    pyruvate_flip_angle_deg=10.0,
    lactate_flip_angle_deg=10.0,
    frame_interval_s=2.0,
)
print(f"kPL = {float(kinetics.k_pl_per_s):.4f} ± {float(kinetics.k_pl_std_per_s):.4f} 1/s "
      f"(true 0.03), status {kinetics.fit_status.item()}")
```

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(frame_time_s, pyruvate, "o", color="0.6", label="pyruvate")
ax.plot(frame_time_s, lactate, "o", color="0.3", label="lactate")
ax.plot(frame_time_s, kinetics.model_lactate, color="C0", label="lactate fit")
ax.set(xlabel="time (s)", ylabel="signal (a.u.)")
ax.legend(frameon=False)
fig.tight_layout()
```

In the viewer the `kinetics` tool is offered once the spectral fit tool has fitted a
dynamic acquisition whose amplitudes run along `repetition_idx` and whose
line names are recognised as pyruvate and lactate:

```python
view = dynamic_csi.plot()
view.tool = "spectral_fit"  # fit the spectra first
view.tool = "kinetics"
```

The tool takes the flip angles from the scan when it knows them; the lines,
the model, $k_{LP}$ and fixed T1 values are chosen in its controls.
**Run kinetics** fits every voxel; the kPL map becomes the overlay
`kinetics`, the modelled curve is drawn over the time course of the selected
voxel, and `view.kinetics_result` holds the result. {doc}`pyruvate_phip_rat_kidney`
applies the same fit to measured data.
