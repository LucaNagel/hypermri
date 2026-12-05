---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
language_info:
  name: python
  pygments_lexer: ipython3
---

# Hyperpolarized pyruvate bSSFP in vivo

Hi! In this notebook, we explore how to load data, using hypermri. I will show you how to load the data, how to do some plotting, how to leverage the possibilities that the xarray implementation gives you and how to get to repeatable analysis of preclinical 13C hyperpolarized data.

The study we explore was conducted on a healthy mouse. After positioning and shimming, a [spectrally-selective 3D bSSFP](https://onlinelibrary.wiley.com/doi/10.1002/mrm.29676) was performed. The sequence was started before hyperpolarized [1-13C]pyruvate was injected into the animal.

The example data are on Zenodo
([doi:10.5281/zenodo.24742011](https://doi.org/10.5281/zenodo.24742011),
CC-BY-4.0). The files are restricted for now and are used to build this
documentation. The frames on this page are views saved with `view.to_html()`.
Controls that need a running Python, such as tools and processing, are
switched off there; run the cells in Jupyter to use them.

## Import

We start by importing necessary libraries. We need hypermri for loading and processing the MRI data, matplotlib for plotting and numpy for the math stuff

```{code-cell} ipython3
import hypermri as hm
import matplotlib.pyplot as plt
import numpy as np
# Use this to make the figures interactive in Jupyter Notebook:
# %matplotlib widget
```

## Data loading

Load the scan data using `hm.Study`. `fetch_example_data` downloads the example study, which works only with access to its restricted files. For your own data, set `path` to the study folder and use your own scan numbers. You can add specific keywords to get an overview of the data using the `keywords` argument, e.g. in this case `flipangle_deg` to see the used flipangle in degree.

The parameters that are always given are the `Key`, which equates to the experiment number `E` in Bruker ParaVision. Both `SequenceClass` and `Sequence Type` indicate the measurement technique. `Reconstructions` lists the reconstructions stored by ParaVision; there is usually one, but more can be added in ParaVision, for example a phase image.

```{code-cell} ipython3
:tags: [remove-stderr]

from hypermri.datasets import fetch_example_data

path = fetch_example_data("hp_pyruvate_bssfp_mouse", quiet=True)
# Define keyword
key = "flipangle_deg"  # Or as a list: key = ["flipangle_deg", "repetition_time_ms"]

# Load the study using the path and keyword(s)
study = hm.Study(path, keywords=key, verbose=False)
study.dataframe.drop(columns="ScanObject")
```

The study folder also contains the breathing rate and temperature of the animal, recorded with PC-SAM. `study.plot_physiology()` shows them together with the scans:

```python
study.plot_physiology()
```

```{code-cell} ipython3
:tags: [remove-input]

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

Now, we define the individual scans, using the keys ("E-number" in ParaVision, left column in the hm.Study() output)

```{code-cell} ipython3
# Coronal reference -> Key = 22
t2_cor = study[22]
# Axial reference
t2_ax = study[20]
# Sagittal reference
t2_sag = study[2]
# 3D spectrally-selective bSSFP
bssfp = study[21]
# Fieldmap scan
fieldmap = study[9]
```

## Parameters

The scan objects, e.g. `t2_cor` contain the scanner-reconstructed data as `t2_cor.scanner_data`, and the data reconstructed from raw data by hypermri as `t2_cor.data`.

Both of them are xarray dataarrays. The hypermri package can reconstruct the stock scanner sequences from raw data,
so that orientation and dimension names are the same for both, and `scanner_data` and `data` can be used interchangeably (except for EPI, see {doc}`../support`).
As Paravision is returning magnitude data by default, it is recommended to use the custom reconstruction (`.data`) for further processing.

We can get an overview of the scan parameters of a measurement by calling `paper_summary()`. The rows about the animal are left out here:

```{code-cell} ipython3
:tags: [hide-output]

summary = t2_cor.paper_summary().data
summary[summary["Section"] != "Subject"]
```

You can also check for the available scan parameters by calling the `.get_parameters()` method on the scan object, e.g. t2_cor.get_parameters().

```{code-cell} ipython3
:tags: [hide-output]

parameters = t2_cor.get_parameters()
sorted(parameters)
```

The parameter values listed above can be accessed via the `params` attribute of the `Scan` object. For example, to access the value of the parameter with key 'flipangle_deg', do:

```{code-cell} ipython3
print(f"Parameter key='{key}': has value t2_cor.params['{key}'] = {t2_cor.params[key]}")

print(t2_cor.params['flipangle_deg'])
```

## Plotting

We now have a quick look at the data, after that we explore the possibilities of xarray datasets and arrays.

First we plot a slice of the anatomical datasets, the axial and coronal T2 weighted images. We then use the built-in tools to find the matching fieldmap slice and fieldmap extent.

```{code-cell} ipython3
from hypermri.visualization import compute_matching_slice, compute_xyz_plane
from hypermri.utils.plot.matplotlib_helpers import add_colorbar

# --------------- Preparing the data for plotting ----------------
# Select the anatomical slice you want to display
anat_slice_idx = 13

# Find the matching coordinates and index of the target (fieldmap) to the selected anatomical slice (slice_idx)
match = compute_matching_slice(data=t2_cor.data, target=fieldmap.scanner_data, slice_idx=anat_slice_idx)
print(f"The dimension and index matching the anatomical slice {anat_slice_idx} are: {match}")
# Extract the anatomical slice, origin and extent for plotting
anat = compute_xyz_plane(data=t2_cor.data, slice_idx=anat_slice_idx)
# Extract the fieldmap slice, origin and extent for plotting
fm = compute_xyz_plane(data=fieldmap.scanner_data, **match)

# Optionally, you can make the fieldmap transparent by setting all zero values to NaN
fm_img = fm.data.where(fm.data != 0)  #  transparent


# -------------- Plotting ----------------
# Generate figure
fig, axs = plt.subplots(2, 3, figsize=(12, 10))
# Do this to address the axs as a 1D array instead of a 2D array (this would mean you'd need to do axs[0,0], axs[0,1], etc. instead of axs[0], axs[1], etc.)
axs=axs.flatten()

# Plot the anatomical slice and the fieldmap slice in different subplots
axs[0].imshow(np.abs(anat.data), extent=anat.extent, origin=anat.origin, cmap="gray")
axs[1].imshow(fm_img, extent=fm.extent, origin=fm.origin, cmap="RdBu_r", vmin=-500, vmax=500)
axs[2].imshow(np.abs(anat.data), extent=anat.extent, origin=anat.origin, cmap="gray")
im=axs[2].imshow(fm_img, alpha=0.4, extent=fm.extent, origin=fm.origin, cmap="RdBu_r", vmin=-500, vmax=500)
add_colorbar(im, label="Fieldmap [Hz]", orientation="vertical")

# Repeat the above for the axial slice:
match = compute_matching_slice(data=t2_ax.data, target=fieldmap.scanner_data, slice_idx=anat_slice_idx)
anat = compute_xyz_plane(data=t2_ax.data, slice_idx=anat_slice_idx)
fm = compute_xyz_plane(data=fieldmap.scanner_data, **match)
fm_img = fm.data.where(fm.data != 0)  #  transparent

axs[3].imshow(np.abs(anat.data), extent=anat.extent, origin=anat.origin, cmap="gray")
axs[4].imshow(fm_img, extent=fm.extent, origin=fm.origin, cmap="RdBu_r", vmin=-200, vmax=200)
axs[5].imshow(np.abs(anat.data), extent=anat.extent, origin=anat.origin, cmap="gray")
im = axs[5].imshow(fm_img, alpha=0.4, extent=fm.extent, origin=fm.origin, cmap="RdBu_r", vmin=-200, vmax=200, interpolation="bilinear")
add_colorbar(im, label="Fieldmap [Hz]", orientation="vertical")
plt.tight_layout()
```

### Interactive plotting

There are several ways of accessing the interactive plotting utilities. First of all, we can open a **selection for all scans performed in the study**:

Execute the cell below. Select the scans you want to plot by clicking the checkbox left to the scan names. You can choose how the data is arranged, personally I prefer `side by side`. Select `E22 T2 Cor for FISP high res` and `E31 PRESS KR FW 40Hz O 5Hz`. By selecting under (on the right hand side of the scans list), you can overlay data. Select `under E31` at the E22 entry, to see the position of the PRESS voxel with respect to the coronal anatomy reference.

```python
from hypermri.visualization.study_view import plot_study
plot_study(study)
```

We can also plot the data side by side using `plot_side_by_side`. The difference here, is that you need to define the scans first (e.g. `t2_cor`, `t2_ax`, `bssfp` above).

Again, you can overlay data, using the `view X under view Y` functionality. In this case, try: 'view 2 under view 3' to overlay the spectrally selective 3D-bSSFP acquisition of the HP [1-13C]pyruvate injection onto the coronal reference.

You can modify the view of the data. Open the `Plot options`. You can see the position of the other datasets by clicking `other slices[]`.

```python
from hypermri.visualization.scan_view import plot_side_by_side
plot_side_by_side(t2_ax, t2_cor, bssfp)
```

Here are the axial reference and the bSSFP already overlaid on the coronal reference:

````{only} bssfp_views
```{raw} html
<div class="hm-snapshot-pair">
<iframe class="hm-snapshot" src="../_static/generated/t2_ax.html" loading="lazy"
        title="Axial T2 image"></iframe>
<iframe class="hm-snapshot" src="../_static/generated/bssfp_t2_cor.html" loading="lazy"
        title="Pyruvate bSSFP on the coronal T2 image"></iframe>
</div>
```
````

Additionally, data can also be visualized by calling the `plot()` method of the `Scan` object. For example, to visualize the bssfp scan, you can use the following code:

```python
bssfp.plot()
```

````{only} bssfp_views
```{raw} html
<iframe class="hm-snapshot" src="../_static/generated/bssfp.html" loading="lazy"
        title="Pyruvate bSSFP"></iframe>
```
````

You can also add anatomical references (`anatomy`) or overlays (`overlay`) to the bssfp scans:

Here we plot the spectrally selective 3D-bSSFP acquisition of the HP [1-13C]pyruvate injection and use the  `t2_ax` as the anatomical reference. As the `bssfp` data is a *coronal* dataset, and the `t2_ax` is an *axial* dataset, the default coronal view makes the anatomical data look pixelated (actually the individual slices along z). Change the perspective to axial, by selecting `view plane` -> **Read** from the dropdown. You can use the `read_idx` slider to go through the individual axial slices. `read_idx` = 14 shows a central slice, with the 2 kidneys. You can use the `metabolite_idx` slider to switch between *Pyruvate* (0) and *Lactate* (1). The `repetition_idx` slider chooses the repetition shown in the map, as a click on the time curve or the `,` and `.` keys do.

```python
bssfp.plot(anatomy=t2_ax)
```

The saved view already shows the axial plane:

````{only} bssfp_views
```{raw} html
<iframe class="hm-snapshot" src="../_static/generated/bssfp_t2_ax.html" loading="lazy"
        title="Pyruvate bSSFP on the axial T2 image"></iframe>
```
````

By using the `overlay` parameter in the `plot()` method, you can display the fieldmap as an overlay on the anatomical reference. Use the 'overlay opacity' slider to reduce the opacity of the overlay and visualize the anatomical reference more clearly.
In '> Plot Options' ->  'Overlay' -> '[] tooltips', you can activate the tooltips to display the B0 fieldmap values at the mouse cursor position in *Hz*. This can be useful to assess the B0 inhomogeneity in different regions of the anatomy.

```python
t2_ax.plot(overlay=fieldmap)
```

````{only} bssfp_views
```{raw} html
<iframe class="hm-snapshot" src="../_static/generated/t2_ax_fieldmap.html" loading="lazy"
        title="Field map on the axial T2 image"></iframe>
```
````

## Plotting - tools

The plot functions come with tools. The available tools are automatically selected based on the scan type. We start with the masking. Execute the `plot_side_by_side` function below.

Go to `tools` on the lower left and select `masks`. You can get a step by step guide by clicking the **Tutorial** checkbox.

Start by creating a new mask called `Kidney_Left` by typing the name in the `new mask name` field and clicking `Add`. Then select `freehand` from the `draw` dropdown and start drawing the ROI. Misdraws can be erased by switching the mode to `erase`.
You can go through the slices using the `slice_idx` slider. Once finished, click `Finish ROI` and repeat the same process for a second mask called `Kidney_Right`.

```python
plot_side_by_side(t2_ax, t2_cor)
```

Optional: Save the masks here:

```{code-block} python
from hypermri.utils.io.files import save_data

save_data(
    file_path="masks",
    file_name="t2_ax_left_kidney",
    file=t2_ax.masks["Kidney_Left"],
    use_timestamp=False,
)
save_data(
    file_path="masks",
    file_name="t2_ax_right_kidney",
    file=t2_ax.masks["Kidney_Right"],
    use_timestamp=False,
)
```

Load the masks that come with the example data. This overwrites your own `Kidney_Left` and `Kidney_Right` masks; skip the cell to keep them. Masks are pickle files: only load files from a source you trust.

```{code-cell} ipython3
from hypermri.utils.io.files import load_data

kidney_left_mask = load_data(
    file_path=str(path / "masks"), file_name="t2_ax_left_kidney"
)
kidney_right_mask = load_data(
    file_path=str(path / "masks"), file_name="t2_ax_right_kidney"
)

t2_ax.masks = t2_ax.masks.assign(
    Kidney_Left=kidney_left_mask,
    Kidney_Right=kidney_right_mask,
)
```

## Xarray handling

### Applying masks

We can apply the drawn masks to all datasets. The masks are stored in the `masks` attribute of the scan object. The `apply_mask` function can be used to apply a mask to the data.
The `masks` attribute is a `xarray Dataset`, with the masks stored as `DataArray` objects. The dimensions of the stored masks are the same as those of the scan data they were drawn on (in this case the axial reference scan `t2_ax`).

To get the documentation of a method in Jupyter, run its name followed by `?`:

```ipython
t2_ax.apply_mask_to?
```

`threshold=0.5` means that only voxels with mask value 0.5 (= at least 50% of voxel covered by mask) are kept, all other voxels are set to fill_value (np.nan in this case). This is necessary, because the mask, drawn on the anatomical reference is a high resolution binary, while the bssfp (`target`) has a lower resolution.
Hence, some bssfp voxels are only partially covered by the mask. The threshold allows to keep only those voxels that are sufficiently covered by the mask.

```{code-cell} ipython3
:tags: [hide-output]

bssfp_left_kidney = t2_ax.apply_mask_to(target=bssfp, mask_name='Kidney_Left', fill_value=np.nan, threshold=0.5)
bssfp_right_kidney = t2_ax.apply_mask_to(target=bssfp, mask_name='Kidney_Right', fill_value=np.nan, threshold=0.5)

print(bssfp_left_kidney)
```

You can visualize the coverage of the masks on the bSSFP data by projecting the masks to the bSSFP data and plotting them as an overlay.

To see the masks, select `view plane` -> **Read**, set the `map opacity` to 0 (this will make the bSSFP data transparent) and the `overlay opacity` to 0.5. Use the `read_idx` slider to scroll through the slices and find the kidneys.
You can also see the other kidney by going to `Plot Options` -> `Overlay` -> layer `Kidney_Right`.

```{code-cell} ipython3
SPATIAL_DIMS = ("read_idx", "phase_idx", "slice_idx")
coverage = t2_ax.project_masks_to(bssfp, spatial_dims=SPATIAL_DIMS)
```

```python
bssfp.plot(overlay=coverage,anatomy=t2_ax)
```

````{only} bssfp_views
```{raw} html
<iframe class="hm-snapshot" src="../_static/generated/kidney_coverage.html" loading="lazy"
        title="Kidney masks on the bSSFP grid"></iframe>
```
````

Now we can analyse and plot the masking results.

First we need to prepare the data:

```{code-cell} ipython3
# find the dimensions of read, phase and slice dimension:
read_idx = bssfp.data.get_axis_num('read_idx')
phase_idx = bssfp.data.get_axis_num('phase_idx')
slice_idx = bssfp.data.get_axis_num('slice_idx')

anat_slice_idx = 7


# Find the matching coordinates and index of the target (bssfp) to the selected anatomical slice (slice_idx)
# ---------- find the plotting planes --------------
match = compute_matching_slice(data=t2_cor.data, target=bssfp_left_kidney, slice_idx=anat_slice_idx)
# Extract the anatomical slice, origin and extent for plotting
plane_anat = compute_xyz_plane(data=t2_cor.data, slice_idx=anat_slice_idx)
# Extract the masked bSSFP slice, origin and extent for plotting
plane_kidney_left = compute_xyz_plane(data=np.abs(bssfp_left_kidney).sum(dim='repetition_idx', skipna=False), **match)
plane_kidney_right = compute_xyz_plane(data=np.abs(bssfp_right_kidney).sum(dim='repetition_idx', skipna=False), **match)

# Get sampling axis: (run bssfp.data.coords)
time_axis = bssfp.data.time
time_axis_pyruvate = time_axis[0::2]
time_axis_lactate = time_axis[1::2]


# --------------------- Extract signal time curves ---------------------
# Average over the imaging dimensions (read, phase, slice) to get a single time course for each kidney
signal_left_kidney = np.nanmean(np.abs(bssfp_left_kidney), axis=(read_idx, phase_idx, slice_idx)).squeeze()
signal_right_kidney = np.nanmean(np.abs(bssfp_right_kidney), axis=(read_idx, phase_idx, slice_idx)).squeeze()

# Split the signal into pyruvate and lactate
signal_left_kidney_pyruvate = signal_left_kidney[0::2]  # Pyruvate signal is at even indices
signal_left_kidney_lactate = signal_left_kidney[1::2]
signal_right_kidney_pyruvate = signal_right_kidney[0::2]
signal_right_kidney_lactate = signal_right_kidney[1::2]

# Normalize the signals to the maximum absolute value of the pyruvate signal for each kidney
signal_left_kidney_pyruvate_norm = signal_left_kidney_pyruvate / np.max(np.abs(signal_left_kidney_pyruvate))
signal_left_kidney_lactate_norm = signal_left_kidney_lactate / np.max(np.abs(signal_left_kidney_pyruvate))
signal_right_kidney_pyruvate_norm = signal_right_kidney_pyruvate / np.max(np.abs(signal_right_kidney_pyruvate))
signal_right_kidney_lactate_norm = signal_right_kidney_lactate / np.max(np.abs(signal_right_kidney_pyruvate))
```

Now we can plot the resulting masked bSSFP scan

```{code-cell} ipython3
fig, ax = plt.subplots(3,2, figsize=(10,10))
ax=ax.flatten()
ax[0].imshow(np.abs(plane_anat.data), extent=plane_anat.extent, origin=plane_anat.origin, cmap="bone")
ax[0].imshow(np.abs(np.squeeze(plane_kidney_left.data)), extent=plane_kidney_left.extent, origin=plane_kidney_left.origin, cmap="inferno")
ax[0].imshow(np.abs(np.squeeze(plane_kidney_right.data)), extent=plane_kidney_right.extent, origin=plane_kidney_right.origin, cmap="inferno")
ax[1].plot(np.abs(np.squeeze(signal_left_kidney)), label='Left Kidney')
ax[1].plot(np.abs(np.squeeze(signal_right_kidney)), label='Right Kidney')
ax[1].legend()
ax[1].set_xlabel('Repetition Index')
ax[1].set_ylabel('Signal (a.u.)')
ax[1].set_title('Average Signal')
ax[2].plot(time_axis_pyruvate, np.abs(np.squeeze(signal_left_kidney_pyruvate)), label='Left Kidney Pyruvate', color='blue')
ax[2].plot(time_axis_pyruvate, np.abs(np.squeeze(signal_right_kidney_pyruvate)), label='Right Kidney Pyruvate', color='red')
ax[2].plot(time_axis_lactate, np.abs(np.squeeze(signal_left_kidney_lactate)), label='Left Kidney Lactate', linestyle='--', color='blue')
ax[2].plot(time_axis_lactate, np.abs(np.squeeze(signal_right_kidney_lactate)), label='Right Kidney Lactate', linestyle='--', color='red')
ax[2].set_xlim([0, 100])
ax[2].legend()
ax[2].set_xlabel('Time (s)')
ax[2].set_ylabel('Signal (a.u.)')
ax[2].set_title('Pyruvate and Lactate Signal')

ax[3].plot(time_axis_pyruvate, np.abs(np.squeeze(signal_left_kidney_pyruvate_norm)), label='Left Kidney Pyruvate', color='blue')
ax[3].plot(time_axis_pyruvate, np.abs(np.squeeze(signal_right_kidney_pyruvate_norm)), label='Right Kidney Pyruvate', color='red')
ax[3].plot(time_axis_lactate, np.abs(np.squeeze(signal_left_kidney_lactate_norm)), label='Left Kidney Lactate', linestyle='--', color='blue')
ax[3].plot(time_axis_lactate, np.abs(np.squeeze(signal_right_kidney_lactate_norm)), label='Right Kidney Lactate', linestyle='--', color='red')
ax[3].set_xlim([0, 100])
ax[3].legend()
ax[3].set_xlabel('Time (s)')
ax[3].set_ylabel('Normalized Signal (a.u.)')
ax[3].set_title('Normalized Pyruvate and Lactate Signal')

ax[4].plot(time_axis_pyruvate, np.cumsum(np.abs(np.squeeze(signal_left_kidney_pyruvate_norm))), label='Left Kidney Pyruvate', color='blue')
ax[4].plot(time_axis_pyruvate, np.cumsum(np.abs(np.squeeze(signal_right_kidney_pyruvate_norm))), label='Right Kidney Pyruvate', color='red')
ax[4].plot(time_axis_lactate, np.cumsum(np.abs(np.squeeze(signal_left_kidney_lactate_norm))), label='Left Kidney Lactate', linestyle='--', color='blue')
ax[4].plot(time_axis_lactate, np.cumsum(np.abs(np.squeeze(signal_right_kidney_lactate_norm))), label='Right Kidney Lactate', linestyle='--', color='red')
ax[4].set_xlim([0, 100])
ax[4].legend()
ax[4].set_xlabel('Time (s)')
ax[4].set_ylabel('Cumulative Normalized Signal (a.u.)')
ax[4].set_title('Cumulative Normalized Pyruvate and Lactate Signal')


plt.tight_layout()
```

You can see from the plots above, that the signal curves have background. This is especially apparent for the cumulative signal curves, where you can see the signal increase before the injected signal arrives (0 - 30s).

To get a proper estimate of the area under the curve (AUC) ratio (AUCR) which is calculated via

$AUCR = \frac{AUC_{lactate}}{AUC_{pyruvate}}$

with

$AUC = \int_0^T S(t) dt$

where $S(t)$ is the signal time curve of Lactate or Pyruvate.

There are a couple of things to consider
1. If there is a variation of signal phase across the voxels in a ROI, and you integrate the complex signal over the ROI, you might accidentally reduce the total signal due to phase cancellation
2. Integrating the magnitude signal of the bSSFP data avoids that issue, but increases the total noise factor, because the complex white noise can not cancel anymore (Rician noise.)
3. The background signal also affects the estimated AUCR, because of

$AUCR = \frac{AUC_{lactate}}{AUC_{pyruvate}} \neq \frac{AUC_{lactate} + background}{AUC_{pyruvate} + background} $

In order to avoid these issues, we can use the built-in functions `estimate_noise` to estimate the background from the signal free repetitions, and `calculate_auc_ratio` that takes in the data, the masks and the calculated background.

```{code-cell} ipython3
from hypermri.analysis.spectroscopy import calculate_auc_ratio, estimate_noise

# Extract the pyruvate and lactate signal
bssfp_pyruvate = bssfp.data.isel(repetition_idx=slice(0, None, 2))
bssfp_lactate    = bssfp.data.isel(repetition_idx=slice(1, None, 2))

# Use built in noise estimation function to estimate the noise level from the first 10 frames of the bSSFP data
sigma = estimate_noise(bssfp.data,
                                         method="noise_frames", # Indicate that the noise is estimated from signal free repetitions
                                         selection=list(range(10)), # Which repetitions to use for the noise estimation
                                         selection_dim="repetition_idx") # Indicate which dimension the selection is applied to

# Convert mask from t2_ax to bssfp space
mask_bssfp_kidney_left = t2_ax.project_masks_to(bssfp, "Kidney_Left", threshold=0.5)["Kidney_Left"]
mask_bssfp_kidney_right = t2_ax.project_masks_to(bssfp, "Kidney_Right", threshold=0.5)["Kidney_Right"]

# Calculate the AUC ratio for the left and right kidney using both phase-adjusted and magnitude methods
# The default method is 'phase_aligned',
res_phase_adjusted_left_kidney = calculate_auc_ratio(bssfp_pyruvate, bssfp_lactate, mask_bssfp_kidney_left.squeeze(), sigma, plot=True, method='phase_aligned')
res_magnitude_left_kidney = calculate_auc_ratio(bssfp_pyruvate, bssfp_lactate, mask_bssfp_kidney_left.squeeze(), sigma, plot=True, method='magnitude')

res_phase_adjusted_right_kidney = calculate_auc_ratio(bssfp_pyruvate, bssfp_lactate, mask_bssfp_kidney_right.squeeze(), sigma, plot=True)
res_magnitude_right_kidney = calculate_auc_ratio(bssfp_pyruvate, bssfp_lactate, mask_bssfp_kidney_right.squeeze(), sigma, plot=True, method='magnitude')
```

You can check the results of the AUC ratio calculations for the left and right kidneys using both methods by simply printing the results:

```{code-cell} ipython3
print(f"Left Kidney AUC ratio (phase-adjusted): {res_phase_adjusted_left_kidney['auc_ratio']:.3f}") # :.3f rounds to 3 decimal places

# To see all possible results, you can print the entire dictionary:
print(res_phase_adjusted_left_kidney)
```

```{code-cell} ipython3
import pandas as pd

results = {
    "Phase-adjusted": (res_phase_adjusted_right_kidney, res_phase_adjusted_left_kidney),
    "Magnitude": (res_magnitude_right_kidney, res_magnitude_left_kidney),
}
pd.DataFrame(
    {
        method: {
            "Kidney Right": right["auc_ratio"].item(),
            "std(Kidney Right)": right["auc_ratio_std"].item(),
            "Kidney Left": left["auc_ratio"].item(),
            "std(Kidney Left)": left["auc_ratio_std"].item(),
        }
        for method, (right, left) in results.items()
    }
).T.round(3)
```
