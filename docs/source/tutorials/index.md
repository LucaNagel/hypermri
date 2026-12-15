# Tutorials

Each tutorial is a short notebook: the code cells are run while the
documentation is built, and the output below them is the real result.
The buttons at the top of each tutorial page download it as a Jupyter
notebook or run it on [Binder](https://mybinder.org) in the browser, without
installing anything. A Binder session needs a few minutes to start and is
deleted after some time without use, so save your own changes locally.

The two pyruvate tutorials download their in vivo data from Zenodo on first
use. The loading, reconstruction
and viewer tutorials use the public *Lego phantom* session of the BrukerAPI
test data set (Pšorn, Zenodo,
[doi:10.5281/zenodo.4048253](https://doi.org/10.5281/zenodo.4048253),
CC-BY-4.0): 45 Bruker ParaVision 6.0.1 scans of a Lego brick in water,
including FLASH, RARE, EPI, diffusion, CSI and single-voxel spectroscopy.
Download
[20200612_094625_lego_phantom_3_1_2.zip](https://zenodo.org/records/4048253/files/20200612_094625_lego_phantom_3_1_2.zip?download=1)
(780 MB) and unpack it.

```{toctree}
:hidden:

pyruvate_bssfp
pyruvate_phip_rat_kidney
loading
reconstruction
spectroscopy_fitting
dce_fitting
viewer
viewer_fitting
```

::::{grid} 1 2 2 3
:gutter: 3
:class-container: hm-tutorial-cards

:::{grid-item-card} {octicon}`beaker` Pyruvate bSSFP in vivo
:link: pyruvate_bssfp
:link-type: doc

```{raw} html
<img class="hm-card-thumb" src="../_static/thumbnails/pyruvate_bssfp.png"
     alt="Hyperpolarized pyruvate on a T2 image" loading="lazy" onerror="this.remove()">
```

Hyperpolarized pyruvate in a mouse: overlays, kidney masks, time courses and
the lactate/pyruvate ratio.
:::

:::{grid-item-card} {octicon}`pulse` Pyruvate (PHIP) spectroscopy in vivo
:link: pyruvate_phip_rat_kidney
:link-type: doc

```{raw} html
<img class="hm-card-thumb" src="../_static/thumbnails/pyruvate_phip_rat_kidney.png"
     alt="Fitted metabolite time courses" loading="lazy" onerror="this.remove()">
```

Four PHIP pyruvate injections in a rat kidney: spectral fitting, SNR,
lactate/pyruvate AUC ratio and k_PL.
:::

:::{grid-item-card} {octicon}`file-directory` Loading data
:link: loading
:link-type: doc

```{raw} html
<img class="hm-card-thumb" src="../_static/thumbnails/loading.png"
     alt="RARE image of the Lego phantom" loading="lazy" onerror="this.remove()">
```

A scanner session as a `Study`, single scans with `load_scan()`, loading
modes and scan parameters.
:::

:::{grid-item-card} {octicon}`sync` Reconstruction
:link: reconstruction
:link-type: doc

```{raw} html
<img class="hm-card-thumb" src="../_static/thumbnails/reconstruction.png"
     alt="FLASH image reconstructed from raw k-space" loading="lazy" onerror="this.remove()">
```

The scanner's image next to HyperMRI's reconstruction from raw k-space,
reconstruction options and where a result came from.
:::

:::{grid-item-card} {octicon}`graph` Spectroscopy fitting
:link: spectroscopy_fitting
:link-type: doc

```{raw} html
<img class="hm-card-thumb" src="../_static/thumbnails/spectroscopy_fitting.png"
     alt="Two-peak spectrum with fit and residual" loading="lazy" onerror="this.remove()">
```

Fit a synthetic two-peak FID, check the fit and estimate uncertainties.
Runs without any downloaded data.
:::

:::{grid-item-card} {octicon}`graph` DCE fitting
:link: dce_fitting
:link-type: doc

```{raw} html
<img class="hm-card-thumb" src="../_static/thumbnails/dce_fitting.png"
     alt="Tissue concentration curve with its Tofts fit" loading="lazy" onerror="this.remove()">
```

DCE models with references, S0, excluded time points and the fit options.
Runs without any downloaded data.
:::

:::{grid-item-card} {octicon}`eye` Viewer
:link: viewer
:link-type: doc

```{raw} html
<img class="hm-card-thumb" src="../_static/thumbnails/viewer.png"
     alt="CSI map on the anatomy with the spectrum of one voxel" loading="lazy" onerror="this.remove()">
```

Spectroscopy on an anatomy, masks, several scans side by side and the fit
tool.
:::

:::{grid-item-card} {octicon}`graph` Fitting in the viewer
:link: viewer_fitting
:link-type: doc

ADC, T2, T1, IDEAL, spectral lines and kPL: the model equation, its
parameters and a fit of simulated data for every fit tool of the viewer.
:::
::::
