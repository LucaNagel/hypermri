---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
language_info:
  name: python
  pygments_lexer: ipython3
---

# First look

This page loads a scanner session, picks one scan, looks at its data and
opens it in the viewer.

## Example data

The example is a hyperpolarized [1-13C]pyruvate experiment on a healthy mouse,
measured at 7 T with Bruker ParaVision 7 (Zenodo,
[doi:10.5281/zenodo.24742011](https://doi.org/10.5281/zenodo.24742011),
CC-BY-4.0). Its files are restricted for now and are used to build this
documentation, so the download below works only with access to them. To follow
along with your own data, set `study_path` to the study folder instead and use
your own scan numbers.

```{code-cell} ipython3
from hypermri.datasets import fetch_example_data

study_path = fetch_example_data("hp_pyruvate_bssfp_mouse", quiet=True)
```

## Load the session

{class}`~hypermri.Study` finds every scan folder, detects the vendor and the
sequence of each scan and sorts them by acquisition time. It reads parameters
and the scanner's own reconstruction, not the raw data.

```{code-cell} ipython3
:tags: [remove-stderr]

from hypermri import Study

study = Study(study_path, verbose=False)
study.dataframe[["SequenceClass", "Scan Name", "Measurement Time"]]
```

## One scan

A study is indexed by the scan number. Scan 22 is a coronal T2-weighted
image. Its class names the detected sequence, and `params` holds the scan
parameters.

```{code-cell} ipython3
t2_cor = study[22]
print(type(t2_cor).__name__, t2_cor.params["flipangle_deg"], "degrees")
```

The image is an {class}`xarray.DataArray`; its dimensions, coordinates and
attributes are described in {doc}`../concepts/data_model`. `squeeze` leaves out
the dimensions of length one.

```{code-cell} ipython3
t2_cor.data.squeeze(drop=True)
```

{func}`~hypermri.visualization.image_planes.compute_xyz_plane` prepares one slice with its
position in mm for your own Matplotlib figure:

```{code-cell} ipython3
import matplotlib.pyplot as plt

from hypermri.visualization import compute_xyz_plane

plane = compute_xyz_plane(data=abs(t2_cor.data), slice_idx=12)
fig, ax = plt.subplots()
ax.imshow(plane.data, extent=plane.extent, origin=plane.origin, cmap="gray")
ax.set_title("Coronal T2 image, slice 12");
```

## Open the viewer

In Jupyter, `t2_cor.plot()` as the last line of a cell shows the interactive
viewer. Click the image or use the arrow keys to move through the voxels, and
change slice and colour range with the controls.

```python
t2_cor.plot()
```

````{only} bssfp_views
```{raw} html
<iframe class="hm-snapshot" src="../_static/generated/t2_cor.html" loading="lazy"
        title="Coronal T2 image in the HyperMRI viewer"></iframe>
```
````

The pyruvate images of scan 21 can be drawn on this anatomy. The curve shows
the signal of the selected voxel over time:

```python
bssfp = study[21]
bssfp.plot(anatomy=t2_cor)
```

````{only} bssfp_views
```{raw} html
<iframe class="hm-snapshot" src="../_static/generated/bssfp_t2_cor.html" loading="lazy"
        title="Pyruvate bSSFP on the coronal T2 image"></iframe>
```
````

The frames above are these views saved with `view.to_html("view.html")`: a
single HTML file that opens in any browser without Python. Controls that need
a new computation, such as another map slice, stay greyed out there.

## Next

- {doc}`../tutorials/pyruvate_bssfp`: masks, time courses and the
  lactate/pyruvate ratio of this dataset.
- {doc}`../tutorials/loading`: loading modes, single scans and the study table.
- {doc}`../tutorials/viewer`: anatomy under spectroscopy, masks and the fit
  tool.
