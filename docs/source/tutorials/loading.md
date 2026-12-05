---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
language_info:
  name: python
  pygments_lexer: ipython3
---

# Loading data

HyperMRI loads a scan folder once, detects the vendor and the sequence, and
returns an object that knows the scan's parameters and reconstructions. This
tutorial shows the two entry points, a whole session and a single scan.

```{code-cell} ipython3
from pathlib import Path

study_path = Path("20200612_094625_lego_phantom_3_1_2")
```

```{code-cell} ipython3
:tags: [remove-cell]

# The documentation build reads its local copy of the phantom.
import os

study_path = Path(os.environ["HYPERMRI_DOCS_PHANTOM"])
```

## A whole session

{class}`~hypermri.Study` collects every scan below a folder. By default it
sorts them by acquisition time and runs each sequence's *minimal*
reconstruction, which for Bruker data reads the scanner image (`2dseq`).

```{code-cell} ipython3
from hypermri import Study

study = Study(study_path)
```

The scan table is a {class}`pandas.DataFrame`; in Jupyter, `Study(path)` shows
it coloured by sequence.

Scans are indexed by their scan (experiment) number, as in ParaVision:

```{code-cell} ipython3
flash = study[3]
```

Scans that could not be loaded are not dropped silently; they are listed with
the reason:

```{code-cell} ipython3
study.load_errors
```

## Loading modes

Reading data costs time and memory, so the amount is chosen explicitly. Both
{class}`~hypermri.Study` (`load_data=`) and {func}`~hypermri.load_scan`
(`mode=`) accept the same three modes:

| Mode | Reads | Use |
| --- | --- | --- |
| `"lazy"` | parameters only | browsing a session, building tables |
| `"minimal"` | parameters and the scanner image | looking at images (default of `Study`) |
| `"full"` | also raw data, all default reconstructions | reconstruction and fitting |

```{code-cell} ipython3
lazy_study = Study(study_path, verbose=False, load_data="lazy")
lazy_study[3].get_available_reconstructions()
```

A lazy scan still reconstructs on request; `reconstruct` reads what it needs
({doc}`reconstruction`).

## A single scan

{func}`~hypermri.load_scan` loads one scan folder. Its default mode is
`"lazy"`.

```{code-cell} ipython3
from hypermri import load_scan

csi = load_scan(study_path / "30", mode="minimal")
csi
```

## Parameters

Each scan exposes vendor-independent parameter names with units in the name.
{meth}`~hypermri.MRIExperiment.get_parameters` lists them and
{meth}`~hypermri.MRIExperiment.get` reads one:

```{code-cell} ipython3
names = flash.get_parameters()
len(names), sorted(names)[:8]
```

## Breathing rate and temperature

`Study` also reads the breathing rate and temperature recorded with PC-SAM.
The raw recordings (`.trd`) cannot be read, so export them as text first:

1. Open the recording in the trend map of PC-SAM.
2. Export the data as a `.txt` file.
3. Save the file in the study folder or in a folder directly inside it.

The files are found by their content, so their names do not matter. Several
recordings are joined in time, and copies of the same recording are used once.
The files are read on first use, not when the study is loaded. The phantom
study has no recording, so these lines are not run here:

```{code-block} python
study.physiology  # table of all samples, or None without an export
study.load_physiology("path/to/Trend3.txt")  # a file or folder elsewhere
study.plot_physiology()
```

The plot needs a running notebook kernel. It shows both signals and marks the
scans by name. Choose a time range with the text fields or by dragging in the
plot, and choose scans in the list. Minimum, maximum, mean, median and
standard deviation of both signals are always calculated for the shown range
and for each selected scan in it. A scan that is only partly shown is
evaluated over its whole duration.

Temperatures of 0 °C or below and negative breathing rates mean that the sensor
gave no value; they become `NaN` and are left out. A breathing rate of 0 can
be real, so it is kept, and a note below the table gives the number of such
samples.

The scan times come from the scanner and the sample times from the PC-SAM
computer. HyperMRI does not align the two clocks, so a difference between them
shifts the samples relative to the scans.

## Next

- {doc}`reconstruction`: reconstruct the FLASH scan from raw k-space.
- {doc}`../concepts/data_model`: dimensions, coordinates and attributes of the
  loaded data.
