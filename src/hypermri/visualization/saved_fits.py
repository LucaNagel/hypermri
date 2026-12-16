"""Fits of the browser viewer saved on the plotted object.

A fit run in the browser viewer (spectral fit tool, quantitative fit tool or IDEAL
tool) is kept by the view until the next run. Saving it stores a copy under a
chosen name in ``saved_fits`` of the plotted object: the attribute
``scan.saved_fits`` of a scan, or ``data.attrs["saved_fits"]`` of a plotted
DataArray. Nothing is written to disk. A view opened later on the same
object shows the saved fits as overlays.

Examples
--------
>>> import xarray as xr
>>> data = xr.DataArray([[1.0, 2.0]], dims=("read_idx", "phase_idx"))
>>> fit = SavedFit("quantitative", "t2", xr.Dataset({"t2": data}))
>>> save_fit(data, "kidney_t2", fit)
>>> sorted(saved_fits(data))
['kidney_t2']
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import xarray as xr

from hypermri.analysis.fitting.models.quantitative.adc import MODEL as ADC_MODEL
from hypermri.analysis.fitting.models.quantitative.adc_biexponential import (
    MODEL as ADC_BIEXP_MODEL,
)
from hypermri.analysis.fitting.models.quantitative.ideal import MODEL as IDEAL_MODEL
from hypermri.analysis.fitting.models.quantitative.t1 import MODEL as T1_MODEL
from hypermri.analysis.fitting.models.quantitative.t2 import MODEL as T2_MODEL
from hypermri.analysis.fitting.models.spectroscopy.fid_model import MODEL as FID_MODEL

__all__ = [
    "FIT_TOOL_MODELS",
    "SavedFit",
    "check_fit_name",
    "save_fit",
    "saved_fits",
]

#: Fit tools of the viewer whose fits can be saved, with the models each
#: tool fits: the spectral fit tool, the quantitative fit tool and IDEAL.
FIT_TOOL_MODELS: dict[str, tuple[str, ...]] = {
    "spectral": (FID_MODEL,),
    "quantitative": (ADC_MODEL, ADC_BIEXP_MODEL, T2_MODEL, T1_MODEL),
    "ideal": (IDEAL_MODEL,),
}

# Name of the attribute (scan) or attrs key (DataArray) holding the fits.
_SAVED_FITS = "saved_fits"

# Fit names are overlay names and prefixes of overlay map names.
_NAME_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")


@dataclass(frozen=True)
class SavedFit:
    """One fit saved from the browser viewer.

    Attributes
    ----------
    tool : str
        Viewer tool that ran the fit, a key of :data:`FIT_TOOL_MODELS`:
        ``"spectral"`` (spectral fit tool), ``"quantitative"`` (quantitative
        fit tool) or ``"ideal"`` (IDEAL tool).
    model : str
        Fitting model, the name that selects it in
        :func:`hypermri.fit` and that fit results store in
        ``attrs["model"]``: ``"fid_pseudo_inv"`` for the spectral fit tool;
        ``"adc"``, ``"adc_biexp"``, ``"t2"`` or ``"t1"`` for the quantitative
        fit tool; ``"ideal"`` for the IDEAL tool.
    results : xarray.Dataset
        Fit result with the voxel dimensions of the fitted data. Spectral
        fits hold ``fit_freqs`` (Hz), ``fit_t2s`` (s) and ``fit_amps`` over
        ``metabolite``; curve fits hold ``adc`` (mm²/s), ``t2`` or ``t1``
        (ms) and their companions; IDEAL fits hold complex ``fit_amps`` over
        ``metabolite`` and, when fitted, ``field_offset`` (Hz).
    params : xarray.Dataset or None
        Fit options of a spectral fit (the ``fit_params`` of
        :func:`~hypermri.visualization.fit_tool.run_fit`); None for the
        other tools.

    Raises
    ------
    ValueError
        If ``tool`` is not a key of :data:`FIT_TOOL_MODELS` or ``model`` is
        not one of the models of that tool.
    TypeError
        If ``results`` is not a Dataset or ``params`` is neither a Dataset
        nor None.
    """

    tool: str
    model: str
    results: xr.Dataset
    params: xr.Dataset | None = None

    def __post_init__(self) -> None:
        """Check the tool, its model and the Dataset types."""
        if self.tool not in FIT_TOOL_MODELS:
            raise ValueError(
                f"SavedFit tool must be one of {tuple(FIT_TOOL_MODELS)}; "
                f"got {self.tool!r}."
            )
        if self.model not in FIT_TOOL_MODELS[self.tool]:
            raise ValueError(
                f"SavedFit model of the {self.tool} tool must be one of "
                f"{FIT_TOOL_MODELS[self.tool]}; got {self.model!r}."
            )
        if not isinstance(self.results, xr.Dataset):
            raise TypeError("SavedFit results must be an xarray.Dataset.")
        if self.params is not None and not isinstance(self.params, xr.Dataset):
            raise TypeError("SavedFit params must be an xarray.Dataset or None.")


def check_fit_name(name: str) -> str:
    """Return a fit name without surrounding spaces, or raise.

    Parameters
    ----------
    name : str
        Name typed by the user. It must start with a letter and contain only
        letters, digits, ``_`` and ``-``, because it also names the overlay
        and its maps.

    Returns
    -------
    str
        The name without leading and trailing spaces.

    Raises
    ------
    ValueError
        If the name is empty or contains other characters.
    """
    stripped = str(name).strip()
    if not _NAME_PATTERN.fullmatch(stripped):
        raise ValueError(
            f"Fit name {stripped!r} is not valid: start with a letter and use "
            "only letters, digits, '_' and '-'."
        )
    return stripped


def saved_fits(obj: Any) -> dict[str, SavedFit]:
    """Return the fits saved on a plotted object.

    Parameters
    ----------
    obj : object
        Scan or DataArray (or Dataset) shown by the viewer. Not modified.

    Returns
    -------
    dict of str to SavedFit
        The stored dictionary (``obj.saved_fits`` or
        ``obj.attrs["saved_fits"]``), so deleting an entry removes the fit;
        an empty new dictionary when nothing is saved yet or ``obj`` is
        None.
    """
    if obj is None:
        return {}
    if isinstance(obj, xr.DataArray | xr.Dataset):
        stored = obj.attrs.get(_SAVED_FITS)
    else:
        stored = getattr(obj, _SAVED_FITS, None)
    return stored if isinstance(stored, dict) else {}


def save_fit(obj: Any, name: str, fit: SavedFit) -> None:
    """Store a deep copy of a fit on a plotted object under a name.

    A fit already saved under ``name`` is replaced.

    Parameters
    ----------
    obj : object
        Scan or DataArray (or Dataset) shown by the viewer. A scan gets or
        extends the attribute ``saved_fits``; a DataArray or Dataset the
        ``attrs`` entry ``"saved_fits"``. Such an entry is not written by
        ``to_netcdf``; remove it before writing.
    name : str
        Fit name, checked with :func:`check_fit_name`.
    fit : SavedFit
        Fit to store. Its Datasets are copied, so later runs in the viewer
        do not change the saved fit.

    Raises
    ------
    ValueError
        If the name is not valid or ``obj`` is None.
    """
    name = check_fit_name(name)
    if obj is None:
        raise ValueError("save_fit needs the plotted scan or DataArray.")
    copy = SavedFit(
        fit.tool,
        fit.model,
        fit.results.copy(deep=True),
        None if fit.params is None else fit.params.copy(deep=True),
    )
    if isinstance(obj, xr.DataArray | xr.Dataset):
        stored = obj.attrs.get(_SAVED_FITS)
        if not isinstance(stored, dict):
            stored = obj.attrs[_SAVED_FITS] = {}
    else:
        stored = getattr(obj, _SAVED_FITS, None)
        if not isinstance(stored, dict):
            stored = {}
            setattr(obj, _SAVED_FITS, stored)
    stored[name] = copy
