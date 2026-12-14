"""Averaging of repetitions before a fit.

A fit of averaged repetitions has no ``repetition_idx`` dimension, while the
data of the scan keep it. The averaged range is recorded in the attribute
:data:`AVERAGED_REPETITIONS_ATTR` of the averaged data, which the fit results
inherit; :func:`fitted_data` then rebuilds the fitted input from the data, so
residuals, refits and statistics compare a fit with the samples it was fitted
to.
"""

from typing import Any

import xarray as xr

#: Attribute with the first and last averaged repetition, ``[first, last]``.
AVERAGED_REPETITIONS_ATTR = "averaged_repetitions"

_REPETITION_DIM = "repetition_idx"


def average_repetitions(data: xr.DataArray, first: int, last: int) -> xr.DataArray:
    """Average the repetitions ``first`` to ``last`` (both included).

    The mean is taken over ``repetition_idx`` of the complex samples, so
    the phase of each repetition is kept. Non-finite samples propagate into
    the mean, as in the averaged display of the viewer.

    Parameters
    ----------
    data : xarray.DataArray
        Data with a ``repetition_idx`` dimension, for example complex FIDs
        along ``acquisition_idx``. Not modified.
    first, last : int
        Positional indices of the first and last averaged repetition,
        ``0 <= first <= last < data.sizes["repetition_idx"]``.

    Returns
    -------
    xarray.DataArray
        The mean without ``repetition_idx``, with the other dimensions,
        coordinates, attributes and dtype of ``data``, and
        ``attrs[AVERAGED_REPETITIONS_ATTR] == [first, last]``.

    Raises
    ------
    ValueError
        If ``data`` has no ``repetition_idx`` dimension or the range lies
        outside it.

    Examples
    --------
    >>> mean = average_repetitions(scan.data, 2, 9)  # doctest: +SKIP
    >>> mean.attrs["averaged_repetitions"]  # doctest: +SKIP
    [2, 9]
    """
    if _REPETITION_DIM not in data.dims:
        raise ValueError(
            "average_repetitions: the data have no repetition_idx dimension "
            f"(dimensions {list(data.dims)})."
        )
    n_repetitions = data.sizes[_REPETITION_DIM]
    first, last = int(first), int(last)
    if not 0 <= first <= last < n_repetitions:
        raise ValueError(
            f"average_repetitions: repetitions {first} to {last} are not a range "
            f"of the {n_repetitions} repetitions (0 to {n_repetitions - 1})."
        )
    mean = data.isel({_REPETITION_DIM: slice(first, last + 1)}).mean(
        _REPETITION_DIM, keep_attrs=True
    )
    mean.attrs = {**data.attrs, AVERAGED_REPETITIONS_ATTR: [first, last]}
    return mean


def averaged_range(obj: Any) -> tuple[int, int] | None:
    """Return the averaged repetitions recorded on data or fit results.

    Parameters
    ----------
    obj : xarray.DataArray or xarray.Dataset or None
        Averaged data of :func:`average_repetitions`, fit results of such
        data, or any other object. Not modified.

    Returns
    -------
    tuple of int or None
        ``(first, last)`` of :data:`AVERAGED_REPETITIONS_ATTR`, or None when
        ``obj`` records no averaging.
    """
    value = getattr(obj, "attrs", {}).get(AVERAGED_REPETITIONS_ATTR)
    if value is None:
        return None
    first, last = (int(index) for index in value)
    return first, last


def fitted_data(data: xr.DataArray, fit_results: xr.Dataset) -> xr.DataArray:
    """Return the samples a fit was fitted to.

    Parameters
    ----------
    data : xarray.DataArray
        Data of the scan, with ``repetition_idx`` when the fit averaged
        repetitions. Not modified.
    fit_results : xarray.Dataset
        Fit results; the attribute :data:`AVERAGED_REPETITIONS_ATTR` names
        the averaged repetitions. Not modified.

    Returns
    -------
    xarray.DataArray
        ``data`` itself for a fit without averaging, otherwise the mean of
        :func:`average_repetitions` over the recorded range.

    Raises
    ------
    ValueError
        If the recorded range does not fit the repetitions of ``data``.
    """
    averaged = averaged_range(fit_results)
    if averaged is None or averaged_range(data) == averaged:
        return data
    return average_repetitions(data, *averaged)


def carry_averaged_range(result: xr.Dataset, data: xr.DataArray) -> xr.Dataset:
    """Record on fit results the averaged repetitions of their input.

    Parameters
    ----------
    result : xarray.Dataset
        Fit results of ``data``. Changed in place: its attributes get
        :data:`AVERAGED_REPETITIONS_ATTR` when ``data`` has it, and lose it
        otherwise.
    data : xarray.DataArray
        Fitted input. Not modified.

    Returns
    -------
    xarray.Dataset
        ``result``, for chaining.
    """
    averaged = averaged_range(data)
    if averaged is None:
        result.attrs.pop(AVERAGED_REPETITIONS_ATTR, None)
    else:
        result.attrs[AVERAGED_REPETITIONS_ATTR] = list(averaged)
    return result
