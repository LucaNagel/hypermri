"""Statistics of breathing rate and temperature during scans."""

import pandas as pd

from hypermri.utils.io.loaders import RESPIRATION_COLUMN, TEMPERATURE_COLUMN

#: Signals of the statistics, in table order. The keys are the data columns.
SIGNAL_NAMES = {
    RESPIRATION_COLUMN: "Breathing rate (1/min)",
    TEMPERATURE_COLUMN: "Temperature (°C)",
}

_STATISTICS = ["min", "max", "mean", "median", "std"]


def compute_physiology_statistics(
    data: pd.DataFrame, *, windows: pd.DataFrame | None = None
) -> pd.DataFrame:
    """
    Compute statistics of breathing rate and temperature in time windows.

    Parameters
    ----------
    data : pandas.DataFrame
        Samples with the columns ``Timestamp`` (naive local time), ``Resp/m``
        (breaths per minute) and ``°C``, as returned by
        :func:`hypermri.utils.io.loaders.load_physiology`.
    windows : pandas.DataFrame, optional
        One row per time window with the columns ``name``,
        ``measurement_start_time_obj`` and ``measurement_end_time_obj``
        (naive local times), for example the table of
        :func:`hypermri.utils.io.loaders.load_scan_timing`. Both limits
        belong to the window. None (default) uses the whole recording.

    Returns
    -------
    pandas.DataFrame
        Two rows per window, first the breathing rate and then the
        temperature, in the order of ``windows``. The columns are ``name``,
        ``start``, ``end``, ``signal``, ``n_samples``, ``min``, ``max``,
        ``mean``, ``median`` and ``std``. ``signal`` names the quantity and
        its unit, which also applies to the statistics.

    Raises
    ------
    ValueError
        If ``data`` or ``windows`` lacks a column; the message names it.

    Notes
    -----
    NaN samples are ignored and not counted in ``n_samples``. A breathing rate
    of 0 is included. ``std`` is the sample standard deviation (division by
    ``n_samples - 1``) and NaN for fewer than two samples. Without samples,
    ``n_samples`` is 0 and all statistics are NaN. Every sample has the same
    weight. The inputs are not modified.

    Examples
    --------
    >>> import pandas as pd
    >>> data = pd.DataFrame(
    ...     {
    ...         "Timestamp": pd.date_range("2026-01-01 12:00", periods=3, freq="s"),
    ...         "Resp/m": [60, 70, 80],
    ...         "°C": [37.0, 37.1, 37.2],
    ...     }
    ... )
    >>> table = compute_physiology_statistics(data)
    >>> float(table.loc[0, "mean"])
    70.0
    """
    _check_columns(data, "data", ["Timestamp", *SIGNAL_NAMES])
    if windows is None:
        windows = pd.DataFrame(
            {
                "name": ["Whole recording"],
                "measurement_start_time_obj": [data["Timestamp"].min()],
                "measurement_end_time_obj": [data["Timestamp"].max()],
            }
        )
    _check_columns(
        windows,
        "windows",
        ["name", "measurement_start_time_obj", "measurement_end_time_obj"],
    )

    rows = []
    for name, start, end in zip(
        windows["name"],
        windows["measurement_start_time_obj"],
        windows["measurement_end_time_obj"],
        strict=True,
    ):
        samples = data[data["Timestamp"].between(start, end)]
        for column, signal in SIGNAL_NAMES.items():
            values = samples[column].astype(float)
            rows.append(
                {
                    "name": name,
                    "start": start,
                    "end": end,
                    "signal": signal,
                    "n_samples": int(values.count()),
                    **values.agg(_STATISTICS).to_dict(),
                }
            )
    return pd.DataFrame(
        rows, columns=["name", "start", "end", "signal", "n_samples", *_STATISTICS]
    )


def _check_columns(table: pd.DataFrame, argument: str, columns: list[str]) -> None:
    """Raise a ValueError that names the first missing column of a table."""
    for column in columns:
        if column not in table:
            raise ValueError(
                f"compute_physiology_statistics: {argument} has no column "
                f"{column!r}; it needs {', '.join(columns)}."
            )
