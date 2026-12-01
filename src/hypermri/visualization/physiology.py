"""Notebook view of breathing rate and temperature during a study.

:func:`plot_physiology` shows data loaded from PC-SAM text exports, marks the
scans and lists statistics. :func:`draw_physiology` draws the same figure
without widgets. Statistics are calculated by
:func:`hypermri.analysis.physiology.compute_physiology_statistics`. Importing
this module loads neither matplotlib nor the notebook packages.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from hypermri._optional import _import_optional
from hypermri.analysis.physiology import SIGNAL_NAMES, compute_physiology_statistics
from hypermri.utils.io.loaders import RESPIRATION_COLUMN, TEMPERATURE_COLUMN

if TYPE_CHECKING:
    from matplotlib.figure import Figure

_DISPLAYED_SIGNALS = {
    "Both": [RESPIRATION_COLUMN, TEMPERATURE_COLUMN],
    "Breathing": [RESPIRATION_COLUMN],
    "Temperature": [TEMPERATURE_COLUMN],
}
_SIGNAL_COLORS = {RESPIRATION_COLUMN: "#2a78d6", TEMPERATURE_COLUMN: "#eb6834"}
_NUCLEUS_COLORS = {"1H": "#898781", "13C": "#1baf7a"}
_OTHER_NUCLEUS_COLOR = "#4a3aa7"

_SURFACE = "#fcfcfb"
_TEXT = "#0b0b0b"
_SECONDARY_TEXT = "#52514e"
_GRID = "#e1e0d9"

_FIGURE_SIZE_INCHES = (10.5, 6.2)
_LABEL_FONT_SIZE = 8
# Distance between two scan names, as a fraction of the axis width.
_LABEL_SPACING = 0.022
# Longer names would leave the figure; the statistics show them in full.
_MAX_LABEL_LENGTH = 32
# The line is interrupted when samples are missing for longer than this.
_MAX_GAP = pd.Timedelta(seconds=10)

_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
_SCAN_COLUMNS = [
    "name",
    "nucleus",
    "measurement_start_time_obj",
    "measurement_end_time_obj",
]


def plot_physiology(
    data: pd.DataFrame,
    *,
    scan_times: pd.DataFrame | None = None,
    save_folder: str | Path = ".",
    save_name: str = "physiology",
) -> PhysiologyView:
    """
    Show breathing rate and temperature with scans and statistics.

    For a study, :meth:`hypermri.Study.plot_physiology` loads the data and
    passes it to this function.

    Parameters
    ----------
    data : pandas.DataFrame
        Samples with the columns ``Timestamp`` (naive local time), ``Resp/m``
        (breaths per minute) and ``°C``, as returned by
        :func:`hypermri.utils.io.loaders.load_physiology`.
    scan_times : pandas.DataFrame, optional
        Scans to mark, as returned by
        :func:`hypermri.utils.io.loaders.load_scan_timing`. None (default)
        or an empty table shows the data without scans.
    save_folder : str or pathlib.Path, optional
        Initial folder of the export. Default is the working directory.
    save_name : str, optional
        Initial base name of the exported files. Default is
        ``"physiology"``.

    Returns
    -------
    PhysiologyView
        The view, which Jupyter shows as the last expression of a cell.

    Raises
    ------
    ValueError
        If ``data`` is empty or a table lacks a required column.
    ImportError
        If ipywidgets, ipympl or matplotlib is missing.

    Notes
    -----
    The inputs are not modified. Nothing is saved until a save button is
    clicked.

    Examples
    --------
    >>> from hypermri.utils.io.loaders import load_physiology
    >>> view = plot_physiology(load_physiology("Trend1.txt"))  # doctest: +SKIP
    >>> view.statistics  # doctest: +SKIP
    """
    return PhysiologyView(
        data,
        scan_times=scan_times,
        save_folder=save_folder,
        save_name=save_name,
    )


def draw_physiology(
    figure: Figure,
    data: pd.DataFrame,
    *,
    scan_times: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    signals: list[str],
    y_limits: dict[str, tuple[float, float] | None] | None = None,
) -> list:
    """
    Draw one panel per signal and the scans into a matplotlib figure.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure to draw into. Its earlier content is removed.
    data : pandas.DataFrame
        Samples with ``Timestamp`` and the columns in ``signals``.
    scan_times : pandas.DataFrame
        Scans to mark, with the columns of
        :func:`hypermri.utils.io.loaders.load_scan_timing`. Scans outside
        the time range are not drawn. May be empty.
    start, end : pandas.Timestamp
        Shown time range in naive local time.
    signals : list of str
        ``"Resp/m"`` (breaths per minute), ``"°C"`` or both, from top to
        bottom. The panels share the time axis.
    y_limits : dict, optional
        Lower and upper y limit of a signal, in its unit. Without an entry,
        or with None, the limits follow the shown samples.

    Returns
    -------
    list of matplotlib.axes.Axes
        The signal panels in the order of ``signals``.

    Notes
    -----
    Lines are interrupted where samples are missing for more than 10 s. Scan
    names are moved sideways so that they do not overlap, and cut after 32
    characters; a thin line connects
    each name with the middle of the shown part of its scan. Bands are grey
    for 1H, green for 13C and violet for other nuclei. With more scans than
    fit next to each other, the names move closer together.

    Examples
    --------
    >>> from matplotlib.figure import Figure
    >>> axes = draw_physiology(  # doctest: +SKIP
    ...     Figure(), data, scan_times=scans, start=start, end=end, signals=["°C"]
    ... )
    """
    dates = _import_optional("matplotlib.dates")
    y_limits = y_limits or {}
    scans = scan_times[_overlaps(scan_times, start, end)]

    figure.clear()
    figure.set_facecolor(_SURFACE)
    # No space between names and panels, so that the thin lines meet the bands.
    label_grid, panel_grid = figure.add_gridspec(
        2,
        1,
        height_ratios=[0.9 if len(scans) else 0.02, 2.0],
        left=0.07,
        right=0.87,
        top=0.97,
        bottom=0.11,
        hspace=0,
    )
    label_axis = figure.add_subplot(label_grid)
    signal_grid = panel_grid.subgridspec(len(signals), 1, hspace=0.12)
    panels = []
    for row, signal in enumerate(signals):
        panel = figure.add_subplot(
            signal_grid[row], sharex=panels[0] if panels else None
        )
        _draw_signal(panel, data, signal, start, end, y_limits.get(signal))
        panels.append(panel)

    for panel in panels[:-1]:
        panel.tick_params(axis="x", labelbottom=False)
    locator = dates.AutoDateLocator()
    panels[-1].xaxis.set_major_locator(locator)
    panels[-1].xaxis.set_major_formatter(
        dates.DateFormatter(
            "%H:%M" if end - start > pd.Timedelta(minutes=8) else "%H:%M:%S"
        )
    )
    panels[0].set_xlim(start, end)
    panels[-1].set_xlabel(f"Time on {start:%Y-%m-%d}", color=_SECONDARY_TEXT)

    _draw_scans(figure, label_axis, panels, scans, start, end)
    return panels


def _overlaps(
    scan_times: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> pd.Series:
    """Return for each scan whether it lies at least partly in the range."""
    return (scan_times["measurement_end_time_obj"] >= start) & (
        scan_times["measurement_start_time_obj"] <= end
    )


def _draw_signal(panel, data, signal, start, end, y_limits) -> None:
    """Draw one signal and format its axes."""
    shown = data[data["Timestamp"].between(start, end)]
    times, values = _interrupt_at_gaps(shown["Timestamp"], shown[signal])
    panel.plot(times, values, color=_SIGNAL_COLORS[signal], linewidth=1.2, zorder=3)
    if y_limits is not None:
        panel.set_ylim(y_limits)
    if not shown[signal].notna().any():
        panel.text(
            0.5,
            0.5,
            "No samples in this time range",
            transform=panel.transAxes,
            ha="center",
            va="center",
            color=_SECONDARY_TEXT,
        )
    panel.set_ylabel(SIGNAL_NAMES[signal], color=_TEXT)
    panel.set_facecolor(_SURFACE)
    panel.grid(axis="y", color=_GRID, linewidth=0.8)
    panel.set_axisbelow(True)
    panel.tick_params(colors=_SECONDARY_TEXT, labelsize=9, length=3)
    panel.spines[["top", "right"]].set_visible(False)
    panel.spines[["left", "bottom"]].set_color("#c3c2b7")


def _interrupt_at_gaps(
    times: pd.Series, values: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    """Insert a NaN value after each sample that is followed by a long gap.

    ``times`` is ascending. Both results contain all input samples.
    """
    before_gap = np.flatnonzero(times.diff().to_numpy()[1:] > _MAX_GAP)
    time_values = times.to_numpy()
    return (
        np.insert(time_values, before_gap + 1, time_values[before_gap]),
        np.insert(values.to_numpy(dtype=float), before_gap + 1, np.nan),
    )


def _nucleus_label(nucleus: str) -> str:
    """Return the nucleus without ParaVision's brackets, ``"13C"`` for ``"<13C>"``."""
    return str(nucleus).strip("<>")


def _draw_scans(figure, label_axis, panels, scans, start, end) -> None:
    """Draw scan bands, their names above the panels, and the nucleus legend."""
    patches = _import_optional("matplotlib.patches")
    label_axis.set_axis_off()
    label_axis.set(xlim=(0, 1), ylim=(0, 1))
    if scans.empty:
        return

    scans = scans.sort_values("measurement_start_time_obj", kind="stable")
    band_starts = scans["measurement_start_time_obj"].clip(lower=start)
    band_ends = scans["measurement_end_time_obj"].clip(upper=end)
    centers = ((band_starts + (band_ends - band_starts) / 2) - start) / (end - start)
    label_positions = _spread_positions(centers.to_numpy(), _LABEL_SPACING)

    nuclei = [_nucleus_label(nucleus) for nucleus in scans["nucleus"]]
    for name, nucleus, band_start, band_end, center, label_position in zip(
        scans["name"],
        nuclei,
        band_starts,
        band_ends,
        centers,
        label_positions,
        strict=True,
    ):
        color = _NUCLEUS_COLORS.get(nucleus, _OTHER_NUCLEUS_COLOR)
        if len(name) > _MAX_LABEL_LENGTH:
            name = name[: _MAX_LABEL_LENGTH - 1] + "…"
        for panel in panels:
            panel.axvspan(band_start, band_end, color=color, alpha=0.2, linewidth=0)
            # Short scans would be invisible as a band alone.
            panel.axvline(band_start, color=color, linewidth=0.8, alpha=0.6)
        label_axis.plot(
            [center, center, label_position],
            [0, 0.05, 0.13],
            color=color,
            linewidth=0.8,
            clip_on=False,
        )
        # ``parse_math=False``: a "$" in a scan name is not a formula.
        label_axis.text(
            label_position,
            0.15,
            name,
            rotation=45,
            rotation_mode="anchor",
            ha="left",
            va="center",
            fontsize=_LABEL_FONT_SIZE,
            color=_TEXT,
            parse_math=False,
        )

    # One entry per color: every other nucleus shares the same one.
    legend = {}
    for nucleus in dict.fromkeys(nuclei):
        color = _NUCLEUS_COLORS.get(nucleus, _OTHER_NUCLEUS_COLOR)
        legend.setdefault(color, []).append(nucleus)
    figure.legend(
        handles=[
            patches.Patch(color=color, alpha=0.35, label=f"{', '.join(names)} scan")
            for color, names in legend.items()
        ],
        loc="lower right",
        bbox_to_anchor=(0.87, 0.0),
        ncols=len(legend),
        frameon=False,
        fontsize=9,
        labelcolor=_SECONDARY_TEXT,
    )


def _spread_positions(positions: np.ndarray, spacing: float) -> np.ndarray:
    """Move ascending positions in 0 to 1 apart to at least ``spacing``.

    Neighbours that are too close form a group, which is centred on the mean
    of its wanted positions. When all positions cannot keep ``spacing``
    between 0 and 1, they are evenly distributed.
    """
    count = len(positions)
    if count < 2:
        return np.asarray(positions, dtype=float)
    spacing = min(spacing, 1 / (count - 1))
    offsets = spacing * np.arange(count)
    # Without the offsets, "at least spacing apart" means "not decreasing".
    groups: list[list[float]] = []
    for value in positions - offsets:
        groups.append([value])
        while len(groups) > 1 and np.mean(groups[-2]) > np.mean(groups[-1]):
            last = groups.pop()
            groups[-1].extend(last)
    starts = np.concatenate([np.full(len(group), np.mean(group)) for group in groups])
    return np.clip(starts, 0, 1 - offsets[-1]) + offsets


def _prepare_scan_times(scan_times: pd.DataFrame | None) -> pd.DataFrame:
    """Return the scans with a fresh row index, or an empty table for None."""
    if scan_times is None:
        scan_times = pd.DataFrame(columns=_SCAN_COLUMNS)
    for column in _SCAN_COLUMNS:
        if column not in scan_times:
            raise ValueError(
                f"plot_physiology: scan_times has no column {column!r}; pass "
                "the table returned by load_scan_timing."
            )
    return (
        scan_times[_SCAN_COLUMNS]
        .astype(
            {
                "measurement_start_time_obj": "datetime64[ns]",
                "measurement_end_time_obj": "datetime64[ns]",
            }
        )
        .reset_index(drop=True)
    )


class PhysiologyView:
    """
    Notebook view of breathing rate and temperature.

    Created by :func:`plot_physiology` or
    :meth:`hypermri.Study.plot_physiology`. Both signals are shown at first.
    The time range starts at the first and ends with the last scan; without
    scans, or when no sample lies between them, it covers the whole
    recording. It can be typed in or dragged with the mouse on the plot.

    Parameters
    ----------
    data : pandas.DataFrame
        See :func:`plot_physiology`.
    scan_times : pandas.DataFrame, optional
        See :func:`plot_physiology`.
    save_folder : str or pathlib.Path, optional
        See :func:`plot_physiology`.
    save_name : str, optional
        See :func:`plot_physiology`.

    Attributes
    ----------
    statistics : pandas.DataFrame
        Statistics of the shown time range and of each selected scan in it,
        as returned by
        :func:`~hypermri.analysis.physiology.compute_physiology_statistics`.
        A scan that is only partly shown is still evaluated over its whole
        duration. The table is replaced after every change of the range or
        the selection.
    figure : matplotlib.figure.Figure
        The figure of the view. Every change draws into the same figure.
    widget : ipywidgets.VBox
        Plot, controls and statistics table.

    Raises
    ------
    ValueError
        If ``data`` is empty or a table lacks a required column.
    ImportError
        If ipywidgets, ipympl or matplotlib is missing.

    Notes
    -----
    An invalid time range is named below the controls; the plot and the
    statistics then keep the last valid range. The inputs are not modified.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        *,
        scan_times: pd.DataFrame | None = None,
        save_folder: str | Path = ".",
        save_name: str = "physiology",
    ):
        for column in ("Timestamp", *SIGNAL_NAMES):
            if column not in data:
                raise ValueError(
                    f"plot_physiology: data has no column {column!r}; pass "
                    "the table returned by load_physiology."
                )
        self._data = data.dropna(subset=["Timestamp"]).sort_values("Timestamp")
        if self._data.empty:
            raise ValueError("plot_physiology: data has no samples.")
        self._scans = _prepare_scan_times(scan_times)
        self._default_range = self._find_default_range()
        self._start, self._end = self._default_range
        self.statistics = pd.DataFrame()
        self._create_figure()
        self._create_controls(save_folder, save_name)
        self._update()

    def _ipython_display_(self) -> None:
        """Show the view in the notebook."""
        _import_optional("IPython.display").display(self.widget)

    def _find_default_range(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Return first scan start to last scan end, or the whole recording."""
        times = self._data["Timestamp"]
        if not self._scans.empty:
            # The text fields show whole seconds, so the limits use them too.
            start = self._scans["measurement_start_time_obj"].min().floor("s")
            end = self._scans["measurement_end_time_obj"].max().ceil("s")
            if start < end and times.between(start, end).any():
                return start, end
        start, end = times.min().floor("s"), times.max().ceil("s")
        return start, max(end, start + pd.Timedelta(seconds=1))

    def _create_figure(self) -> None:
        """Create the figure and its notebook canvas.

        The canvas is created without pyplot. The view therefore works with
        every ``%matplotlib`` setting and opens no second figure.
        """
        ipympl = _import_optional("ipympl.backend_nbagg")
        figure_module = _import_optional("matplotlib.figure")
        self.figure = figure_module.Figure(figsize=_FIGURE_SIZE_INCHES, dpi=100)
        self._canvas = ipympl.Canvas(self.figure)
        self._manager = ipympl.FigureManager(self._canvas, 0)
        self._canvas.header_visible = False
        self._canvas.footer_visible = False
        self._canvas.toolbar_visible = False
        self._canvas.resizable = False

    def _create_controls(self, save_folder: str | Path, save_name: str) -> None:
        """Create the controls and arrange them around the plot."""
        widgets = _import_optional("ipywidgets")
        self._widgets = widgets
        field = {"description_width": "80px"}

        self._display_mode = widgets.ToggleButtons(
            options=list(_DISPLAYED_SIGNALS),
            value="Both",
            style={"button_width": "100px"},
        )
        self._start_field = widgets.Text(
            description="From",
            continuous_update=False,
            style={"description_width": "40px"},
            layout={"width": "210px"},
        )
        self._end_field = widgets.Text(
            description="to",
            continuous_update=False,
            style={"description_width": "20px"},
            layout={"width": "190px"},
        )
        self._reset_button = widgets.Button(
            description="Reset range",
            tooltip="Show the first to the last scan again",
            layout={"width": "110px"},
        )
        self._message = widgets.HTML()

        nuclei = sorted({_nucleus_label(value) for value in self._scans["nucleus"]})
        self._nucleus = widgets.Dropdown(
            options=["All nuclei", *nuclei], layout={"width": "250px"}
        )
        self._scan_list = widgets.SelectMultiple(layout={"width": "250px", "flex": "1"})
        self._fill_scan_list()
        scan_panel = widgets.VBox(
            [
                widgets.HTML("<b>Scans</b>"),
                self._nucleus,
                self._scan_list,
                widgets.HTML("<small>Ctrl/Cmd or Shift selects several</small>"),
            ],
            layout={"margin": "0 0 0 12px", "height": "600px"},
        )
        if self._scans.empty:
            scan_panel.layout.display = "none"

        self._statistics_table = widgets.HTML(layout={"overflow": "auto"})

        self._automatic_limits = {}
        self._limit_fields = {}
        self._limits_message = widgets.HTML()
        limit_rows = []
        for signal, label in SIGNAL_NAMES.items():
            automatic = widgets.Checkbox(
                value=True, description="automatic", indent=False
            )
            lower, upper = self._suggest_y_limits(signal)
            limits = [
                widgets.FloatText(
                    value=value,
                    description=text,
                    disabled=True,
                    style={"description_width": "30px"},
                    layout={"width": "130px"},
                )
                for text, value in (("min", lower), ("max", upper))
            ]
            self._automatic_limits[signal] = automatic
            self._limit_fields[signal] = limits
            name = widgets.HTML(label, layout={"width": "170px"})
            limit_rows.append(widgets.HBox([name, *limits, automatic]))

        self._export_mode = widgets.ToggleButtons(
            options=["Shown range", "Selected scans"],
            description="Samples",
            style={"description_width": "80px", "button_width": "130px"},
        )
        self._folder_field = widgets.Text(
            value=str(save_folder),
            description="Folder",
            style=field,
            layout={"width": "500px"},
        )
        self._name_field = widgets.Text(
            value=save_name,
            description="File name",
            style=field,
            layout={"width": "300px"},
        )
        self._export_button = widgets.Button(
            description="Export data",
            tooltip="Save the samples and the statistics as CSV files",
            button_style="success",
        )
        self._save_plot_button = widgets.Button(
            description="Save plot",
            tooltip="Save the plot as a PNG file",
            button_style="info",
        )
        self._export_message = widgets.HTML()
        export_panel = widgets.VBox(
            [
                self._export_mode,
                self._folder_field,
                self._name_field,
                widgets.HBox([self._export_button, self._save_plot_button]),
                self._export_message,
            ]
        )
        details = widgets.Accordion(
            children=[
                export_panel,
                widgets.VBox([*limit_rows, self._limits_message]),
            ],
            selected_index=None,
        )
        details.set_title(0, "Export")
        details.set_title(1, "Axis limits")

        top_row = widgets.HBox(
            [
                self._display_mode,
                self._start_field,
                self._end_field,
                self._reset_button,
            ],
            layout={"flex_flow": "row wrap", "align_items": "center"},
        )
        self.widget = widgets.VBox(
            [
                top_row,
                self._message,
                widgets.HBox([self._canvas, scan_panel]),
                self._statistics_table,
                details,
            ]
        )
        self._show_range_in_fields()
        self._connect_controls()

    def _connect_controls(self) -> None:
        """Update the view when a control changes."""
        self._display_mode.observe(self._update, names="value")
        self._start_field.observe(self._read_range, names="value")
        self._end_field.observe(self._read_range, names="value")
        self._reset_button.on_click(lambda _: self._set_range(*self._default_range))
        self._nucleus.observe(self._fill_scan_list, names="value")
        self._scan_list.observe(self._update, names="value")
        for signal, automatic in self._automatic_limits.items():
            automatic.observe(self._update, names="value")
            for field in self._limit_fields[signal]:
                field.observe(self._update, names="value")
        self._export_button.on_click(self._export_data)
        self._save_plot_button.on_click(self._save_plot)

    def _suggest_y_limits(self, signal: str) -> tuple[float, float]:
        """Return rounded limits around all samples of a signal."""
        values = self._data[signal].dropna()
        if values.empty:
            return 0.0, 1.0
        return float(np.floor(values.min())), float(np.ceil(values.max())) + 1.0

    def _fill_scan_list(self, _change=None) -> None:
        """List the scans of the chosen nucleus and select all of them.

        The values are row numbers of the scan table, because two scans can
        have the same name.
        """
        options = [
            (name, row)
            for row, (name, nucleus) in enumerate(
                zip(self._scans["name"], self._scans["nucleus"], strict=True)
            )
            if self._nucleus.value in ("All nuclei", _nucleus_label(nucleus))
        ]
        self._scan_list.options = options
        self._scan_list.value = tuple(row for _, row in options)

    def _selected_scans(self) -> pd.DataFrame:
        """Return the selected scans that lie at least partly in the range."""
        selected = self._scans.loc[list(self._scan_list.value)]
        return selected[_overlaps(selected, self._start, self._end)]

    def _show_range_in_fields(self) -> None:
        """Write the time range into its text fields."""
        self._start_field.value = self._start.strftime(_TIME_FORMAT)
        self._end_field.value = self._end.strftime(_TIME_FORMAT)

    def _read_range(self, _change=None) -> None:
        """Take over the typed time range, or explain why it is invalid."""
        try:
            start = pd.to_datetime(self._start_field.value, format=_TIME_FORMAT)
            end = pd.to_datetime(self._end_field.value, format=_TIME_FORMAT)
        except ValueError:
            self._message.value = "⚠ Enter both times as YYYY-MM-DD HH:MM:SS."
            return
        # An empty field gives NaT, which is never smaller than another time.
        if not start < end:
            self._message.value = "⚠ The start must be before the end."
            return
        self._message.value = ""
        if (start, end) != (self._start, self._end):
            self._start, self._end = start, end
            self._update()

    def _set_range(self, start: pd.Timestamp, end: pd.Timestamp) -> None:
        """Show another time range and write it into the text fields."""
        self._start, self._end = start, end
        self._message.value = ""
        # Writing the first field would otherwise read it with the old second.
        for field in (self._start_field, self._end_field):
            field.unobserve(self._read_range, names="value")
        self._show_range_in_fields()
        for field in (self._start_field, self._end_field):
            field.observe(self._read_range, names="value")
        self._update()

    def _on_drag(self, first: float, last: float) -> None:
        """Show the dragged time range, given as matplotlib date numbers."""
        dates = _import_optional("matplotlib.dates")
        start, end = (
            pd.Timestamp(dates.num2date(value)).tz_localize(None).round("s")
            for value in (first, last)
        )
        if end > start:
            self._set_range(start, end)

    def _update(self, _change=None) -> None:
        """Redraw the figure and recalculate the statistics."""
        self._limits_message.value = ""
        scans = self._selected_scans()
        y_limits = {}
        for signal, automatic in self._automatic_limits.items():
            lower, upper = (field.value for field in self._limit_fields[signal])
            for field in self._limit_fields[signal]:
                field.disabled = automatic.value
            y_limits[signal] = None
            if not automatic.value:
                if lower < upper:
                    y_limits[signal] = (lower, upper)
                else:
                    self._limits_message.value = (
                        f"⚠ {SIGNAL_NAMES[signal]}: the minimum must be below "
                        "the maximum. The limits are set automatically."
                    )

        panels = draw_physiology(
            self.figure,
            self._data,
            scan_times=scans,
            start=self._start,
            end=self._end,
            signals=_DISPLAYED_SIGNALS[self._display_mode.value],
            y_limits=y_limits,
        )
        selector = _import_optional("matplotlib.widgets").SpanSelector
        # Keep a reference: matplotlib drops selectors nobody refers to.
        self._span_selectors = [
            selector(
                panel,
                self._on_drag,
                "horizontal",
                useblit=True,
                props={"facecolor": _SIGNAL_COLORS[RESPIRATION_COLUMN], "alpha": 0.2},
            )
            for panel in panels
        ]
        self._canvas.draw_idle()

        shown_range = pd.DataFrame(
            {
                "name": ["Shown range"],
                "measurement_start_time_obj": [self._start],
                "measurement_end_time_obj": [self._end],
            }
        )
        windows = pd.concat([shown_range, scans[shown_range.columns]])
        self.statistics = compute_physiology_statistics(self._data, windows=windows)
        self._statistics_table.value = _statistics_html(
            self.statistics, self._count_zero_breathing()
        )

    def _count_zero_breathing(self) -> int:
        """Return how many shown samples have a breathing rate of 0."""
        shown = self._data["Timestamp"].between(self._start, self._end)
        return int((self._data.loc[shown, RESPIRATION_COLUMN] == 0).sum())

    def _samples_to_export(self) -> pd.DataFrame:
        """Return the chosen samples with the name of their scan.

        In the shown range, ``scan_name`` is ``"no_scan"`` outside the
        selected scans. A sample in two scans has the name of the later one.
        For selected scans, it is listed once for each of them.
        """
        scans = self._selected_scans()
        windows = list(
            zip(
                scans["name"],
                scans["measurement_start_time_obj"],
                scans["measurement_end_time_obj"],
                strict=True,
            )
        )
        times = self._data["Timestamp"]
        if self._export_mode.value == "Selected scans":
            parts = [
                self._data[times.between(start, end)].assign(scan_name=name)
                for name, start, end in windows
            ]
            return pd.concat(parts) if parts else self._data.head(0)
        samples = self._data[times.between(self._start, self._end)].assign(
            scan_name="no_scan"
        )
        for name, start, end in windows:
            samples.loc[samples["Timestamp"].between(start, end), "scan_name"] = name
        return samples

    def _output_path(self, ending: str) -> Path:
        """Return the path of a file to save and create its folder."""
        folder = self._folder_field.value.strip()
        name = self._name_field.value.strip()
        if not folder or not name:
            raise ValueError("enter a folder and a file name")
        path = Path(folder).expanduser() / f"{name}_{ending}"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _export_data(self, _button=None) -> None:
        """Save the chosen samples and the shown statistics as CSV files."""
        samples = self._samples_to_export()
        if samples.empty:
            self._export_message.value = "⚠ Nothing exported: no samples selected."
            return
        try:
            data_path = self._output_path("physiological.csv")
            samples.to_csv(data_path, index=False)
            statistics_path = self._output_path("statistics.csv")
            self.statistics.to_csv(statistics_path, index=False)
        except (OSError, ValueError) as error:
            self._export_message.value = f"⚠ Not exported: {escape(str(error))}"
            return
        self._export_message.value = (
            f"Saved {escape(str(data_path))}<br>and {escape(str(statistics_path))}"
        )

    def _save_plot(self, _button=None) -> None:
        """Save the figure as a PNG file."""
        try:
            path = self._output_path("plot.png")
            self.figure.savefig(path, dpi=200)
        except (OSError, ValueError) as error:
            self._export_message.value = f"⚠ Not saved: {escape(str(error))}"
            return
        self._export_message.value = f"Saved {escape(str(path))}"


def _statistics_html(statistics: pd.DataFrame, n_zero_breathing: int) -> str:
    """Return the statistics as an HTML table with one row per time window.

    ``statistics`` holds two rows per window, see
    :func:`~hypermri.analysis.physiology.compute_physiology_statistics`.
    """
    names = ["min", "max", "mean", "median", "std"]
    cell = "padding:3px 10px;text-align:right"
    first_cell = "padding:3px 10px;text-align:left;white-space:nowrap"
    group_line = ";border-left:1px solid #c3c2b7"

    header = f'<th style="{first_cell}" rowspan="2">Time window</th>'
    subheader = ""
    for signal in SIGNAL_NAMES.values():
        header += (
            f'<th colspan="{len(names)}" style="padding:3px 10px;'
            f'text-align:center{group_line}">{signal}</th>'
        )
        for position, name in enumerate(names):
            line = group_line if position == 0 else ""
            subheader += f'<th style="{cell};font-weight:normal{line}">{name}</th>'

    body = ""
    n_signals = len(SIGNAL_NAMES)
    for first_row in range(0, len(statistics), n_signals):
        window = statistics.iloc[first_row : first_row + n_signals]
        title = escape(str(window["name"].iloc[0]))
        if first_row == 0:
            title = f"<b>{title}</b>"
        times = f"{window['start'].iloc[0]:%H:%M:%S}–{window['end'].iloc[0]:%H:%M:%S}"
        body += (
            f'<tr style="border-top:1px solid #e1e0d9"><td style="{first_cell}">'
            f'{title} <span style="opacity:0.65">{times}</span></td>'
        )
        for _, row in window.iterrows():
            for position, name in enumerate(names):
                line = group_line if position == 0 else ""
                value = "–" if pd.isna(row[name]) else f"{row[name]:.1f}"
                body += f'<td style="{cell}{line}">{value}</td>'
        body += "</tr>"

    note = ""
    if n_zero_breathing:
        note = (
            f'<div style="padding:4px 10px">ⓘ {n_zero_breathing} samples in '
            "the shown range have a breathing rate of 0. They are included: "
            "0 can be a pause in breathing or a missing sensor signal.</div>"
        )
    return (
        '<table style="border-collapse:collapse;line-height:1.4;'
        'font-variant-numeric:tabular-nums">'
        f"<thead><tr>{header}</tr><tr>{subheader}</tr></thead>"
        f"<tbody>{body}</tbody></table>{note}"
    )
