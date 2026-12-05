"""Standalone HTML snapshot of a :class:`ScanView`.

The snapshot holds the browser code of the viewer, its style, Plotly.js and
the values the widget has sent to the browser, so it opens in any browser
without Python. Everything the browser does on its own keeps working: voxel
and curve-position selection, hover values, colour range, curve axes and
the display switches. The time course follows the chosen spectral point or
range while its curves are small (:data:`SNAPSHOT_TIME_CURVES_BYTES`). Every
slice of an anatomy drawn under a map, every
metabolite and, while the page stays small, every run and repetition
(:data:`SAVED_INDEX_DIMS`) are saved as well, so their sliders and "follow
map" also work. Other controls that need Python to compute a new block (map
slices, processing, overlays, masks and tools) are shown switched off.
"""

from __future__ import annotations

import base64
import copy
import dataclasses
import html
import itertools
import json
from importlib.resources import files as resource_files
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from hypermri.visualization.layout import browser_script

if TYPE_CHECKING:
    from hypermri.visualization.scan_view.widget import ScanView

__all__ = [
    "PLOTLY_JS_SOURCES",
    "SAVED_CHOICES_BUDGET_BYTES",
    "SAVED_CHOICES_LIMIT",
    "SAVED_INDEX_DIMS",
    "SNAPSHOT_TIME_CURVES_BYTES",
    "snapshot_html",
]

#: Where a snapshot takes Plotly.js from: ``"inline"`` embeds the copy of the
#: installed plotly package (about 4.6 MB, works offline), ``"cdn"`` loads
#: the same version from the jsDelivr CDN (small file, needs the web).
PLOTLY_JS_SOURCES = ("inline", "cdn")

# Traits of every ipywidget; they describe the widget, not the scan.
_WIDGET_TRAITS = frozenset(
    {
        "_dom_classes",
        "_model_module",
        "_model_module_version",
        "_model_name",
        "_view_count",
        "_view_module",
        "_view_module_version",
        "_view_name",
        "_esm",
        "_css",
        "_anywidget_id",
        "layout",
        "tabbable",
        "tooltip",
    }
)


def _plotly_js_text() -> str:
    """Return the Plotly.js bundle of the installed plotly package."""
    path = resource_files("plotly").joinpath("package_data", "plotly.min.js")
    return path.read_text(encoding="utf-8")


def _json_value(value: Any) -> Any:
    """Return a trait value as JSON, with binary buffers as base64 text."""
    if isinstance(value, bytes | bytearray | memoryview):
        return {"base64": base64.b64encode(bytes(value)).decode("ascii")}
    return value


def _snapshot_state(view: ScanView) -> dict[str, Any]:
    """Return the synchronised traits of *view* as the snapshot shows them."""
    state = {
        name: _json_value(getattr(view, name))
        for name in view.trait_names(sync=True)
        if name not in _WIDGET_TRAITS
    }
    # Tools need Python for every action; the snapshot leaves them out.
    state["_layout"] = {**state["_layout"], "tools": [], "snapshot": True}
    state["tool"] = ""
    time_curves = _snapshot_time_curves(view)
    if time_curves is not None:
        state["_time_curves"] = _json_value(time_curves)
    return state


def _snapshot_time_curves(view: ScanView) -> bytes | None:
    """Return the curves behind the time course, or None if not saved.

    With them the browser computes the time course of any spectral point or
    range, as :func:`~hypermri.visualization.render_data.curve_range_mean`
    does in Python, so it follows a click in the spectrum without Python.
    They are float32 in C order, shape (rows, columns, curve, time). They
    are left out above :data:`SNAPSHOT_TIME_CURVES_BYTES` and while the
    time course shows a mask mean, whose coverage only Python has.
    """
    curves = view._time_curves
    if curves is None or view._time_mask is not None:
        return None
    block = np.ascontiguousarray(curves, dtype=np.float32)
    if block.nbytes > SNAPSHOT_TIME_CURVES_BYTES:
        return None
    return block.tobytes()


#: Slider dimensions whose every index can be saved in a snapshot, so the
#: slider works without Python, in the order they are taken. Each index
#: costs one render per combination of the dimensions before it and the
#: anatomy choices. ``metabolite_idx`` is always saved; each further
#: dimension only while :data:`SAVED_CHOICES_LIMIT` and
#: :data:`SAVED_CHOICES_BUDGET_BYTES` hold.
SAVED_INDEX_DIMS = ("metabolite_idx", "run_idx", "repetition_idx")

#: Largest number of renders (slider combinations) a snapshot saves when it
#: adds a dimension after ``metabolite_idx``.
SAVED_CHOICES_LIMIT = 1000

#: Estimated size, in bytes, up to which a snapshot adds a dimension after
#: ``metabolite_idx``: the number of combinations times the size of the
#: shown block and fit curves. It keeps the repetitions of a spectrum
#: (a few kB each) and leaves out those of a large image block.
SAVED_CHOICES_BUDGET_BYTES = 16_000_000

#: Largest size, in bytes, of the curves behind the time course that a
#: snapshot saves so the time course follows the chosen spectral point (a
#: few hundred kB for the repetitions of one voxel). Larger ones, such as
#: those of a whole spectroscopic image, are left out; the time course then
#: stays at the saved spectral point or range.
SNAPSHOT_TIME_CURVES_BYTES = 8_000_000

# Saved lists of at least this many floats are stored as float32 base64.
_FLOAT32_MIN_LENGTH = 64


def _restore(view: ScanView, saved: Any) -> None:
    """Put the display state *saved* back and render the view again."""
    for field in dataclasses.fields(saved):
        setattr(view.state, field.name, copy.deepcopy(getattr(saved, field.name)))
    view._render()
    view._controls = view._current_controls()


def _saved_dims(view: ScanView, shown: dict[str, Any], anatomy_count: int) -> list[str]:
    """Return the slider dimensions of :data:`SAVED_INDEX_DIMS` to save.

    ``metabolite_idx`` is taken whenever it has a slider. Each further
    dimension is taken when, with it, the number of combinations (times
    *anatomy_count*) stays within :data:`SAVED_CHOICES_LIMIT` and their
    estimated size within :data:`SAVED_CHOICES_BUDGET_BYTES`; a dimension
    that does not fit is skipped and the next one is tried.
    """
    sizes = view._view.get("other_dims", {})
    per_choice = len(bytes(view._block)) + len(
        json.dumps(_compact(shown.get("_fit_curves", {})))
    )
    dims: list[str] = []
    count = anatomy_count
    for dim in SAVED_INDEX_DIMS:
        size = sizes.get(dim, 1)
        if size < 2:
            continue
        fits = (
            count * size <= SAVED_CHOICES_LIMIT
            and count * size * per_choice <= SAVED_CHOICES_BUDGET_BYTES
        )
        if dim == "metabolite_idx" or fits:
            dims.append(dim)
            count *= size
    return dims


def _compact(value: Any) -> Any:
    """Return a saved value with long lists of floats as float32 base64.

    A list of at least ``_FLOAT32_MIN_LENGTH`` floats or ``None`` (a gap)
    becomes ``{"float32": text}``, with ``None`` as NaN; ``snapshot.js``
    turns it back into a list of numbers and ``null``. The curves of a
    saved choice so take about a quarter of their JSON text; float32 keeps
    about seven significant digits, enough for drawing.
    """
    if isinstance(value, list):
        if len(value) >= _FLOAT32_MIN_LENGTH and all(
            item is None or type(item) is float for item in value
        ):
            numbers = [float("nan") if item is None else item for item in value]
            data = np.asarray(numbers, dtype="<f4").tobytes()
            return {"float32": base64.b64encode(data).decode("ascii")}
        return [_compact(item) for item in value]
    if isinstance(value, dict) and "base64" not in value:
        return {key: _compact(item) for key, item in value.items()}
    return value


def _saved_choices(view: ScanView, shown: dict[str, Any]) -> dict[str, Any] | None:
    """Return the traits of every slider choice the snapshot can show.

    The choices are the anatomy slice under the map (each slice and "follow
    map") and every index of the dimensions :func:`_saved_dims` takes from
    :data:`SAVED_INDEX_DIMS`, in all combinations. For each combination the view
    starts from the shown state, gets the same ``_controls`` the browser
    sliders send (anatomy first, as it may move the map slice) and is
    rendered. Afterwards the display state is put back and rendered again,
    so the view shows what it showed before.

    Parameters
    ----------
    view : ScanView
        Viewer to save.
    shown : dict
        :func:`_snapshot_state` of the view as it is shown.

    Returns
    -------
    dict or None
        ``{"anatomy": bool, "dims": [...], "values": [...], "choices":
        [...]}``. ``anatomy`` tells whether the anatomy slider is saved,
        ``dims`` names the saved index dimensions. Each entry of
        ``choices`` has ``"indices"`` (dimension to index), ``"anatomy"``
        (slice index or None for "follow map", only when ``anatomy`` is
        true) and ``"traits"``: every trait that differs between choices,
        mapped to its value as a position in ``values``, or for a
        dictionary trait to one position per key. Equal values are stored
        once, so a map plane shared by several anatomy slices, an anatomy
        plane shared by several metabolites and the unchanged keys of
        ``_view`` cost no extra space. Long float lists are stored as
        float32 (:func:`_compact`).
        None when there is nothing to choose.
    """
    anatomy_choices: list[int | None] = []
    if view._anatomy_data() is not None and view._outline is None:
        _, count = view._anatomy_slice_axis()
        if count > 1:
            anatomy_choices = [None, *range(count)]
    dims = _saved_dims(view, shown, max(len(anatomy_choices), 1))
    sizes = view._view.get("other_dims", {})
    if not anatomy_choices and not dims:
        return None
    saved = copy.deepcopy(view.state)
    rendered = []
    try:
        for anatomy in anatomy_choices or [None]:
            for combination in itertools.product(*(range(sizes[d]) for d in dims)):
                _restore(view, saved)
                if anatomy_choices:
                    view.set_anatomy_slice(anatomy)
                choice: dict[str, Any] = {
                    "indices": dict(zip(dims, combination, strict=True))
                }
                if choice["indices"]:
                    controls = view._controls
                    indices = {**controls["indices"], **choice["indices"]}
                    view._controls = {**controls, "indices": indices}
                if anatomy_choices:
                    choice["anatomy"] = anatomy
                rendered.append((choice, _snapshot_state(view)))
    finally:
        _restore(view, saved)
    changed = sorted(
        {
            name
            for _, state in rendered
            for name, value in state.items()
            if value != shown[name]
        }
    )
    values: list[Any] = []
    positions: dict[str, int] = {}

    def position(value: Any) -> int:
        text = json.dumps(value, sort_keys=True, allow_nan=False)
        if text not in positions:
            positions[text] = len(values)
            values.append(_compact(value))
        return positions[text]

    for choice, state in rendered:
        traits: dict[str, Any] = {}
        for name in changed:
            value = state[name]
            if isinstance(value, dict) and "base64" not in value:
                traits[name] = {key: position(part) for key, part in value.items()}
            else:
                traits[name] = position(value)
        choice["traits"] = traits
    return {
        "anatomy": bool(anatomy_choices),
        "dims": dims,
        "values": values,
        "choices": [choice for choice, _ in rendered],
    }


def _script_text(source: str) -> str:
    """Return JavaScript that cannot end the surrounding ``<script>`` early."""
    return source.replace("</script", "<\\/script")


def snapshot_html(
    view: ScanView, *, plotly_js: Literal["inline", "cdn"] = "inline"
) -> str:
    """Return a standalone HTML page that shows *view* without Python.

    Parameters
    ----------
    view : ScanView
        Viewer whose shown plane, selection, colour range, masks, layers and
        name are saved. With an anatomy under the map or a slider of
        :data:`SAVED_INDEX_DIMS` that is saved, the view is rendered once
        per combination of anatomy slice and slider indices and then shows
        what it showed before. Its data are not changed.
    plotly_js : {"inline", "cdn"}, optional
        Source of Plotly.js, see :data:`PLOTLY_JS_SOURCES`. Default
        ``"inline"``.

    Returns
    -------
    str
        Complete HTML document (UTF-8). Its size is dominated by Plotly.js
        when ``plotly_js="inline"`` and otherwise by the float32 block of
        the shown plane, stored as base64 text (4/3 of its size in bytes).
        An anatomy under the map adds one anatomy plane per slice, and
        each further saved slider index the changed map plane, curves and
        fit curves of every combination, kept below about
        :data:`SAVED_CHOICES_BUDGET_BYTES` for runs and repetitions.

    Raises
    ------
    ValueError
        If *plotly_js* is not one of :data:`PLOTLY_JS_SOURCES`.
    """
    if plotly_js not in PLOTLY_JS_SOURCES:
        raise ValueError(
            f"ScanView.to_html: plotly_js must be one of {PLOTLY_JS_SOURCES}, "
            f"not {plotly_js!r}."
        )
    if plotly_js == "inline":
        plotly_tag = f"<script>{_script_text(_plotly_js_text())}</script>"
    else:
        version = view._plotly_version
        plotly_tag = (
            '<script src="https://cdn.jsdelivr.net/npm/'
            f'plotly.js-dist-min@{version}/plotly.min.js"></script>'
        )
    folder = resource_files("hypermri.visualization").joinpath("browser")
    css = folder.joinpath("viewer.css").read_text(encoding="utf-8")
    start = folder.joinpath("snapshot.js").read_text(encoding="utf-8")
    shown = _snapshot_state(view)
    choices = _saved_choices(view, shown)
    if choices is not None:
        shown["_saved_choices"] = choices
    state = json.dumps(shown, allow_nan=False).replace("</", "<\\/")
    title = html.escape(view.name or "hypermri scan view")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="generator" content="hypermri ScanView.to_html">
<title>{title}</title>
<style>
:root {{ color-scheme: light; }}
body {{ margin: 16px; background: #ffffff; color: #1f2328; }}
{css}
</style>
{plotly_tag}
</head>
<body>
<div id="hypermri-view"></div>
<script id="hypermri-state" type="application/json">{state}</script>
<script type="module">
{_script_text(browser_script())}
{_script_text(start)}
</script>
</body>
</html>
"""
