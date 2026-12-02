"""Standalone HTML snapshot of a :class:`ScanView`.

The snapshot holds the browser code of the viewer, its style, Plotly.js and
the values the widget has sent to the browser, so it opens in any browser
without Python. Everything the browser does on its own keeps working: voxel
and curve-position selection, hover values, colour range, curve axes and
the display switches. Every slice of an anatomy drawn under a map and every
metabolite (:data:`SAVED_INDEX_DIMS`) are saved as well, so their sliders
and "follow map" also work. Other controls that need Python to compute a new
block (map slices, processing, overlays, masks and tools) are shown switched
off.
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

from hypermri.visualization.layout import browser_script

if TYPE_CHECKING:
    from hypermri.visualization.scan_view.widget import ScanView

__all__ = ["PLOTLY_JS_SOURCES", "SAVED_INDEX_DIMS", "snapshot_html"]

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
    return state


#: Slider dimensions whose every index is saved in a snapshot, so the slider
#: works without Python. Each index costs one render per anatomy choice and
#: adds the plane of the map to the page.
SAVED_INDEX_DIMS = ("metabolite_idx",)


def _restore(view: ScanView, saved: Any) -> None:
    """Put the display state *saved* back and render the view again."""
    for field in dataclasses.fields(saved):
        setattr(view.state, field.name, copy.deepcopy(getattr(saved, field.name)))
    view._render()
    view._controls = view._current_controls()


def _saved_choices(view: ScanView, shown: dict[str, Any]) -> dict[str, Any] | None:
    """Return the traits of every slider choice the snapshot can show.

    The choices are the anatomy slice under the map (each slice and "follow
    map") and every index of the dimensions in :data:`SAVED_INDEX_DIMS`
    that has a slider, in all combinations. For each combination the view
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
        mapped to its value as a position in ``values``. Equal values are
        stored once, so a map plane shared by several anatomy slices and an
        anatomy plane shared by several metabolites cost no extra space.
        None when there is nothing to choose.
    """
    anatomy_choices: list[int | None] = []
    if view._anatomy_data() is not None and view._outline is None:
        _, count = view._anatomy_slice_axis()
        if count > 1:
            anatomy_choices = [None, *range(count)]
    sizes = view._view.get("other_dims", {})
    dims = [dim for dim in SAVED_INDEX_DIMS if sizes.get(dim, 1) > 1]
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
    for choice, state in rendered:
        traits = {}
        for name in changed:
            text = json.dumps(state[name], sort_keys=True, allow_nan=False)
            if text not in positions:
                positions[text] = len(values)
                values.append(state[name])
            traits[name] = positions[text]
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
        name are saved. With an anatomy under the map or several
        metabolites, the view is rendered once per combination of anatomy
        slice and metabolite and then shows what it showed before.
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
        each further metabolite one map plane per map slice the anatomy
        slider reaches.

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
