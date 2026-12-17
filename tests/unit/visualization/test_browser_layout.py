"""Tests for the browser viewer layout and the joining of its browser parts."""

import json
import re
import shutil
import subprocess
from importlib.resources import files as resource_files

import numpy as np
import pytest

from hypermri.visualization.layout import (
    BELOW_PLOTS,
    BROWSER_PARTS,
    CONTROL_GROUPS,
    OPTION_SECTIONS,
    PANEL_DESCRIPTIONS,
    PANELS,
    TOOLS,
    TOP_BAR,
    browser_layout,
    browser_script,
)


def _placed(layout):
    """Control group names of a layout outside the tool menu, in page order."""
    sections = [name for _, names in layout["option_sections"] for name in names]
    return layout["top_bar"] + sections + layout["below_plots"]


def test_default_layout_lists_every_group_once():
    layout = browser_layout()

    assert layout["panels"] == list(PANELS) == ["image", "curve", "time"]
    assert sorted(_placed(layout) + layout["tools"]) == sorted(CONTROL_GROUPS)
    # Slices stay visible; the tool menu sits below the plots.
    assert layout["top_bar"] == list(TOP_BAR) == ["slices", "layers"]
    assert (
        layout["below_plots"] == list(BELOW_PLOTS) == ["panels", "tool", "parameters"]
    )
    assert (
        layout["tools"]
        == list(TOOLS)
        == [
            "masks",
            "spectral_fit",
            "quantitative_fit",
            "ideal",
            "kinetics",
            "signal_decay",
        ]
    )
    # Everything else is in titled sections of the collapsible plot options.
    titles = [title for title, _ in layout["option_sections"]]
    assert titles == [title for title, _ in OPTION_SECTIONS]
    assert dict(layout["option_sections"])["Map"] == ["colour_range", "display"]


def test_layout_accepts_other_places_and_drops_empty_sections():
    layout = browser_layout(
        panels=["curve", "image"],
        top_bar=["overlay"],
        option_sections=[("Empty", []), ("Main", ("slices", "masks"))],
        below_plots=[],
        tools=[],
    )

    assert layout == {
        "panels": ["curve", "image"],
        "top_bar": ["overlay"],
        "option_sections": [["Main", ["slices", "masks"]]],
        "below_plots": [],
        "tools": [],
    }


def test_tools_need_the_tool_menu_and_are_not_also_placed():
    with pytest.raises(ValueError, match="need the 'tool' control group"):
        browser_layout(below_plots=[], tools=["masks"])
    with pytest.raises(ValueError, match="control group .*masks.* more than once"):
        browser_layout(below_plots=["tool", "masks"], tools=["masks"])
    with pytest.raises(ValueError, match="unknown control group"):
        browser_layout(tools=["peaks"])
    # The menu may also sit in the top bar.
    layout = browser_layout(top_bar=["slices", "tool"], below_plots=[])
    assert layout["top_bar"] == ["slices", "tool"]


@pytest.mark.parametrize(
    ("panels", "top_bar", "message"),
    [
        (["image", "histogram"], TOP_BAR, "unknown panel"),
        (["image", "image"], TOP_BAR, "panel .* more than once"),
        ([], TOP_BAR, "at least one panel"),
        (PANELS, ["slices", "slices"], "control group .* more than once"),
        (PANELS, ["spectrum"], "control group .* more than once"),
        (PANELS, ["slice"], "unknown control group"),
    ],
)
def test_layout_rejects_wrong_names(panels, top_bar, message):
    with pytest.raises(ValueError, match=message):
        browser_layout(panels=panels, top_bar=top_bar)


def test_browser_script_joins_parts_in_order():
    script = browser_script()

    markers = re.findall(r"^// ---- browser/(\S+) ----$", script, flags=re.MULTILINE)
    assert markers == list(BROWSER_PARTS)
    assert script.count("export default") == 1
    assert script.rstrip().endswith("export default { render };")


def test_browser_script_builds_every_layout_name():
    """Each panel and control group of layout.py has a builder in viewer.js."""
    script = browser_script()
    builders = re.search(r"CONTROL_GROUP_BUILDERS = \{(.*?)\};", script, re.DOTALL)
    panels = re.search(r"PANEL_CLASSES = \{(.*?)\};", script, re.DOTALL)

    assert set(re.findall(r"(\w+):", builders.group(1))) == set(CONTROL_GROUPS)
    assert set(re.findall(r"(\w+):", panels.group(1))) == set(PANEL_DESCRIPTIONS)


def test_browser_parts_define_each_function_once():
    """The parts share one module scope, so a name defined twice would clash."""
    names = re.findall(
        r"^(?:function|const)\s+(\w+)", browser_script(), flags=re.MULTILINE
    )

    assert len(names) == len(set(names)), sorted(
        {name for name in names if names.count(name) > 1}
    )


def test_plots_of_views_side_by_side_share_one_baseline():
    # The panels stand in one row on its bottom, so that the maps of views
    # side by side line up (checked in the browser pane with the real
    # stylesheet at 0 and 90 degrees, 26 November 2026).
    css = (
        resource_files("hypermri.visualization")
        .joinpath("browser/viewer.css")
        .read_text(encoding="utf-8")
    )
    rule = re.search(r"\.hm-csi-plots \{(.*?)\}", css, re.S).group(1)
    assert "flex-wrap: nowrap;" in rule
    assert "align-items: flex-end;" in rule
    # A lowered map lowers the curve beside it, too.
    panels = re.search(
        r"\.hm-csi-map,\s*\.hm-csi-spectrum,\s*\.hm-csi-time \{(.*?)\}", css, re.S
    )
    assert "var(--hm-panel-height, var(--hm-plot-height))" in panels.group(1)
    # A curve keeps a share of a narrow view; the map is lowered instead.
    curves = re.findall(r"\.hm-csi-spectrum,\s*\.hm-csi-time \{(.*?)\}", css, re.S)
    assert "min-width: max(200px, 40%);" in curves[-1]


def test_map_is_sized_before_plotly_lays_it_out():
    # Plotly keeps the size of its first draw on a redraw; drawn into the box
    # of the last plane (a rotation), it would widen the axis ranges.
    script = browser_script()
    for name in ("drawImagePanel", "drawOutlinePanel"):
        body = re.search(rf"function {name}\(v\) \{{(.*?)\n\}}", script, re.S).group(1)
        assert body.index("sizeImagePanel(v)") < body.index("Plotly.react(")
        assert "...panelSize(v.panels.image)" in body
    observer = re.search(
        r"const resizer = new ResizeObserver\((.*?)\}\);", script, re.S
    ).group(1)
    assert "drawImagePanel(v)" in observer


def test_groups_left_out_of_rebuilds_are_built_once_at_the_start():
    # buildControls skips some groups so their inputs survive a new block;
    # each of them must then be built once when the page is first drawn.
    script = (
        resource_files("hypermri.visualization")
        .joinpath("browser", "viewer.js")
        .read_text(encoding="utf-8")
    )
    kept = re.search(r"const kept = \[([^\]]*)\]", script).group(1)
    kept_names = set(re.findall(r'"(\w+)"', kept)) - {"slices"}
    first = re.search(
        r"buildControls\(v\);\n\s*buildGroups\(v, \[([^\]]*)\]\);", script
    )
    assert first, "render() must build the kept groups right after buildControls"
    assert kept_names <= set(re.findall(r'"(\w+)"', first.group(1)))


def test_tooltips_switch_also_hides_curve_and_time_hover_labels():
    # Off by default, the switch "tooltips" hides the hover labels of the
    # spectrum and the time course too; the fit tool always hides them.
    script = browser_script()
    curve = re.search(r"function drawCurvePanel\(v\) \{(.*?)\n\}", script, re.S)
    time = re.search(r"function drawTimePanel\(v\) \{(.*?)\n\}", script, re.S)
    for body in (curve.group(1), time.group(1)):
        hidden = re.search(
            r"if \((.*?)\)\s*\{?\s*hideHoverLabels\(traces\)", body, re.S
        )
        assert hidden and "show_tooltips" in hidden.group(1)
    assert 'v.model.get("tool") === "spectral_fit"' in curve.group(1)
    helper = re.search(r"function hideHoverLabels\(traces\) \{(.*?)\n\}", script, re.S)
    # "none" keeps the click events; a hovertemplate would still show a label.
    assert 'trace.hoverinfo = "none";' in helper.group(1)
    assert "delete trace.hovertemplate;" in helper.group(1)


def test_curve_axis_forgets_a_reversed_ppm_axis_on_the_fid():
    # Plotly keeps the axis range and direction while uirevision stays the
    # same; switching between spectrum (ppm, reversed) and FID (ms, t = 0 on
    # the left) must change it.
    script = browser_script()
    curve = re.search(r"function drawCurvePanel\(v\) \{(.*?)\n\}", script, re.S)
    revision = re.search(r"uirevision: `([^`]*)`", curve.group(1))
    assert revision
    assert "view.curve_label" in revision.group(1)
    assert "view.curve_invert_x" in revision.group(1)


def test_time_panel_draws_fitted_amplitudes_on_their_own_axis():
    script = browser_script()
    time = re.search(r"function drawTimePanel\(v\) \{(.*?)\n\}", script, re.S)
    assert "fitAmplitudeTraces(v, row, column)" in time.group(1)
    assert re.search(r"yaxis2:.*?side: \"right\"", time.group(1), re.S)
    # The right axis is drawn only for traces on it.
    assert 'amplitudes.some((trace) => trace.yaxis === "y2")' in time.group(1)
    helper = re.search(
        r"function fitAmplitudeTraces\(v, row, column\) \{(.*?)\n\}", script, re.S
    )
    # Only the lines of the voxel the panel shows.
    assert "course.row !== row || course.column !== column" in helper.group(1)
    assert '"change:_fit_time_course": onFitTimeCourse' in script
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    body = """
    const fitLineColour = () => "black";
    const v = { view: { time: { x: [0, 1] } }, fitTimeCourse: {
      row: 0, column: 0, lines: [{ name: "pyruvate", y: [1, 2] }] } };
    const amplitude = fitAmplitudeTraces(v, 0, 0)[0].yaxis;
    v.fitTimeCourse.quantity = "peak height";
    const peak = fitAmplitudeTraces(v, 0, 0)[0].yaxis;
    v.fitTimeCourse.quantity = "amplitude";
    v.fitTimeCourse.models = [{ name: "lactate model", index: 0, y: [null, 2] }];
    const model = fitAmplitudeTraces(v, 0, 0)[1];
    console.log(JSON.stringify([
      amplitude, peak, fitAmplitudeTraces(v, 1, 0), model.yaxis, model.line.dash,
    ]));
    """
    models = re.search(
        r"function kineticsModelTraces\(course, time\) \{(.*?)\n\}", script, re.S
    )
    # The script goes to stdin: Windows limits a command line to 32767 characters.
    result = subprocess.run(
        [node],
        input=helper.group(0) + models.group(0) + body,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    # FID amplitudes on the right axis; peak heights on the data's left axis.
    # Kinetics model curves are solid lines on the amplitude axis.
    assert json.loads(result.stdout) == ["y2", "y", [], "y2", None]


def test_time_window_limits_the_time_axis_and_fits_both_y_axes():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = browser_script()

    def function(name):
        match = re.search(rf"function {name}\(.*?\n\}}\n", script, re.S)
        return match.group(0)

    functions = "".join(
        function(name)
        for name in ("finiteRange", "windowCurveRange", "timeWindow", "timeAxes")
    )
    body = """
    const v = {
      view: { time: { x: [0, 3, 6, 9, 12] } },
      model: { get: () => ({ time_window: [3, 1] }) },
    };
    const traces = [
      { x: [0, 3, 6, 9, 12], y: [100, 1, 2, 3, 100] },
      { x: [0, 3, 6, 9, 12], y: [50, 4, 8, 6, 50], yaxis: "y2" },
    ];
    const shown = timeAxes(v, traces);
    v.model.get = () => ({ time_window: null });
    console.log(JSON.stringify([shown, timeAxes(v, traces)]));
    """
    # The script goes to stdin: Windows limits a command line to 32767 characters.
    result = subprocess.run(
        [node],
        input=functions + body,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    shown, full = json.loads(result.stdout)
    # Repetitions 1 to 3 are the times 3 s to 9 s.
    assert shown["xaxis"] == {"range": [3, 9], "autorange": False}
    np.testing.assert_allclose(shown["yaxis"]["range"], [0.9, 3.1])
    # Amplitudes start from zero.
    np.testing.assert_allclose(shown["yaxis2"]["range"], [0.0, 8.2])
    assert full == {
        "xaxis": {"autorange": True},
        "yaxis": {"autorange": True},
        "yaxis2": {"autorange": True},
    }
    assert "timeWindowControls(v)" in script
    assert "limit [${unit}]" in script


def test_overlay_values_are_shown_in_the_map_label_and_clicks_reach_the_map():
    # The overlay trace keeps no hover of its own, so a click selects the map
    # voxel below; its value is added to the map label instead, and it has
    # its own smoothing.
    script = browser_script()
    overlay = re.search(r"function overlayTraces\(v\) \{(.*?)\n\}", script, re.S)
    assert 'hoverinfo: "skip"' in overlay.group(1)
    assert "display.overlay_smoothing" in overlay.group(1)
    template = re.search(
        r"function mapHoverTemplate\(v, display\) \{(.*?)\n\}", script, re.S
    )
    assert "display.show_overlay_tooltips" in template.group(1)
    assert "%{customdata[3]}" in template.group(1)
    assert "const template = mapHoverTemplate(v, display);" in script
    assert "hovertemplate: template" in script
    assert "overlay_smoothing" in script and "show_overlay_tooltips" in script


def test_cubic_smoothing_keeps_an_invisible_voxel_map_for_clicks():
    script = browser_script()
    traces = re.search(r"function mapTraces\(.*?\) \{(.*?)\n\}", script, re.S).group(1)
    smoothed, voxels = traces.split('name: "csi smoothed"')[1].split("...voxels", 1)
    assert 'hoverinfo: "skip"' in smoothed
    assert "z: values" in voxels and "opacity: 0" in voxels
    assert 'item.data.name === "csi"' in script
    # Plotly does not know "cubic"; map and overlay both go through this helper.
    assert script.count(" = smoothedImage(") == 2
    assert "= smoothedImage(values" in traces
    assert "= smoothedImage(v.overlayZ" in script
    assert "zsmooth: display." not in script


def _run_smoothing_script(expression):
    """Evaluate a JavaScript expression with the smoothing helpers of the viewer."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = browser_script()
    start = script.index("function hideBelowMinimum(")
    helpers = script[start : script.index("// The CSI map.", start)]
    # The script goes to stdin: Windows limits a command line to 32767 characters.
    result = subprocess.run(
        [node],
        input=f"{helpers}\nconsole.log(JSON.stringify({expression}));",
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    return json.loads(result.stdout)


def test_cubic_smoothing_interpolates_and_keeps_the_map_edges():
    # Catmull-Rom reproduces a plane exactly away from the repeated outer
    # voxels; 1e-12 allows double-precision rounding only.
    rows, columns = np.mgrid[0:6, 0:5]
    plane = (2.0 * rows - 3.0 * columns).tolist()
    drawn = np.array(_run_smoothing_script(f"cubicValues({json.dumps(plane)}, 4)"))
    assert drawn.shape == (24, 20)
    r = (np.arange(24) + 0.5) / 4 - 0.5
    c = (np.arange(20) + 0.5) / 4 - 0.5
    expected = 2.0 * r[:, None] - 3.0 * c[None, :]
    inner = (slice(6, -6), slice(6, -6))
    np.testing.assert_allclose(drawn[inner], expected[inner], atol=1e-12)

    # Cubic interpolation may exceed the voxel values.
    peak = np.array(_run_smoothing_script("cubicValues([[0, 1, 1, 0]], 4)"))
    assert peak.shape == (4, 16) and peak.max() > 1.0

    # Descending axes and a single voxel keep their outer edges.
    for axis, edges in (([3, 1, -1], (4, -2)), ([7], (6.5, 7.5))):
        x = _run_smoothing_script(f"cubicAxis({axis}, 4)")
        half = (x[1] - x[0]) / 2
        assert len(x) == 4 * len(axis)
        assert (x[0] - half, x[-1] + half) == pytest.approx(edges)


def test_cubic_smoothing_does_not_spread_missing_voxels():
    values = np.arange(25.0).reshape(5, 5).tolist()
    values[2][2] = None
    drawn = np.array(
        _run_smoothing_script(f"cubicValues({json.dumps(values)}, 4)"), dtype=float
    )
    missing = np.zeros((20, 20), dtype=bool)
    missing[8:12, 8:12] = True
    np.testing.assert_array_equal(np.isnan(drawn), missing)
    # Linear interpolation beside the gap stays within the voxel values.
    assert np.nanmin(drawn[7:13, 7:13]) >= 6.0
    assert np.nanmax(drawn[7:13, 7:13]) <= 18.0


def test_cubic_smoothing_draws_fewer_samples_for_large_images():
    factors = _run_smoothing_script(
        "[1, 128, 129, 170, 171, 256, 257, 1024].map("
        "(n) => cubicFactor([new Array(n).fill(0)]))"
    )
    assert factors == [4, 4, 3, 3, 2, 2, 1, 1]
    # With one sample per voxel the voxels themselves are drawn, as with "best".
    assert _run_smoothing_script(
        "((z) => { const image = smoothedImage(z, [0], [0], 'cubic');"
        " return [image.z === z, image.zsmooth]; })([new Array(257).fill(0)])"
    ) == [True, "best"]
    assert "if (image.z === values) return [" in browser_script()


def test_the_minimum_of_a_smoothed_map_is_a_transparent_colour():
    scale = '[[0, "rgb(1,2,3)"], [1, "rgb(4,5,6)"]]'
    colours = _run_smoothing_script(f"hideBelowMinimumColours({scale}, 10, 30)")
    positions = [position for position, _ in colours["colorscale"]]
    assert positions == sorted(positions)
    assert (positions[0], positions[-1]) == (0, 1)
    assert colours["colorscale"][0][1] == "rgba(0,0,0,0)"
    assert colours["zmax"] == 30
    # A value equal to the minimum has the first visible colour.
    share = (10 - colours["zmin"]) / (30 - colours["zmin"])
    assert colours["colorscale"][2][0] < share
    assert colours["colorscale"][3] == [pytest.approx(share), "rgb(1,2,3)"]
    # Without a colour range the values are hidden instead.
    assert _run_smoothing_script(
        f"[hideBelowMinimumColours({scale}, 5, 5),"
        f" hideBelowMinimumColours({scale}, NaN, 5)]"
    ) == [None, None]


def test_map_and_overlay_hide_values_below_their_minimum_alike():
    script = browser_script()
    for name, switch in (
        ("mapTraces", "display.min_to_nan"),
        ("overlayTraces", "display.overlay_min_to_nan"),
    ):
        body = re.search(rf"function {name}\(.*?\) \{{(.*?)\n\}}", script, re.S)
        assert f"{switch}\n    ? hideBelowMinimumImage(" in body.group(1)
    assert "overlay_min_to_nan" in browser_script()

    scale = '[[0, "rgb(1,2,3)"], [1, "rgb(4,5,6)"]]'
    z = "[[1, 5], [9, NaN]]"
    unsmoothed, fast, best, unlimited, flat = _run_smoothing_script(
        f"[hideBelowMinimumImage({{z: {z}, zsmooth: false}}, 4, 9, {scale}),"
        f" hideBelowMinimumImage({{z: {z}, zsmooth: 'fast'}}, 4, 9, {scale}),"
        f" hideBelowMinimumImage({{z: {z}, zsmooth: 'best'}}, 4, 9, {scale}),"
        f" hideBelowMinimumImage({{z: {z}, zsmooth: false}}, undefined, undefined, {scale}),"
        f" hideBelowMinimumImage({{z: {z}, zsmooth: 'best'}}, 4, 4, {scale})]"
    )
    # Unsmoothed and "fast": the voxels below the minimum are left out.
    for image in (unsmoothed, fast):
        assert image["z"] == [[None, 5], [9, None]]
        assert (image["zmin"], image["zmax"]) == (4, 9)
    # "best": every value stays and the colours below the minimum are clear.
    assert best["z"] == [[1, 5], [9, None]]
    assert best["colorscale"][0][1] == "rgba(0,0,0,0)" and best["zmin"] < 4
    # Limits chosen by Plotly hide nothing (JSON keeps NaN as null).
    assert unlimited["z"] == [[1, 5], [9, None]] and "zmin" not in unlimited
    # Without a colour range the voxels are left out even when smoothed.
    assert flat["z"] == [[None, 5], [9, None]] and flat["zmin"] == 4


def test_colour_bars_sit_next_to_the_image_at_its_height():
    # The bars stand a few pixels right of the map, as tall as it, and are
    # placed from the panel width: Plotly's own plot width shrinks with the
    # bars it holds, which squeezed narrow maps to a few pixels.
    script = browser_script()
    place = re.search(r"function colourBarPlace\(v, index\) \{(.*?)\n\}", script, re.S)
    body = place.group(1)
    assert "clientWidth" in body and "_size" not in body
    assert "xDomain[1] + offset" in body
    assert "ypad: 0" in body and "xpad: 0" in body
    # A bar of a very low map keeps 80 px; Plotly stops drawing below that.
    assert "80 / height" in body
    assert re.search(r"const COLOUR_BAR_GAP_PX = [1-8];", script)
    # The margins hold the bars; Plotly must not widen them on its own.
    assert "autoexpand: false" in script


def _function_body(script, name):
    match = re.search(rf"function {name}\((.*?)\) \{{(.*?)\n\}}", script, re.S)
    assert match, name
    return match.group(2)


def test_anatomy_and_overlay_share_one_slice_slider():
    # One helper builds the slider for both layers; the anatomy slider sends
    # {"anatomy": {"slice": ...}}, which ScanView reads. "couple slices"
    # replaces the former "follow map" button.
    script = browser_script()
    assert script.count("function layerSliceSlider(") == 1
    assert "function layerSliceSelect(" not in script
    assert "follow map" not in script
    assert "couple_slices: box.checked" in _function_body(script, "coupleSlicesBox")
    assert "coupleSlicesBox(v)" in _function_body(script, "layerControls")
    layers = _function_body(script, "layerControls")
    overlay = _function_body(script, "overlayControls")
    assert "layerSliceSlider(" in layers
    assert "anatomy: { slice: value }" in layers
    assert "layerSliceSlider(" in overlay


def test_anatomy_slice_and_opacities_sit_in_the_top_bar():
    # The "layers" group of the top bar is visible without "Plot options";
    # the opacity sliders live only there.
    assert "layers" in TOP_BAR
    for _, names in OPTION_SECTIONS:
        assert "layers" not in names
    script = browser_script()
    layers = _function_body(script, "layerControls")
    assert '"map opacity"' in layers and '"overlay opacity"' in layers
    assert "outlineSliceControls(v)" in layers
    assert "opacitySlider(" not in _function_body(script, "anatomyControls")
    assert "opacitySlider(" not in _function_body(script, "overlayControls")


def test_overlay_labels_drop_the_overlay_prefix():
    # The section title "Overlay" already names them.
    script = browser_script()
    body = _function_body(script, "overlayControls") + _function_body(
        script, "overlayRangeControls"
    )
    labels = re.findall(r'labelled\("([^"]+)"', body)
    assert labels and not [label for label in labels if label.startswith("overlay")]


def test_two_choices_are_split_buttons():
    script = browser_script()
    assert 'toggle([["FID", "fid"], ["Spec", "spectrum"]]' in script
    assert 'toggle([["k-space", "kspace"], ["image", "image"]]' in script
    assert "(units.length === 2 ? toggle : select)" in script
    assert "toggle(\n    options.range_modes" in script
    assert 'labelled("FID"' not in script


def test_map_and_overlay_colour_ranges_use_one_double_slider():
    script = browser_script()
    assert script.count("function doubleRangeSlider(") == 1
    assert "doubleRangeSlider(" in _function_body(script, "colourRangeControls")
    assert "doubleRangeSlider(" in _function_body(script, "overlayRangeControls")
    assert 'labelled("from"' not in script
    # No separate minimum and maximum inputs; "min → NaN" is a switch.
    assert not re.search(r'labelled\("(min|max)"', script)


def test_spectrum_numbers_line_up_at_the_end_of_the_section():
    script = browser_script()
    for label in ("line broadening [Hz]", "points", "denoise"):
        assert f'numberEntry(labelled("{label}"' in script
    assert "items.push(numberEntry(group), ...fitSwitches);" in _function_body(
        script, "curveScaleControls"
    )
    css = (
        resource_files("hypermri.visualization")
        .joinpath("browser/viewer.css")
        .read_text(encoding="utf-8")
    )
    assert re.search(r"\.hm-csi-number-entry \{\s*order: 1;", css)
    assert 'labelled("y-axis range"' in script


def test_every_curve_panel_offers_the_fit_and_residual_switches():
    # Curve fits along echo time or inversion time draw a residual, too, so
    # the switches must not depend on a spectroscopic view.
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = browser_script()
    functions = re.search(
        r"function curveScaleControls\(v\) \{.*?\n\}\n", script, re.S
    ).group(0)
    body = """
    const CURVE_SCALES = [];
    const element = (tag) => ({ tag, addEventListener() {}, append() {} });
    const select = () => element("select");
    const labelled = (label, input) => ({ label, input });
    const needsPython = (v, input) => input;
    const v = {
      view: { curve_dim: "echo_time", spectroscopic: false, time: null },
      model: { get: () => ({ scale: "auto", fit: true, residual: false }) },
    };
    const items = curveScaleControls(v);
    const residual = items.find((item) => item.label === "residual").input;
    console.log(JSON.stringify([items.map((item) => item.label), residual.checked]));
    """
    # The script goes to stdin: Windows limits a command line to 32767 characters.
    result = subprocess.run(
        [node],
        input=functions + body,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert json.loads(result.stdout) == [["y-axis range", "fit", "residual"], False]


def test_anatomy_colour_range_is_a_double_slider_redrawn_in_the_browser():
    script = browser_script()
    assert "doubleRangeSlider(" in _function_body(script, "anatomyControls")
    assert '"change:_anatomy_range": onAnatomyRange' in script
    limits = _function_body(script, "anatomyColourLimits")
    assert "value_range" in limits and "_anatomy_range" in limits


def test_masks_tool_offers_fit_statistics_per_mask():
    script = browser_script()
    assert '"change:_mask_statistics": onMaskStatistics' in script
    assert "maskStatisticsItems(v)" in _function_body(script, "maskControls")
    table = _function_body(script, "maskStatisticsTable")
    assert "t2_ms" in table and "freq_hz" in table and "n_voxels" in table
    assert "maskShowStatistics: true" in script


def test_fit_result_table_colours_values_by_bound_status():
    script = browser_script()
    assert '"change:_fit_table": onFitTable' in script
    table = _function_body(script, "fitResultTable")
    assert "row.freq_status" in table and "row.t2_status" in table
    assert "gauss_fwhm_hz" in table
    css = (
        resource_files("hypermri.visualization")
        .joinpath("browser/viewer.css")
        .read_text(encoding="utf-8")
    )
    for status in ("estimated", "at_lower_bound", "at_upper_bound", "fixed"):
        assert f".hm-csi-fit-status-{status}" in css


def test_plot_options_and_fit_number_rows_place_inputs_in_columns():
    script = browser_script()
    assert '"hm-csi-fit-settings-items hm-csi-grid-items"' in _function_body(
        script, "buildPage"
    )
    assert re.search(r'FIT_GRID_KINDS = \["defaults", "options"\]', script)
    assert "FIT_GRID_KINDS.includes(kind)" in _function_body(script, "settingsTable")
    # Every rebuild measures the inputs again; the observer is detached at
    # cleanup.
    assert "watchGridColumns(v);" in _function_body(script, "buildGroups")
    assert "v.gridResizer?.disconnect();" in script
    span = _function_body(script, "spanWideItems")
    assert "Math.ceil(" in span and "columns.length" in span
    css = (
        resource_files("hypermri.visualization")
        .joinpath("browser/viewer.css")
        .read_text(encoding="utf-8")
    )
    assert re.search(
        r"\.hm-csi-grid-items \{\s*display: grid;\s*grid-template-columns: "
        r"repeat\(auto-fill,",
        css,
    )


def test_result_table_is_shown_and_residual_range_proposed_after_a_fit():
    script = browser_script()
    assert "fitShowResults: true," in script
    assert "const RESIDUAL_HALF_WIDTH_HZ = 10;" in script
    proposal = re.search(
        r"const firstFreq = Number\(peaks\[0\]\?\.freq_hz\);\n\s*if \(settings\.fitted",
        script,
    )
    assert proposal
    # Typed values are kept: only an empty range is replaced.
    assert "!v.fitResidualRange.some(Number.isFinite)" in script


def test_plot_options_table_does_not_cover_the_header_buttons():
    # With the header's flex basis of 100 % the table took the whole header
    # height and lay over the wrapped top bar, so clicks on the plot-options
    # toggle reached the denoise button underneath.
    css = (
        resource_files("hypermri.visualization")
        .joinpath("browser/viewer.css")
        .read_text(encoding="utf-8")
    )
    rule = re.search(r"\.hm-csi-header > \.hm-csi-options \{(.*?)\}", css, re.S)
    assert "flex: none" in rule.group(1)


def test_mask_tool_has_coloured_add_erase_and_no_undo():
    script = browser_script()
    masks = _function_body(script, "maskControls")
    assert '"Undo"' not in masks and '"undo"' not in script
    assert 'mode.classList.add("hm-csi-add-erase")' in masks
    css = (
        resource_files("hypermri.visualization")
        .joinpath("browser/viewer.css")
        .read_text(encoding="utf-8")
    )
    for value, colour in (("add", "--hm-add"), ("erase", "--hm-erase")):
        rule = f'.hm-csi-add-erase .hm-csi-toggle-part[data-value="{value}"].hm-csi-toggle-on'
        assert rule in css
        assert f"background: var({colour});" in css.split(rule, 1)[1].split("}", 1)[0]
    # Erased area is shown by the boundary Python sends, never as a dashed line.
    assert "outline.erase" not in _function_body(script, "maskOutlineTraces")


def test_a_clicked_polygon_is_stored_before_the_slice_changes():
    # A new block clears the clicked corners, so sendControls (slice and every
    # other setting) commits a polygon of three or more corners first.
    script = browser_script()
    body = _function_body(script, "sendControls")
    commit = body.index("finishPolygon(v)")
    assert 'v.tool === "polygon" && v.pending.length > 2' in body
    assert commit < body.index("v.model.save_changes()")
    assert "v.pending = [];" in _function_body(script, "onNewBlock")


def test_fit_rows_offer_no_detection_and_keep_new_line_defaults():
    # Automatic line detection is not reliable enough yet; the tool offers
    # only lines added at the cursor or taken from an earlier fit.
    script = browser_script()
    rows = _function_body(script, "fitLineRows")
    titles = re.findall(r'\["([A-Z][^"]+)", "(new|detect|defaults)"', rows)
    assert titles == [("Find lines", "new"), ("Defaults for new lines", "defaults")]
    assert 'add.classList.add("hm-csi-add")' in rows
    assert '"Detect lines"' not in script
    assert 'sendFit(v, "detect")' not in script
    assert "FIT_DETECTION" not in script
    assert '"New lines"' not in script


def test_fit_result_table_comes_before_the_settings():
    body = _function_body(browser_script(), "fitControls")
    returned = body[body.rindex("return [") :]
    assert returned.index("v.fitResultHolder") < returned.index("settingsTable(")
    assert returned.count("v.fitResultHolder") == 1


def _viewer_css():
    return (
        resource_files("hypermri.visualization")
        .joinpath("browser/viewer.css")
        .read_text(encoding="utf-8")
    )


def test_finish_roi_button_works_for_every_drawing_tool():
    # The button was disabled unless polygon was chosen; with freehand it
    # must still stop drawing, so only "off" disables it.
    script = browser_script()
    masks = _function_body(script, "maskControls")
    assert '"Close outline"' not in script
    assert 'button("Finish ROI"' in masks
    assert 'finish.disabled = v.tool === "off";' in masks
    assert "Enter: () => finishRoi(v)" in script


def test_tool_tutorial_checkbox_shows_steps_for_masks_fit_and_kinetics():
    script = browser_script()
    tools = _function_body(script, "toolControls")
    assert "TOOL_TUTORIALS[chosen]" in tools
    assert 'labelled("Tutorial", box)' in tools
    assert 'classList.add("hm-csi-tutorial-toggle")' in tools
    assert "tutorial.hidden = !box.checked;" in tools
    for tool in ("masks", "spectral_fit", "kinetics"):
        assert re.search(rf"\n  {tool}: \[\n", script), tool
    # The kinetics tutorial explains both models.
    steps = script[script.index("\n  kinetics: [") :]
    steps = steps[: steps.index("\n  ],")]
    assert 'Model "measured pyruvate"' in steps
    assert 'Model "two site"' in steps
    css = _viewer_css()
    assert "--hm-tutorial: #c2189b;" in css
    hidden = re.search(r"\.hm-csi-tutorial\[hidden\] \{(.*?)\}", css, re.S)
    assert "display: none" in hidden.group(1)


def test_tool_menu_names_the_spectral_fit_and_the_curve_fit_model():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = browser_script()
    labels = re.search(r"const TOOL_LABELS = \{.*?\n\};\n", script, re.S)
    label = re.search(r"function toolLabel\(v, name\) \{.*?\n\}\n", script, re.S)
    body = """
    const settings = {};
    const v = { model: { get: (key) => key === "_curve_fit_tool" ? settings : {} } };
    const names = ["masks", "spectral_fit", "quantitative_fit"].map((name) => toolLabel(v, name));
    settings.model = "t2";
    names.push(toolLabel(v, "quantitative_fit"));
    console.log(JSON.stringify(names));
    """
    result = subprocess.run(
        [node],
        input=labels.group(0) + label.group(0) + body,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    # Without a model of the curve axis the menu names every curve model.
    assert json.loads(result.stdout) == [
        "masks",
        "spectral fit",
        "T1 / T2 / ADC fit",
        "T2 fit",
    ]
    # The menu keeps the tool names as values: ScanView.tool is unchanged.
    tools = _function_body(script, "toolControls")
    assert "tools.map((name) => [toolLabel(v, name), name])" in tools


def test_show_parameters_starts_a_line_below_an_open_tool():
    script = browser_script()
    body = _function_body(script, "showChosenTool")
    assert 'classList.toggle("hm-csi-tool-open", Boolean(chosen))' in body
    rule = re.search(
        r"\.hm-csi-tool-open \.hm-csi-parameter-head \{(.*?)\}", _viewer_css(), re.S
    )
    assert "flex-basis: 100%" in rule.group(1)


def _run_curve_position_script(view, actions):
    """Build the curve position slider with stand-ins for the page helpers."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = browser_script()
    start = script.index("function curvePositionSlider")
    functions = script[start : script.index("function spectrumControls", start)]
    stand_ins = """
    const listeners = {};
    const element = (tag, cls, text = "") => ({
      tag, classList: { names: [cls].filter(Boolean), add(name) { this.names.push(name); } },
      textContent: text, value: "0",
      addEventListener(type, f) { listeners[type] = f; },
      append(...nodes) { this.children = [...(this.children ?? []), ...nodes]; },
    });
    const labelled = (label, input) => { const g = element("label"); g.append(input); return g; };
    const labelledDim = (label, dim, input) => labelled(label ?? dim, input);
    const nCurve = (v) => v.view.shape[2];
    const formatPosition = (x) => (Number.isInteger(x) ? String(x) : x.toPrecision(4));
    const chosen = [];
    const choose = (v, { k }) => { chosen.push(k); v.selection.curve_index = k; };
    """
    body = f"""
    const v = {{ view: {json.dumps(view)}, selection: {{ curve_index: 2 }} }};
    const group = curvePositionSlider(v);
    const out = {{ built: group !== null }};
    if (group) {{
      {actions}
      out.slider = v.curvePosition.slider.value;
      out.text = v.curvePosition.value.textContent;
      out.browserOnly = v.curvePosition.slider.classList.names.includes("hm-csi-browser-only");
      out.chosen = chosen;
    }}
    console.log(JSON.stringify(out));
    """
    # The script goes to stdin: Windows limits a command line to 32767 characters.
    result = subprocess.run(
        [node],
        input=stand_ins + functions + body,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    return json.loads(result.stdout)


def test_curve_position_slider_follows_repetitions():
    view = {
        "curve_dim": "repetition_idx",
        "curve_is_spectrum": False,
        "shape": [4, 4, 10],
        "curve_x": [3.0 * k for k in range(10)],
        "curve_label": "repetition_idx [s]",
    }
    shown = _run_curve_position_script(view, "")
    assert shown["built"] and shown["browserOnly"]
    assert shown == {**shown, "slider": 2, "text": "2 (6 s)", "chosen": []}

    # Dragging chooses the repetition; a choice made elsewhere moves the slider.
    dragged = _run_curve_position_script(
        view,
        'v.curvePosition.slider.value = "7"; listeners.input();'
        " v.selection.curve_index = 4; syncCurvePositionSlider(v);",
    )
    assert dragged["chosen"] == [7]
    assert dragged["slider"] == 4
    assert dragged["text"] == "4 (12 s)"


def test_curve_position_slider_is_not_built_for_spectra_or_single_entries():
    spectrum = {
        "curve_dim": "acquisition_idx",
        "curve_is_spectrum": True,
        "shape": [4, 4, 64],
        "curve_x": list(range(64)),
        "curve_label": "ppm",
    }
    assert _run_curve_position_script(spectrum, "") == {"built": False}
    single = {**spectrum, "curve_dim": "repetition_idx", "curve_is_spectrum": False}
    single["shape"] = [4, 4, 1]
    assert _run_curve_position_script(single, "") == {"built": False}
    image = {**spectrum, "curve_dim": None, "curve_is_spectrum": False}
    assert _run_curve_position_script(image, "") == {"built": False}


def _run_button_row_script(function, call):
    """Run one button-row builder of the viewer with a stand-in page."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    match = re.search(rf"function {function}\(.*?\n\}}", browser_script(), re.S)
    assert match, function
    stand_ins = """
    const sent = [];
    const element = (tag, cls = "", text = "") => ({
      tag, text, style: { props: {}, setProperty(k, x) { this.props[k] = x; } },
      attributes: {}, setAttribute(k, x) { this.attributes[k] = x; },
      classList: {
        names: [cls].filter(Boolean),
        add(name) { this.names.push(name); },
        toggle(name, on) { if (on) this.names.push(name); },
      },
      listeners: {}, addEventListener(type, f) { this.listeners[type] = f; },
      append(...nodes) { this.children = [...(this.children ?? []), ...nodes]; },
    });
    const button = (text, title) => { const b = element("button", "hm-csi-button", text); b.title = title; return b; };
    const fitLineColour = (row) => ["green", "orange", "purple"][row % 3];
    const sendFit = (v, action, content) => sent.push({ action, ...content });
    """
    script = f"""{stand_ins}
    {match.group(0)}
    const result = {call};
    const items = Array.isArray(result) ? result : result.children;
    for (const item of items) item.listeners.click?.();
    console.log(JSON.stringify({{ sent, items: items.map((item) => ({{
      text: item.text, names: item.classList.names,
      colour: item.style.props["--hm-metabolite"] ?? null, title: item.title ?? null,
    }})) }}));
    """
    # The script goes to stdin: Windows limits a command line to 32767 characters.
    result = subprocess.run(
        [node],
        input=script,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    return json.loads(result.stdout)


def test_overlay_metabolites_are_coloured_buttons_and_send_only_a_new_choice():
    result = _run_button_row_script(
        "metaboliteButtons",
        'metaboliteButtons(["pyr", "lac", "ala"], "lac", '
        "(name) => sent.push({ metabolite: name }))",
    )
    items = result["items"]
    assert [item["text"] for item in items] == ["pyr", "lac", "ala"]
    # The colours are those of the fit lines in the same order.
    assert [item["colour"] for item in items] == ["green", "orange", "purple"]
    assert ["hm-csi-metabolite-on" in item["names"] for item in items] == [
        False,
        True,
        False,
    ]
    # Clicking the shown metabolite sends nothing.
    assert result["sent"] == [{"metabolite": "pyr"}, {"metabolite": "ala"}]
    overlay = _function_body(browser_script(), "overlayControls")
    assert "select(options.metabolites" not in overlay
    assert "metaboliteButtons(options.metabolites" in overlay


def test_fit_history_buttons_show_an_earlier_fit_and_mark_the_shown_one():
    history = [
        {
            "label": "1 lorentz · 2 lines",
            "title": "Fit 1 (fit): pyr, lac",
            "shown": False,
        },
        {"label": "2 voigt · 3 lines", "title": "Fit 2 (fit): a, b, c", "shown": True},
    ]
    result = _run_button_row_script(
        "fitHistoryItems",
        f"fitHistoryItems({{}}, {{ history: {json.dumps(history)} }})",
    )
    items = result["items"]
    assert [item["text"] for item in items] == [run["label"] for run in history]
    assert ["hm-csi-primary" in item["names"] for item in items] == [False, True]
    assert items[0]["title"].startswith("Fit 1 (fit): pyr, lac.")
    assert result["sent"] == [
        {"action": "show_run", "index": 0},
        {"action": "show_run", "index": 1},
    ]
    assert '["History", "run", fitHistoryItems(v, settings)]' in _function_body(
        browser_script(), "fitControls"
    )
    for function, send in (
        ("curveFitControls", "sendCurveFit"),
        ("idealControls", "sendIdeal"),
        ("kineticsControls", "sendKinetics"),
    ):
        assert f'["History", "run", fitHistoryItems(v, settings, {send})]' in (
            _function_body(browser_script(), function)
        )


def test_kinetics_result_table_follows_the_selected_voxel():
    script = browser_script()
    controls = _function_body(script, "kineticsControls")
    assert "v.kineticsResultHolder.append(kineticsResultTable(v));" in controls
    table = _function_body(script, "kineticsResultTable")
    assert 'v.model.get("_kinetics_table")' in table
    assert "resultCell(kineticsValue(column), column.status)" in table
    assert '"change:_kinetics_table": onKineticsTable' in script


def _run_panel_script(view, hidden, actions=""):
    """Build the panel checkboxes with stand-ins for the page and the model."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = browser_script()
    start = script.index("const PANEL_LABELS")
    functions = script[start : script.index("function onHiddenPanels", start)]
    stand_ins = """
    const element = (tag, cls = "", text = "") => ({
      tag, cls, text, children: [],
      listeners: {}, addEventListener(type, f) { this.listeners[type] = f; },
      append(...nodes) { this.children.push(...nodes); },
    });
    const labelled = (label, input) => {
      const g = element("label", "", label); g.append(input); return g;
    };
    """
    body = f"""
    const values = {{ hidden_panels: {json.dumps(hidden)} }};
    const model = {{
      get: (name) => values[name],
      set: (name, value) => {{ values[name] = value; }},
      save_changes() {{}},
    }};
    const v = {{
      model, view: {json.dumps(view)}, timeCourse: {{ range: [0, 1] }},
      layout: {{ panels: ["image", "curve", "time"] }},
      panels: {{ image: {{}}, curve: {{}}, time: {{}} }},
    }};
    const items = panelControls(v);
    const boxes = items.length ? items[0].children.slice(1) : [];
    {actions}
    console.log(JSON.stringify({{
      labels: boxes.map((box) => box.text),
      checked: boxes.map((box) => box.children[0].checked),
      hidden: values.hidden_panels,
      shown: ["image", "curve", "time"].filter((name) => panelShown(v, name)),
    }}));
    """
    # The script goes to stdin: Windows limits a command line to 32767 characters.
    result = subprocess.run(
        [node],
        input=stand_ins + functions + body,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    return json.loads(result.stdout)


_CSI_VIEW = {"single_voxel": False, "curve_dim": "acquisition_idx", "time": {"x": []}}


def test_panel_checkboxes_show_and_hide_the_offered_panels():
    shown = _run_panel_script(_CSI_VIEW, ["time"])
    assert shown["labels"] == ["image", "curve", "time course"]
    assert shown["checked"] == [True, True, False]
    assert shown["shown"] == ["image", "curve"]

    # Unticking the curve and ticking the time course change hidden_panels.
    clicked = _run_panel_script(
        _CSI_VIEW,
        ["time"],
        "boxes[1].children[0].checked = false; boxes[1].children[0].listeners.change();"
        " boxes[2].children[0].checked = true; boxes[2].children[0].listeners.change();",
    )
    assert clicked["hidden"] == ["curve"]


def test_panel_checkboxes_list_only_offered_panels_and_need_two():
    # An image without curve and time panels offers one panel: no checkboxes.
    image = {"single_voxel": False, "curve_dim": None, "time": None}
    assert _run_panel_script(image, []) == {
        "labels": [],
        "checked": [],
        "hidden": [],
        "shown": ["image"],
    }
    # A single voxel without anatomy has no image panel to offer.
    voxel = {**_CSI_VIEW, "single_voxel": True, "outline": None}
    assert _run_panel_script(voxel, [])["labels"] == ["curve", "time course"]


def test_every_panel_asks_whether_it_is_shown():
    script = browser_script()
    for function, name in [
        ("drawImagePanel", "image"),
        ("drawCurvePanel", "curve"),
        ("drawTimePanel", "time"),
    ]:
        assert f'panelShown(v, "{name}")' in _function_body(script, function)
    assert '"change:hidden_panels": onHiddenPanels' in script
    assert 'buildGroups(v, ["time_course", "panels"])' in script


def test_curve_section_is_named_after_the_shown_curve():
    # "Curve" in the layout, "Spectrum" in the browser while the curve is a
    # spectrum; the colour class follows the layout title.
    assert ("Curve", ("spectrum", "curve_scale")) in OPTION_SECTIONS
    script = browser_script()
    assert 'const SPECTRUM_SECTION_TITLES = { Curve: "Spectrum" };' in script
    body = _function_body(script, "hideEmptySections")
    assert "v.view?.curve_is_spectrum" in body
    style = (
        resource_files("hypermri.visualization")
        .joinpath("browser/viewer.css")
        .read_text(encoding="utf-8")
    )
    assert ".hm-csi-section-curve th" in style


def test_curve_panel_draws_the_repetition_spread_below_the_mean():
    script = browser_script()
    curve = _function_body(script, "drawCurvePanel")
    assert "...spreadTraces(v, row, column)," in curve
    assert '"_spread_block"' in _function_body(script, "readBlock")
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    parts = [
        re.search(rf"function {name}\(.*?\n\}}", script, re.S).group(0)
        for name in ("spreadValues", "spreadTraces")
    ]
    body = """
    const nRows = () => 1, nColumns = () => 2, nCurve = () => 2;
    const view = { curve_x: [0, 1], spread: { first: 1, last: 2, width: 4 } };
    // [row][column][curve][mean, std, repetition 1, repetition 2]
    const spread = new Float32Array([
      0, 0, 0, 0, 0, 0, 0, 0, 5, 1, 4, 6, 9, 2, NaN, 8,
    ]);
    const v = { view, spread };
    const traces = spreadTraces(v, 0, 1);
    const empty = spreadTraces({ view, spread: new Float32Array(3) }, 0, 1);
    console.log(JSON.stringify([traces.map((t) => [t.mode, t.y, t.showlegend ?? true]),
      traces[1].fill, empty]));
    """
    result = subprocess.run(
        [node],
        input="\n".join(parts) + body,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    # Band of the mean of the shown values +- std, that mean dotted; every
    # repetition as points, one legend entry.
    assert json.loads(result.stdout) == [
        [
            ["lines", [4, 7], False],
            ["lines", [6, 11], True],
            ["lines", [5, 9], True],
            ["markers", [4, None], True],
            ["markers", [6, 8], False],
        ],
        "tonexty",
        [],
    ]


def test_fit_table_marks_settings_that_other_settings_override():
    script = browser_script()
    helper = re.search(
        r"function fitCellOverride\(peak, column\) \{(.*?)\n\}", script, re.S
    )
    table = re.search(
        r"function fitTable\(v, peaks, advanced\) \{(.*?)\n\}", script, re.S
    )
    assert "fitCellOverride(peak, column)" in table.group(1)
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    body = """
    const plain = { fixed_freq: false, fixed_t2: false, freq_from_fit: false,
      t2_from_fit: false, t2_window_ms: 0 };
    const cell = (changes, column) => {
      const result = fitCellOverride({ ...plain, ...changes }, column);
      return result === null ? null : (result.text || "fallback");
    };
    console.log(JSON.stringify([
      cell({}, "freq_range_hz"),
      cell({ fixed_freq: true }, "freq_range_hz"),
      cell({ fixed_t2: true }, "min_t2_ms"),
      cell({ fixed_t2: true }, "max_t2_ms"),
      cell({ fixed_t2: true, t2_from_fit: true }, "t2_window_ms"),
      cell({}, "t2_window_ms"),
      cell({ t2_from_fit: true }, "t2_window_ms"),
      cell({ t2_from_fit: true }, "min_t2_ms"),
      cell({ t2_from_fit: true, t2_window_ms: 4 }, "min_t2_ms"),
      cell({}, "freq_hz"),
      cell({ freq_from_fit: true }, "freq_hz"),
      cell({ t2_from_fit: true }, "initial_t2_ms"),
      cell({ fixed_freq: true }, "freq_hz"),
    ]));
    """
    result = subprocess.run(
        [node],
        input=helper.group(0) + body,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    # A fixed frequency has no search range and a fixed T2* no bounds or
    # window; a T2* window replaces min/max; a start from the earlier fit
    # leaves the typed start only as fallback for voxels without one.
    assert json.loads(result.stdout) == [
        None,
        "fixed",
        "fixed",
        "fixed",
        "fixed",
        "–",
        None,
        None,
        "window",
        None,
        "fallback",
        "fallback",
        None,
    ]


def test_fitted_peaks_replace_the_search_ranges_in_the_spectrum():
    script = browser_script()
    names = [
        "fitLineColour",
        "fitResultColour",
        "searchBandShapes",
        "fittedPeakShapes",
        "fitToolShapes",
    ]
    parts = [
        re.search(rf"function {name}\(.*?\) \{{.*?\n\}}", script, re.S).group(0)
        for name in names
    ]
    assert "...fitToolShapes(v)," in script
    assert 'labelled("fitted peaks", showPeaks)' in script
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    colours = re.search(r"const FIT_LINE_COLOURS = \[.*?\];", script, re.S).group(0)
    body = """
    const state = {
      tool: "spectral_fit",
      _controls: { spec_unit: "ppm", processing: {} },
      _fit_tool: {
        peaks: [{ name: "pyruvate", fit: false }, { name: "lactate" }],
        search_bands: [{ Hz: [-5, 5], ppm: [170, 172] }, { Hz: [385, 395], ppm: [182, 184] }],
      },
      _fit_table: { rows: [{ line: "lactate", freq_hz: 391, freq_ppm: 183.2 }] },
    };
    const v = { fitShowPeaks: false, view: { spectroscopic: true },
      model: { get: (name) => state[name] } };
    const kinds = () => fitToolShapes(v).map((shape) => shape.type);
    const off = kinds();
    v.fitShowPeaks = true;
    const shape = fitToolShapes(v)[0];
    state._controls.spec_unit = "Hz";
    const hz = fitToolShapes(v)[0].x0;
    state._fit_table = {};
    const noFit = kinds();
    console.log(JSON.stringify([
      off, shape.type, shape.x0, shape.label.text, shape.line.color === fitLineColour(1),
      hz, noFit,
    ]));
    """
    result = subprocess.run(
        [node],
        input=colours + "\n".join(parts) + body,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    # Off: the search range of every line in the fit. On: one dashed line at
    # the fitted frequency in the shown unit, in the colour of its table row,
    # instead of the ranges; without a fit the ranges come back.
    assert json.loads(result.stdout) == [
        ["rect"],
        "line",
        183.2,
        "lactate",
        True,
        391,
        ["rect"],
    ]


def test_faded_start_inputs_show_the_start_of_the_selected_voxel():
    script = browser_script()
    helpers = "\n".join(
        re.search(rf"function {name}\(.*?\n\}}", script, re.S).group(0)
        for name in ("fitVoxelStart", "showVoxelStart")
    )
    assert '"change:_fit_starts": onFitStarts' in script
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    body = """
    globalThis.document = { activeElement: null };
    let starts = [{ freq_hz: 183.25 }, {}];
    const input = (row) => ({ hmStarts: () => starts, hmRow: row,
      hmColumn: "freq_hz", hmTyped: 180, hmFallback: "From the earlier fit" });
    const seeded = input(0);
    const unseeded = input(1);
    showVoxelStart(seeded);
    showVoxelStart(unseeded);
    const before = [seeded.value, unseeded.value, seeded.title.includes("180")];
    starts = [{ freq_hz: 190 }, {}];
    document.activeElement = seeded;
    showVoxelStart(seeded);
    const focused = seeded.value;
    document.activeElement = null;
    showVoxelStart(seeded);
    console.log(JSON.stringify([...before, focused, seeded.value,
      fitVoxelStart(undefined, 0, "freq_hz")]));
    """
    result = subprocess.run(
        [node],
        input=helpers + body,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert json.loads(result.stdout) == ["183.25", "180", True, "183.25", "190", None]
