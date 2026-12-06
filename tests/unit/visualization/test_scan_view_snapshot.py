"""HTML snapshot of the browser viewer (ScanView.to_html).

The snapshot must carry the values the widget sent to the browser unchanged,
switch the viewer into snapshot mode without tools, keep every script block
intact, and leave the view itself unchanged. The browser behaviour of the
page (voxel choice, curve position, colour range without Python) was checked
by hand in Chrome; these tests cover the page contents.
"""

import base64
import json
import re
import shutil
import subprocess
from importlib.resources import files as resource_files
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("anywidget")
from plotly.offline import get_plotlyjs_version  # noqa: E402

# Pytest puts this test directory on sys.path (rootdir-less "prepend" import
# mode), so the sibling module imports by its basename even under python -I.
from test_scan_view import (  # noqa: E402
    _csi,
    _interleaved_image,
    _stacked_anatomy_scan,
    _stacked_csi,
    _view,
)
from test_scan_view import _state as _plot_state  # noqa: E402

from hypermri.visualization.scan_view import plot_scan, snapshot  # noqa: E402

_STATE = re.compile(
    r'<script id="hypermri-state" type="application/json">(.*?)</script>', re.S
)


def _state(page):
    return json.loads(_STATE.search(page).group(1))


def test_snapshot_carries_the_block_and_selection_unchanged():
    view, _ = _view()
    view.name = "Synthetic </script> CSI"
    state = _state(view.to_html(plotly_js="cdn"))
    block = base64.b64decode(state["_block"]["base64"])
    assert block == bytes(view._block)
    np.testing.assert_array_equal(
        np.frombuffer(block, dtype=np.float32),
        np.frombuffer(bytes(view._block), dtype=np.float32),
    )
    assert state["selection"] == view.selection
    assert state["_view"]["shape"] == list(view._view["shape"])
    assert state["name"] == view.name
    assert "_esm" not in state and "layout" not in state


def test_snapshot_drops_tools_and_marks_the_layout():
    view, _ = _view()
    view.tool = "masks"
    state = _state(view.to_html(plotly_js="cdn"))
    assert state["_layout"]["snapshot"] is True
    assert state["_layout"]["tools"] == []
    assert state["tool"] == ""
    assert view.tool == "masks"
    assert "snapshot" not in view._layout


def test_snapshot_script_blocks_are_not_cut_short():
    view, _ = _view()
    view.name = "a </script> name"
    page = view.to_html(plotly_js="inline")
    assert page.count("<script") == page.count("</script>") == 3
    assert "<title>a &lt;/script&gt; name</title>" in page


def test_snapshot_plotly_source(tmp_path):
    view, _ = _view()
    inline = view.to_html(tmp_path / "inline.html")
    cdn = view.to_html(plotly_js="cdn")
    assert (tmp_path / "inline.html").read_text(encoding="utf-8") == inline
    version = get_plotlyjs_version()
    assert view._plotly_version == version
    assert f"plotly.js-dist-min@{version}/plotly.min.js" in cdn
    assert len(inline) - len(cdn) > 3_000_000


def test_snapshot_rejects_an_unknown_plotly_source():
    view, _ = _view()
    with pytest.raises(ValueError, match="plotly_js must be one of"):
        view.to_html(plotly_js="local")


def _decoded_value(value):
    """Return a saved value as the widget sent it (as snapshot.js decodes it)."""
    if isinstance(value, list):
        return [_decoded_value(item) for item in value]
    if not isinstance(value, dict):
        return value
    if "base64" in value:
        return base64.b64decode(value["base64"])
    if "float32" in value:
        floats = np.frombuffer(base64.b64decode(value["float32"]), dtype="<f4")
        return [None if np.isnan(x) else float(x) for x in floats]
    return {key: _decoded_value(item) for key, item in value.items()}


def _decoded(choices, choice, name):
    """Return the saved value of trait *name* for *choice*, decoded."""
    reference = choice["traits"][name]
    if isinstance(reference, dict):
        return {
            key: _decoded_value(choices["values"][position])
            for key, position in reference.items()
        }
    return _decoded_value(choices["values"][reference])


@pytest.fixture
def metabolites_only(monkeypatch):
    """Save only the metabolite slider, as the anatomy tests expect."""
    monkeypatch.setattr(snapshot, "SAVED_INDEX_DIMS", ("metabolite_idx",))


def _shown(view):
    """Return what the view sends to the browser, to compare before and after."""
    return {
        "state": repr(view.state),
        "controls": view._controls,
        "block": bytes(view._block),
        "anatomy": bytes(view._anatomy),
        "selection": view.selection,
    }


def _anatomy_view(split_metabolites=False):
    scan = SimpleNamespace(primary_data=_stacked_csi(), is_spectroscopic=True)
    # Invented anatomy whose pixel value also tells its slice: x + 100 y +
    # 1000 z (mm), so every anatomy slice is a different plane.
    anatomy = _stacked_anatomy_scan()
    anatomy.primary_data = anatomy.primary_data + 1000.0 * anatomy.primary_data.z
    return plot_scan(
        scan,
        anatomy=anatomy,
        state=_plot_state(),
        split_metabolites=split_metabolites,
    )


def _metabolite_controls(view, metabolite):
    indices = {**view._controls["indices"], "metabolite_idx": metabolite}
    return {**view._controls, "indices": indices}


def test_snapshot_saves_every_anatomy_slice_and_keeps_the_view(metabolites_only):
    view = _anatomy_view()
    view.set_anatomy_slice(4)
    before = _shown(view)
    state = _state(view.to_html(plotly_js="cdn"))

    choices = state["_saved_choices"]
    assert choices["anatomy"] is True and choices["dims"] == []
    by_slice = {choice["anatomy"]: choice for choice in choices["choices"]}
    assert sorted(by_slice, key=str) == [0, 1, 2, 3, 4, None]
    # Each choice carries what the notebook slider would show: the drawn
    # anatomy slice, the controls and, for this stacked map, the map slice
    # nearest to it (anatomy z = -4..4 mm, map z = 0, 4, 8 mm).
    for slice_, choice in by_slice.items():
        assert {"_anatomy", "_controls", "_view"} <= set(choice["traits"])
        # Following the map at z = 4 mm draws anatomy slice 4 as well.
        expected = 4 if slice_ is None else slice_
        view_trait = _decoded(choices, choice, "_view")
        assert view_trait["anatomy"]["slice_index"] == expected
    assert _decoded(choices, by_slice[4], "_controls")["indices"]["slice_idx"] == 1
    assert _decoded(choices, by_slice[None], "_controls")["anatomy"] == {"slice": None}
    assert _decoded(choices, by_slice[4], "_anatomy") == before["anatomy"]
    assert _decoded(choices, by_slice[0], "_anatomy") != before["anatomy"]
    # "Follow map" and slice 4 draw the same anatomy plane, stored once.
    assert by_slice[None]["traits"]["_anatomy"] == by_slice[4]["traits"]["_anatomy"]
    # Parts of the view trait that no slice changes are stored once.
    shapes = {choice["traits"]["_view"]["shape"] for choice in by_slice.values()}
    assert len(shapes) == 1

    assert _shown(view) == before


def test_snapshot_saves_every_metabolite_and_keeps_the_view():
    scan = _interleaved_image()
    view = plot_scan(scan)
    expected = {}
    for metabolite in (0, 1):
        view._controls = _metabolite_controls(view, metabolite)
        expected[metabolite] = bytes(view._block)
    assert expected[0] != expected[1]
    before = _shown(view)
    state = _state(view.to_html(plotly_js="cdn"))

    choices = state["_saved_choices"]
    assert choices["anatomy"] is False and choices["dims"] == ["metabolite_idx"]
    by_metabolite = {
        choice["indices"]["metabolite_idx"]: choice for choice in choices["choices"]
    }
    assert sorted(by_metabolite) == [0, 1]
    for metabolite, choice in by_metabolite.items():
        assert "anatomy" not in choice
        assert _decoded(choices, choice, "_block") == expected[metabolite]
        controls = _decoded(choices, choice, "_controls")
        assert controls["indices"]["metabolite_idx"] == metabolite
    assert _shown(view) == before


def test_snapshot_saves_every_anatomy_slice_for_every_metabolite(metabolites_only):
    view = _anatomy_view(split_metabolites=True)
    assert view._view["other_dims"]["metabolite_idx"] == 2
    before = _shown(view)
    choices = _state(view.to_html(plotly_js="cdn"))["_saved_choices"]

    assert choices["anatomy"] is True and choices["dims"] == ["metabolite_idx"]
    keys = {
        (choice["anatomy"], choice["indices"]["metabolite_idx"])
        for choice in choices["choices"]
    }
    assert keys == {(s, m) for s in (None, 0, 1, 2, 3, 4) for m in (0, 1)}
    by_key = {
        (choice["anatomy"], choice["indices"]["metabolite_idx"]): choice["traits"]
        for choice in choices["choices"]
    }
    # The anatomy plane does not depend on the metabolite, so both share it.
    for slice_ in (None, 0, 4):
        assert by_key[(slice_, 0)]["_anatomy"] == by_key[(slice_, 1)]["_anatomy"]
    # Anatomy slices 0 and 1 (z = -4, -2 mm) both move the map to its slice
    # at z = 0 mm, so they share the map plane of each metabolite.
    assert by_key[(0, 1)]["_block"] == by_key[(1, 1)]["_block"]
    assert by_key[(4, 0)]["_block"] != by_key[(4, 1)]["_block"]
    assert _shown(view) == before


def _single_repetition_view():
    state = _plot_state()
    state.spatial.slice_indices = {**state.spatial.slice_indices, "repetition_idx": 0}
    view, _ = _view(_csi(n_rep=1), state)
    return view


def test_snapshot_without_saved_sliders_saves_no_choices():
    view = _single_repetition_view()
    assert view._view["other_dims"]["repetition_idx"] == 1
    assert "_saved_choices" not in _state(view.to_html(plotly_js="cdn"))


def test_snapshot_saves_every_repetition_of_a_small_block():
    view, _ = _view()
    assert view._view["other_dims"]["repetition_idx"] == 3
    expected = {}
    for repetition in range(3):
        indices = {**view._controls["indices"], "repetition_idx": repetition}
        view._controls = {**view._controls, "indices": indices}
        expected[repetition] = bytes(view._block)
    assert len(set(expected.values())) == 3
    before = _shown(view)
    choices = _state(view.to_html(plotly_js="cdn"))["_saved_choices"]

    assert choices["anatomy"] is False and choices["dims"] == ["repetition_idx"]
    by_repetition = {
        choice["indices"]["repetition_idx"]: choice for choice in choices["choices"]
    }
    assert sorted(by_repetition) == [0, 1, 2]
    for repetition, choice in by_repetition.items():
        assert _decoded(choices, choice, "_block") == expected[repetition]
        controls = _decoded(choices, choice, "_controls")
        assert controls["indices"]["repetition_idx"] == repetition
    assert _shown(view) == before


@pytest.mark.parametrize(
    ("name", "value"),
    [("SAVED_CHOICES_BUDGET_BYTES", 100), ("SAVED_CHOICES_LIMIT", 2)],
)
def test_snapshot_leaves_out_sliders_beyond_the_budget(monkeypatch, name, value):
    monkeypatch.setattr(snapshot, name, value)
    view, _ = _view()
    assert "_saved_choices" not in _state(view.to_html(plotly_js="cdn"))


def test_saved_float_lists_are_float32_with_gaps():
    curve = [0.5, None, *np.linspace(-1.0, 1.0, 70).tolist()]
    value = {"x": list(range(80)), "curves": [{"name": "fit", "y": curve}]}
    compact = snapshot._compact(value)

    assert compact["x"] == value["x"]
    assert set(compact["curves"][0]["y"]) == {"float32"}
    decoded = _decoded_value(compact)["curves"][0]["y"]
    assert decoded[1] is None
    np.testing.assert_allclose(
        [y for y in decoded if y is not None],
        [y for y in curve if y is not None],
        rtol=1e-7,
        atol=1e-7,
    )
    short = [0.1, 0.2]
    assert snapshot._compact(short) == short


def test_snapshot_saves_the_curves_behind_the_time_course():
    view, _ = _view()
    state = _state(view.to_html(plotly_js="cdn"))
    saved = np.frombuffer(
        base64.b64decode(state["_time_curves"]["base64"]), dtype=np.float32
    )
    np.testing.assert_array_equal(saved, view._time_curves.ravel())


@pytest.mark.parametrize("mask", [False, True])
def test_snapshot_leaves_out_large_or_masked_time_curves(monkeypatch, mask):
    view, _ = _view()
    if mask:
        view.add_mask("roi")
        view.show_time_course_mask("roi")
    else:
        monkeypatch.setattr(snapshot, "SNAPSHOT_TIME_CURVES_BYTES", 100)
    assert "_time_curves" not in _state(view.to_html(plotly_js="cdn"))


def test_snapshot_time_course_follows_the_spectral_point_as_python_does():
    """snapshot.js computes the time course Python sends for a point and a range."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    view, _ = _view()
    state = _state(view.to_html(plotly_js="cdn"))
    source = (
        resource_files("hypermri.visualization")
        .joinpath("browser", "snapshot.js")
        .read_text(encoding="utf-8")
    )
    # Everything but the call that starts the viewer on a page.
    functions = source[: source.rindex("render({")]
    body = f"""
    const model = snapshotModel({json.dumps(state)});
    const shown = () => [
      Array.from(new Float32Array(model.get("_time_block").buffer)),
      model.get("_time_course"),
    ];
    model.set("selection", {{ ...model.get("selection"), curve_index: 20 }});
    const point = shown();
    model.send({{ type: "time_course", range: [30.2, 25.9] }});
    const range = shown();
    model.set("selection", {{ ...model.get("selection"), curve_index: 40 }});
    const kept = shown();
    model.send({{ type: "time_course", range: null }});
    console.log(JSON.stringify([point, range, kept, shown()]));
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
    point, range_, kept, follow = json.loads(result.stdout)

    def python_course():
        means = np.frombuffer(bytes(view._time_block), dtype=np.float32)
        course = {k: view._time_course[k] for k in point[1]}
        return means, course

    # Float32 sums in another order than numpy's: rounding differences only.
    tolerance = {"rtol": 1e-6, "atol": 1e-6}
    view.selection = {**view.selection, "curve_index": 20}
    means, course = python_course()
    np.testing.assert_allclose(point[0], means, **tolerance)
    assert point[1] == course
    view.set_time_course_range(30.2, 25.9)
    means, course = python_course()
    np.testing.assert_allclose(range_[0], means, **tolerance)
    assert range_[1] == course and course["range"] == [26, 30]
    # A chosen range stays when the spectral point moves.
    assert kept == range_
    view.selection = {**view.selection, "curve_index": 40}
    view.set_time_course_range(None, None)
    means, course = python_course()
    np.testing.assert_allclose(follow[0], means, **tolerance)
    assert follow[1] == course and course["follows_point"] is True
