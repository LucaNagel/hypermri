"""Tests of the documentation snapshot script."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_docs_snapshots.py"


@pytest.fixture
def snapshots():
    spec = importlib.util.spec_from_file_location("build_docs_snapshots", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_saved_views_leave_out_the_animal_name_and_id(snapshots, tmp_path):
    saved = {}

    def make_view(study):
        view = SimpleNamespace(
            _parameters=[
                {"name": "subject_name", "value": "animal"},
                {"name": "subject_id", "value": "animal"},
                {"name": "flipangle_deg", "value": "4"},
            ]
        )
        view.to_html = lambda path, plotly_js: saved.update(
            {path.name: [row["name"] for row in view._parameters]}
        )
        return view

    snapshots._write_views(None, {"scan": make_view}, tmp_path / "views")

    assert saved == {"scan.html": ["flipangle_deg"]}


def test_parameter_table_of_a_real_view_is_filtered(snapshots):
    import numpy as np
    import xarray as xr

    from hypermri.visualization.scan_view import plot_scan

    image = xr.DataArray(np.ones((4, 4)), dims=("read_idx", "phase_idx"))
    view = plot_scan(image)
    view._parameters = [
        {"name": "subject_id", "value": "animal"},
        {"name": "flipangle_deg", "value": "4"},
    ]

    snapshots.remove_identifiers(view)

    assert [row["name"] for row in view._parameters] == ["flipangle_deg"]


def test_example_views_belong_to_registered_datasets(snapshots, tmp_path):
    from hypermri.datasets import list_datasets

    assert set(snapshots.EXAMPLE_VIEWS) <= set(list_datasets())
    assert set(snapshots.EXAMPLE_VIEWS["hp_pyruvate_phip_rat_kidney"]) == {
        "phip_nspect_t2",
        "phip_nspect_fit",
        "phip_stacked_fit",
    }
    with pytest.raises(KeyError):
        snapshots.build_example_views("unknown_dataset", tmp_path)
    with pytest.raises(KeyError, match="not views of"):
        snapshots.build_example_views(
            "hp_pyruvate_phip_rat_kidney", tmp_path, skip={"unknown_view"}
        )


def test_skipped_example_view_is_not_computed(snapshots, monkeypatch, tmp_path):
    """Read the Docs leaves out the view that fits the four PHIP shots."""
    import hypermri
    import hypermri.datasets

    monkeypatch.setattr(hypermri.datasets, "fetch_example_data", lambda *a, **k: "p")
    monkeypatch.setattr(hypermri, "Study", lambda *a, **k: "study")
    written = {}
    monkeypatch.setattr(
        snapshots, "_write_views", lambda study, views, output: written.update(views)
    )

    snapshots.build_example_views(
        "hp_pyruvate_phip_rat_kidney", tmp_path, skip={"phip_stacked_fit"}
    )

    assert set(written) == {"phip_nspect_t2", "phip_nspect_fit"}
