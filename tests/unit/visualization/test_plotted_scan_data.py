"""Which data a plot shows for a scan whose raw reconstruction fails.

All arrays are small invented images; no scan is read. The raw failure is a
synthetic ``ReconstructionError`` raised by the lazy loader.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from hypermri.exceptions import ReconstructionError
from hypermri.mixins import StandardizedDataArrayMixin
from hypermri.visualization.data_sources import plotted_scan_data

pytest.importorskip("anywidget")
from hypermri.visualization.scan_view import plot_scan  # noqa: E402

IMAGE_SIZES = {"read_idx": 8, "phase_idx": 6, "slice_idx": 3}


def _image(n_frames: int = 1) -> xr.DataArray:
    """Invented image whose value encodes read, phase, slice and frame index."""
    sizes = {**IMAGE_SIZES, "acquisition_idx": n_frames}
    grids = np.meshgrid(*(np.arange(n) for n in sizes.values()), indexing="ij")
    values = 1 + sum(w * g for w, g in zip((1, 10, 100, 1000), grids, strict=True))
    return xr.DataArray(values.astype(np.float32), dims=tuple(sizes))


class _Scan(StandardizedDataArrayMixin):
    """Scan whose raw loader raises or returns ``raw`` and counts its calls."""

    is_spectroscopic = False

    def __init__(self, raw=None, scanner=None, scanner_error=None):
        super().__init__()
        self.raw = raw
        self.scanner = scanner
        self.scanner_error = scanner_error
        self.calls = []

    def _load_data(self):
        self.calls.append("data")
        if isinstance(self.raw, Exception):
            raise self.raw
        return self.raw

    def _load_scanner_data(self):
        self.calls.append("scanner_data")
        if self.scanner_error is not None:
            raise self.scanner_error
        return self.scanner


def test_plotted_scan_data_prefers_the_raw_reconstruction():
    raw, scanner = _image(), _image() + 1
    scan = _Scan(raw=raw, scanner=scanner)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert plotted_scan_data(scan, "plot_scan") is raw
    assert scan.calls == ["data"]


def test_plotted_scan_data_shows_scanner_data_after_a_raw_failure_with_a_warning():
    scanner = _image()
    scan = _Scan(raw=ReconstructionError("synthetic 3D layout"), scanner=scanner)

    for _ in range(2):
        with pytest.warns(UserWarning, match="plot_scan: .*synthetic 3D layout"):
            assert plotted_scan_data(scan, "plot_scan") is scanner
    # The raw failure stays cached: the loader ran once and analysis code
    # reading primary_data still gets the failure.
    assert scan.calls == ["data", "scanner_data"]
    with pytest.raises(ReconstructionError, match="synthetic 3D layout"):
        _ = scan.primary_data


@pytest.mark.parametrize(
    "scanner, scanner_error",
    [(None, None), (None, OSError("synthetic missing 2dseq"))],
)
def test_plotted_scan_data_raises_the_raw_failure_without_scanner_data(
    scanner, scanner_error
):
    scan = _Scan(
        raw=ReconstructionError("synthetic raw failure"),
        scanner=scanner,
        scanner_error=scanner_error,
    )

    with pytest.raises(ReconstructionError, match="synthetic raw failure"):
        plotted_scan_data(scan, "plot_scan")


def test_plotted_scan_data_gives_none_for_objects_without_primary_data():
    assert plotted_scan_data(SimpleNamespace(), "plot_scan") is None


def test_plot_scan_shows_scanner_data_after_a_raw_failure():
    scanner = _image()
    scan = _Scan(raw=ReconstructionError("synthetic 3D layout"), scanner=scanner)

    with pytest.warns(UserWarning, match="scan.scanner_data"):
        view = plot_scan(scan)

    assert view._data is scanner
    assert view._curve_dim is None


def test_plot_scan_anatomy_shows_scanner_data_after_a_raw_failure():
    anatomy_scanner = _image()
    anatomy = _Scan(
        raw=ReconstructionError("synthetic anatomy failure"),
        scanner=anatomy_scanner,
    )

    with pytest.warns(UserWarning, match="synthetic anatomy failure"):
        view = plot_scan(_image(), anatomy=anatomy)

    with pytest.warns(UserWarning, match="synthetic anatomy failure"):
        assert view._model.get_anatomy_data() is anatomy_scanner


def test_image_frames_without_a_spectral_bandwidth_are_numbered():
    """Scanner images may keep several frames along acquisition_idx.

    An imaging context has no spectral bandwidth, so its frequency axis is
    empty; the curve over the five frames is then numbered 0..4 instead of
    failing with a zero-point axis.
    """
    frames = _image(n_frames=5)
    imaging_context = SimpleNamespace(
        bandwidth_hz=None,
        is_spectroscopic=False,
        get=lambda key, default=None: default,
    )

    view = plot_scan(frames, scan=imaging_context)

    assert view._curve_dim == "acquisition_idx"
    np.testing.assert_array_equal(view._curve_x, np.arange(5))
    block = np.frombuffer(view._block, dtype=np.float32).reshape(view._view["shape"])
    assert block.shape[2] == 5


def test_slice_change_after_choosing_a_frame_without_a_spectral_bandwidth():
    """Moving the slice slider keeps the chosen frame of an imaging scan.

    Choosing a frame stores its position on the numbered axis; the next
    slice must then select that frame by index instead of subtracting the
    position from the empty frequency axis of an imaging scan.
    """
    frames = _image(n_frames=5)
    imaging_context = SimpleNamespace(
        bandwidth_hz=None,
        is_spectroscopic=False,
        get=lambda key, default=None: default,
    )
    view = plot_scan(frames, scan=imaging_context)
    view.selection = {**view.selection, "curve_index": 3}
    controls = dict(view._controls)
    controls["indices"] = {**controls["indices"], "slice_idx": 1}

    view._controls = controls

    reference = plot_scan(frames, scan=imaging_context, slice_indices={"slice_idx": 1})
    block = np.frombuffer(view._block, dtype=np.float32)
    np.testing.assert_array_equal(
        block, np.frombuffer(reference._block, dtype=np.float32)
    )
    assert view.state.spectral.selected_spectral_index == 3
