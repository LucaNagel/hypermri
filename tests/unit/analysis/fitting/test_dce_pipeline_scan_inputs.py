"""DCE pipelines accept a loaded scan or a DataArray and check the AIF early.

The scan is an invented stand-in exposing the attributes the pipeline reads
(``primary_data``, ``repetition_time_ms``, ``flipangle_deg``,
``frame_time_s``). The synthetic Tofts curve comes from the NaN-propagation
tests; scan and data paths must agree exactly because they share one
numerical path.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from hypermri.analysis.dce import pipeline
from hypermri.analysis.dce.preprocessing import _resolve_dce_scan_inputs
from hypermri.analysis.dce.renal import run_renal_dce_pipeline
from tests.unit.analysis.fitting.test_dce_nan_propagation import (
    _make_synthetic_tofts_inputs,
)


def _scan(synthetic):
    return SimpleNamespace(
        primary_data=synthetic["dce"],
        repetition_time_ms=synthetic["tr_s"] * 1000.0,
        flipangle_deg=synthetic["fa_deg"],
        frame_time_s=synthetic["times_s"],
    )


def _common(synthetic):
    return {
        "aif_signal_concentration": synthetic["aif_concentration"],
        "fit_params_tofts": {"model_mode": "1comp", "n_precontrast": 2},
        "fitted_t1": synthetic["fitted_t1"],
        "use_multiprocessing": False,
        "fit_type": "tofts",
    }


def test_scan_input_matches_data_with_explicit_acquisition_parameters():
    synthetic = _make_synthetic_tofts_inputs()
    from_scan = pipeline.run_dce_pipeline(
        dce_scan=_scan(synthetic), **_common(synthetic)
    )
    from_data = pipeline.run_dce_pipeline(
        dce_data=synthetic["dce"],
        tr_s=synthetic["tr_s"],
        fa_deg=synthetic["fa_deg"],
        time_points_s=synthetic["times_s"],
        **_common(synthetic),
    )
    xr.testing.assert_identical(from_scan["Ktrans_1comp"], from_data["Ktrans_1comp"])
    assert from_scan.attrs["tr_s"] == pytest.approx(synthetic["tr_s"])
    assert from_scan.attrs["fa_deg"] == synthetic["fa_deg"]
    assert from_scan.attrs["dce_input_source"] == "scan"
    assert from_data.attrs["dce_input_source"] == "data"


def test_explicit_values_take_precedence_over_scan_values():
    synthetic = _make_synthetic_tofts_inputs()
    t1 = xr.DataArray([1.0], dims="inversion_idx")
    resolved = _resolve_dce_scan_inputs(
        dce_data=None,
        dce_scan=_scan(synthetic),
        t1_data=None,
        t1_scan=SimpleNamespace(primary_data=t1),
        tr_s=0.1,
        fa_deg=None,
        time_points_s=None,
        aif_times=np.arange(8.0) * 2,
    )
    assert resolved["dce_data"] is synthetic["dce"]
    assert resolved["t1_data"] is t1
    assert resolved["tr_s"] == 0.1
    assert resolved["fa_deg"] == synthetic["fa_deg"]
    # aif_times is the legacy time axis, so the scan's frame times stay unused.
    assert resolved["time_points_s"] is None


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({}, "exactly one DCE input"),
        ({"dce_data": "both", "dce_scan": "both"}, "exactly one DCE input"),
        ({"dce_scan": "scan", "t1_data": "t1", "t1_scan": "t1"}, "not both"),
    ],
)
def test_ambiguous_inputs_are_rejected(arguments, message):
    synthetic = _make_synthetic_tofts_inputs()
    values = {
        "both": synthetic["dce"],
        "scan": _scan(synthetic),
        "t1": synthetic["dce"],
    }
    resolved = {name: values[key] for name, key in arguments.items()}
    with pytest.raises(ValueError, match=message):
        pipeline.run_dce_pipeline(**resolved, **_common(synthetic))


def test_scan_without_reconstruction_is_rejected():
    synthetic = _make_synthetic_tofts_inputs()
    with pytest.raises(TypeError, match="dce_scan must be a loaded scan"):
        pipeline.run_dce_pipeline(
            dce_scan=SimpleNamespace(primary_data=None), **_common(synthetic)
        )


@pytest.mark.parametrize("runner", ["generic", "renal"])
@pytest.mark.parametrize("argument", ["dce_data", "t1_data"])
def test_scan_passed_as_data_names_the_scan_argument(monkeypatch, runner, argument):
    synthetic = _make_synthetic_tofts_inputs()

    def fail_t1_fit(*args, **kwargs):
        raise AssertionError("T1 must not be fitted for a rejected input")

    monkeypatch.setattr(pipeline, "align_t1_to_dce_grid", fail_t1_fit)
    run = pipeline.run_dce_pipeline if runner == "generic" else run_renal_dce_pipeline
    inputs = {"dce_data": synthetic["dce"], "t1_data": synthetic["dce"]}
    inputs[argument] = _scan(synthetic)
    scan_argument = argument.replace("_data", "_scan")
    with pytest.raises(TypeError, match=f"pass it as {scan_argument}=scan"):
        run(
            **inputs,
            aif_signal_concentration=synthetic["aif_concentration"],
            fit_type="tofts",
            use_multiprocessing=False,
        )


def test_non_array_data_is_rejected_without_scan_hint():
    synthetic = _make_synthetic_tofts_inputs()
    with pytest.raises(TypeError, match="dce_data must be an xarray.DataArray; got"):
        pipeline.run_dce_pipeline(
            dce_data=synthetic["dce"].values, **_common(synthetic)
        )


@pytest.mark.parametrize("runner", ["generic", "renal"])
def test_missing_aif_is_reported_before_the_t1_fit(monkeypatch, runner):
    synthetic = _make_synthetic_tofts_inputs()

    def fail_t1_fit(*args, **kwargs):
        raise AssertionError("T1 must not be fitted without an AIF")

    monkeypatch.setattr(pipeline, "align_t1_to_dce_grid", fail_t1_fit)
    run = pipeline.run_dce_pipeline if runner == "generic" else run_renal_dce_pipeline
    with pytest.raises(ValueError, match="fit_type='tofts' needs an arterial input"):
        run(
            dce_scan=_scan(synthetic),
            t1_data=synthetic["dce"],
            fit_type="tofts",
            use_multiprocessing=False,
        )


def test_complex_signal_is_fitted_as_its_magnitude():
    """A phase rotation must not change the fit: only the magnitude is used."""
    synthetic = _make_synthetic_tofts_inputs()
    real = synthetic["dce"]
    phase = np.exp(1j * np.linspace(0.3, 2.8, real.sizes["repetition_idx"]))
    complex_data = (real * phase).astype(np.complex64).assign_attrs(units="a.u.")
    before = complex_data.copy(deep=True)
    options = {
        "tr_s": synthetic["tr_s"],
        "fa_deg": synthetic["fa_deg"],
        "time_points_s": synthetic["times_s"],
        **_common(synthetic),
    }
    from_complex = pipeline.run_dce_pipeline(dce_data=complex_data, **options)
    from_magnitude = pipeline.run_dce_pipeline(dce_data=np.abs(complex_data), **options)
    xr.testing.assert_identical(
        from_complex["Ktrans_1comp"], from_magnitude["Ktrans_1comp"]
    )
    assert not np.iscomplexobj(from_complex["s0_map"])
    assert from_complex.attrs["dce_signal_was_complex"] is True
    assert from_magnitude.attrs["dce_signal_was_complex"] is False
    xr.testing.assert_identical(complex_data, before)


def test_signal_magnitude_keeps_labels_and_returns_real_input_unchanged():
    from hypermri.analysis.dce.preprocessing import _dce_signal_magnitude

    data = xr.DataArray(
        np.array([3 + 4j, -5 + 0j], dtype=np.complex64),
        dims="repetition_idx",
        coords={"repetition_idx": [4, 7]},
        name="dce",
        attrs={"repetition_time_ms": 5.0},
    )
    magnitude = _dce_signal_magnitude(data)
    np.testing.assert_allclose(magnitude.values, [5.0, 5.0])
    assert magnitude.dtype == np.float32
    assert magnitude.name == "dce" and magnitude.attrs == data.attrs
    assert list(magnitude["repetition_idx"].values) == [4, 7]
    real = np.abs(data)
    assert _dce_signal_magnitude(real) is real
