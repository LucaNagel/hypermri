"""Read the model of a fit result, including results saved by older versions."""

import warnings

import numpy as np
import pytest
import xarray as xr

from hypermri.analysis.fitting import api
from hypermri.analysis.fitting.registry import result_model

# Result names written to attrs["model_name"] up to v0.2.0, with the model
# that replaces each of them in attrs["model"].
_OLD_RESULT_NAMES = {
    "monoexponential_adc": "adc",
    "biexponential_adc": "adc_biexp",
    "t1_inversion_recovery": "t1",
    "monoexponential_t2": "t2",
    "b1_sinusoidal": "b1",
    "ideal": "ideal",
    "FID": "fid_pseudo_inv",
    "patlak": "patlak",
    "tofts_model": "tofts",
    "sourbron_separable_compartment": "sourbron",
    "2c_irf": "2c_irf",
    "empirical_log_logistic": "empirical_log_logistic",
}


def test_result_model_reads_model_attribute_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert result_model({"model": "t2", "model_name": "FID"}) == "t2"


def test_result_model_is_none_without_model_attributes():
    assert result_model({"dynamic_dim": "echo_idx"}) is None


@pytest.mark.parametrize(("old_name", "model"), _OLD_RESULT_NAMES.items())
def test_result_model_translates_old_result_names_with_warning(old_name, model):
    with pytest.warns(DeprecationWarning, match=r"model_name=.*v0\.5\.0"):
        assert result_model({"model_name": old_name}) == model


def test_result_model_keeps_unknown_old_names_for_the_caller_to_reject():
    with pytest.warns(DeprecationWarning):
        assert result_model({"model_name": "invented"}) == "invented"


def _t1_result(**attrs):
    """Return a known T1 result over four inversion times in ms."""
    inversion_times_ms = np.array([120.0, 400.0, 900.0, 1500.0])
    result = xr.Dataset(
        {
            "t1": ("read_idx", np.array([800.0, 1200.0])),
            "A": ("read_idx", np.array([2.0, 1.0])),
            "B": ("read_idx", np.array([0.1, 0.0])),
        },
        coords={"inversion_idx": inversion_times_ms},
        attrs={"dynamic_dim": "inversion_idx", **attrs},
    )
    result["inversion_times_ms"] = ("inversion_idx", inversion_times_ms)
    return result


def test_old_quantitative_result_reconstructs_like_new_one_and_warns_once():
    expected = api.reconstruct_fit(_t1_result(model="t1"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        old = api.reconstruct_fit(_t1_result(model_name="t1_inversion_recovery"))
    assert [w.category for w in caught] == [DeprecationWarning]
    xr.testing.assert_identical(old, expected)


def test_result_without_model_is_rejected_by_reconstruct_fit():
    with pytest.raises(KeyError, match="model"):
        api.reconstruct_fit(_t1_result())
    with pytest.raises(NotImplementedError, match="attrs\\['model'\\]"):
        _t1_result().hp.reconstruct()
