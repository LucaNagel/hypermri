"""Check how ``MGE`` reads its echo timing and reference frequency.

The scans are the synthetic series of ``synthetic_flash_scan`` with an
invented MGE ``method`` file: three echoes at 2, 4 and 6 ms and a 0-ppm
reference frequency of 75.4 MHz (13C at 7 T). The expected values follow
from these numbers, not from the implementation.
"""

import numpy as np
import pytest

from hypermri.sequences.MGE import MGE
from hypermri.vendors.bruker import BrukerHandler

ECHO_TIMES_MS = [2.0, 4.0, 6.0]


def _mge(scan, write_paravision_parameters, parameters):
    write_paravision_parameters(
        scan / "method", {"Method": "<Bruker:MGE>", **parameters}
    )
    return MGE(BrukerHandler(scan, log_mode="error"), load_data="lazy")


def test_echo_times_and_ppm_bandwidth_follow_the_method_file(
    synthetic_flash_scan, write_paravision_parameters
):
    mge = _mge(
        synthetic_flash_scan,
        write_paravision_parameters,
        {"EffectiveTE": ECHO_TIMES_MS, "PVM_FrqRef": [75.4, 0.0]},
    )

    np.testing.assert_allclose(mge.TEs, ECHO_TIMES_MS)
    # Echo spacing 2 ms gives 500 Hz; 500 Hz / 75.4 MHz = 6.631 ppm.
    assert mge.bandwidth_hz == pytest.approx(500.0)
    assert mge.bandwidth_ppm == pytest.approx(500.0 / 75.4)


def test_ppm_bandwidth_is_unknown_without_reference_frequency(
    synthetic_flash_scan, write_paravision_parameters
):
    mge = _mge(
        synthetic_flash_scan,
        write_paravision_parameters,
        {"EffectiveTE": ECHO_TIMES_MS},
    )

    assert mge.bandwidth_ppm is None


def test_missing_echo_times_name_the_parameter_and_scan(
    synthetic_flash_scan, write_paravision_parameters
):
    with pytest.raises(KeyError) as error:
        _mge(synthetic_flash_scan, write_paravision_parameters, {})

    # KeyError.__str__ quotes its argument and doubles Windows backslashes.
    message = error.value.args[0]
    assert "'EffectiveTE'" in message
    assert str(synthetic_flash_scan) in message


def _echo_reconstruction():
    """Imaging-layout MGE result: one voxel, three echoes at 2, 4 and 6 ms."""
    import xarray as xr

    from hypermri.reconstruction.layout import to_imaging_layout

    data = xr.DataArray(
        np.array([1.0, 0.5, 0.25], dtype=np.complex64).reshape(1, 1, 1, 3),
        dims=("read_idx", "phase_idx", "slice_idx", "echo_idx"),
        coords={
            "echo_idx": ("echo_idx", np.array(ECHO_TIMES_MS) / 1000, {"unit": "s"})
        },
    )
    return to_imaging_layout(data)


def test_echoes_as_fid_gives_spectra_and_echo_data_give_echo_curves(
    synthetic_flash_scan, write_paravision_parameters
):
    """The plotter shows echo_idx data as an echo curve, the FID as a spectrum."""
    from hypermri.visualization.scan_view.data_choice import _has_spectrum
    from hypermri.visualization.view_dimensions import default_curve_dim

    mge = _mge(
        synthetic_flash_scan,
        write_paravision_parameters,
        {"EffectiveTE": ECHO_TIMES_MS, "PVM_FrqRef": [75.4, 0.0]},
    )
    echoes = _echo_reconstruction()

    fid = mge.echoes_as_fid(echoes)

    np.testing.assert_allclose(fid.acquisition_time_s, [2e-3, 4e-3, 6e-3])
    # 2 ms echo spacing: 500 Hz bandwidth in three points.
    np.testing.assert_allclose(fid.freq_axis_hz, [-500 / 3, 0.0, 500 / 3])
    assert mge.echoes_as_fid(fid) is fid
    assert _has_spectrum(fid)
    assert not _has_spectrum(echoes)
    assert default_curve_dim(echoes, ("read_idx", "phase_idx")) == "echo_idx"


def test_loaded_echo_data_serve_the_spectroscopy_helpers_without_loading(
    synthetic_flash_scan, write_paravision_parameters
):
    mge = _mge(
        synthetic_flash_scan,
        write_paravision_parameters,
        {"EffectiveTE": ECHO_TIMES_MS, "PVM_FrqRef": [75.4, 0.0]},
    )
    assert mge._loaded_spectroscopy_data() is None

    mge._data = _echo_reconstruction()

    loaded = mge._loaded_spectroscopy_data()
    assert loaded.sizes["acquisition_idx"] == 3
    assert "echo_idx" in mge._data.dims
