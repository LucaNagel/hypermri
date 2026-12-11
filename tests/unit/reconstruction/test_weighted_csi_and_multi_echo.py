"""Density-weighted CSI positions and multi-echo bSSFP echo loops and times.

All handlers and samples are invented: a 3 x 2 CSI matrix with signed steps
``[0, -1, 1]`` and ``[0, -1]`` (positions ``[1, 0, 2]`` and ``[1, 0]``), and a
4 x 2 bSSFP matrix with three echoes, and a 4 x 4 x 2 3D bSSFP matrix with
three echoes read after each RF pulse. No scanner data or metadata are used.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from hypermri.reconstruction.csi_raw import sort_csi_encoding_grid
from hypermri.reconstruction.strategies.bruker.bssfp import (
    BrukerBssfpRawRecoStrategy,
    echo_image_times_s,
    movie_echo_times_s,
    multi_echo_times_s,
    sort_movie_echo_kspace,
)
from hypermri.reconstruction.strategies.bruker.csi import BrukerCsiRecoStrategy
from hypermri.sequence_mapping import method_name_to_sequence_id
from hypermri.sequences.BSSFP import BSSFP

WEIGHTED = "<User:ssfpCSI>"
MULTI_ECHO = "<User:nmrsuFISP_H2_Fb>"
STOCK_READ = [1, 0, 2, 1, 0, 2]
STOCK_PHASE = [1, 1, 1, 0, 0, 0]


def _csi_handler(average_list):
    values = {
        "Method": WEIGHTED,
        "PVM_Matrix": np.array([3, 2]),
        "PVM_EncOrder": ["LINEAR_ENC", "LINEAR_ENC"],
        "PVM_EncSteps0": np.array([0, -1, 1]),
        "PVM_EncSteps1": np.array([0, -1]),
        "AverageList": average_list,
    }
    return SimpleNamespace(method=values, method_parameter=values.__getitem__)


def test_weighted_method_repeats_each_position_by_average_list():
    counts = [1, 3, 2, 1, 1, 2]
    _, read, phase = BrukerCsiRecoStrategy().get_phase_encoding_order(
        _csi_handler(np.array(counts))
    )
    np.testing.assert_array_equal(read, np.repeat(STOCK_READ, counts))
    np.testing.assert_array_equal(phase, np.repeat(STOCK_PHASE, counts))


@pytest.mark.parametrize(
    "bad", [[1, 1, 1], [1, 0, 1, 1, 1, 1], [1, 1.5, 1, 1, 1, 1], [1, -2, 1, 1, 1, 1]]
)
def test_invalid_average_list_names_the_method(bad):
    with pytest.raises(ValueError, match="AverageList") as error:
        BrukerCsiRecoStrategy().get_phase_encoding_order(_csi_handler(np.array(bad)))
    assert WEIGHTED in str(error.value)


def _repeated_payload():
    """Two FIDs at position (0, 0) with values 1 and 3, one at (1, 0) with 5."""
    payload = np.array([1.0, 3.0, 5.0], dtype=complex).reshape(1, 1, 3, 1, 1)
    return payload, [0, 0, 1], [0, 0, 0]


def test_repeated_positions_are_averaged_by_default_and_summed_on_request():
    payload, read, phase = _repeated_payload()
    mean, mean_counts = sort_csi_encoding_grid(payload, read, phase, (2, 1))
    total, total_counts = sort_csi_encoding_grid(
        payload, read, phase, (2, 1), repeated_positions="sum"
    )
    np.testing.assert_allclose(mean.squeeze(), [2.0, 5.0])
    np.testing.assert_allclose(total.squeeze(), [4.0, 5.0])
    np.testing.assert_array_equal(mean_counts.squeeze(), [2, 1])
    np.testing.assert_array_equal(total_counts.squeeze(), [2, 1])
    np.testing.assert_array_equal(payload.squeeze(), [1.0, 3.0, 5.0])


def test_unknown_repeated_position_rule_is_rejected():
    payload, read, phase = _repeated_payload()
    with pytest.raises(ValueError, match="repeated_positions"):
        sort_csi_encoding_grid(
            payload, read, phase, (2, 1), repeated_positions="median"
        )


def test_strategy_accepts_the_option_and_rejects_bad_values_before_reading():
    strategy = BrukerCsiRecoStrategy()
    assert "repeated_positions" in strategy.accepted_options
    unread = SimpleNamespace()
    with pytest.raises(ValueError, match="repeated_positions"):
        strategy.sort_kspace(unread, repeated_positions="median")


def test_weighted_and_multi_echo_methods_keep_their_sequence_ids():
    assert method_name_to_sequence_id(WEIGHTED) == "csi"
    assert method_name_to_sequence_id(MULTI_ECHO) == "bssfp"


def test_echo_times_are_returned_in_seconds():
    times = multi_echo_times_s({"DelayArrayForTE": [1.5, 3.0, 4.5]}, 3)
    np.testing.assert_allclose(times, [0.0015, 0.003, 0.0045])


@pytest.mark.parametrize(
    "delays", [[1.5, 3.0], [1.5, 1.5, 3.0], [0.0, 1.0, 2.0], [1.0, np.nan, 2.0]]
)
def test_inconsistent_echo_times_are_rejected(delays):
    with pytest.raises(ValueError, match="DelayArrayForTE"):
        multi_echo_times_s({"DelayArrayForTE": delays}, 3)


MOVIE_ECHO = "<User:fisp_me_backup>"


def test_movie_frame_echo_times_follow_echo_time_and_spacing():
    method = {
        "Method": MOVIE_ECHO,
        "PVM_NMovieFrames": 4,
        "PVM_EchoTime": 1.7,
        "EchoSpacing": 1.3,
    }
    np.testing.assert_allclose(
        movie_echo_times_s(method), [0.0017, 0.003, 0.0043, 0.0056], atol=1e-15
    )
    assert method_name_to_sequence_id(MOVIE_ECHO) == "bssfp"


def test_other_methods_have_no_movie_frame_echo_times():
    method = {"Method": "<Bruker:FISP>", "PVM_NMovieFrames": 4, "EchoSpacing": 1.3}
    assert movie_echo_times_s(method) is None


@pytest.mark.parametrize(
    "parameters",
    [
        {"PVM_NMovieFrames": 0, "PVM_EchoTime": 1.7, "EchoSpacing": 1.3},
        {"PVM_NMovieFrames": 4, "EchoSpacing": 1.3},
        {"PVM_NMovieFrames": 4, "PVM_EchoTime": 1.7, "EchoSpacing": 0.0},
        {"PVM_NMovieFrames": 4, "PVM_EchoTime": np.nan, "EchoSpacing": 1.3},
    ],
)
def test_incomplete_movie_frame_echo_parameters_are_rejected(parameters):
    with pytest.raises(ValueError, match="PVM_NMovieFrames"):
        movie_echo_times_s({"Method": MOVIE_ECHO, **parameters})


ECHO_IMAGES = "<User:me_bssfp_jakob>"


def test_echo_image_times_follow_echo_time_and_spacing():
    method = {
        "Method": ECHO_IMAGES,
        "PVM_NEchoImages": 3,
        "PVM_EchoTime": 0.5,
        "EchoSpacing": 2.0,
    }
    np.testing.assert_allclose(
        echo_image_times_s(method), [0.0005, 0.0025, 0.0045], atol=1e-15
    )
    assert method_name_to_sequence_id(ECHO_IMAGES) == "bssfp"
    # Movie-frame echoes are counted by another parameter.
    assert echo_image_times_s({**method, "Method": MOVIE_ECHO}) is None
    assert movie_echo_times_s(method) is None


def test_incomplete_echo_image_parameters_are_rejected():
    method = {"Method": ECHO_IMAGES, "PVM_EchoTime": 0.5, "EchoSpacing": 2.0}
    with pytest.raises(ValueError, match="PVM_NEchoImages"):
        echo_image_times_s(method)


def _multi_echo_handler(monkeypatch, *, n_slices=1):
    """Patch the reader to return three echoes labelled 1, 2 and 3."""
    raw = np.zeros((4, 2, 3, 1, 1), dtype=complex)
    raw[:, :, :, 0, 0] = np.arange(1, 4)
    monkeypatch.setattr(
        "hypermri.reconstruction.strategies.bruker.bssfp.Dataset",
        lambda path: SimpleNamespace(data=raw),
    )
    monkeypatch.setattr(
        BrukerBssfpRawRecoStrategy,
        "_finish_reconstruction",
        lambda self, h, k, dims, **kw: xr.DataArray(k, dims=dims),
    )
    method = {
        "Method": MULTI_ECHO,
        "PVM_EncSteps1": [-1, 0],
        "PVM_NMovieFrames": 1,
        "DelayArrayForTE": [1.0, 2.0, 3.0],
    }
    return SimpleNamespace(
        path=".",
        matrix=np.array([4, 2, 1]),
        n_slices=n_slices,
        spatial_dimension="2D",
        method=method,
        acqp={"ACQ_obj_order": [0, 1, 2]},
    )


def test_multi_echo_objects_become_echo_times(monkeypatch, tmp_path):
    handler = _multi_echo_handler(monkeypatch)
    (tmp_path / "fid").write_bytes(b"x")
    handler.path = tmp_path
    image = BrukerBssfpRawRecoStrategy().reconstruct(handler)
    assert "echo_idx" in image.dims and "acquisition_idx" not in image.dims
    np.testing.assert_allclose(image.echo_idx, [0.001, 0.002, 0.003])
    assert image.echo_idx.attrs["unit"] == "s"
    np.testing.assert_array_equal(
        image.isel(read_idx=0, phase_idx=0).squeeze(), [1, 2, 3]
    )


def test_multi_echo_with_several_slices_is_refused(monkeypatch, tmp_path):
    handler = _multi_echo_handler(monkeypatch, n_slices=3)
    (tmp_path / "fid").write_bytes(b"x")
    handler.path = tmp_path
    with pytest.raises(ValueError, match="seq2d"):
        BrukerBssfpRawRecoStrategy().reconstruct(handler)


def test_bssfp_counts_echoes_from_the_echo_delays():
    method = {"Method": MULTI_ECHO, "DelayArrayForTE": [1.0, 2.0, 3.0, 4.0, 5.0]}
    handler = SimpleNamespace(method=method, method_parameter=method.__getitem__)
    scan = BSSFP.__new__(BSSFP)
    scan.handler = handler
    assert scan.get_nechoes() == 5


# 3D multi-echo bSSFP: matrix 4 (read) x 4 (phase) x 2 (partition), three
# echoes, two repetitions. Phase fractions k / 2 with k in [-2, 1], partition
# fractions k / 1 with k in [-1, 0]. The list order is shuffled so that a
# reconstruction that ignored the lists would place the lines elsewhere.
MATRIX_3D = (4, 4, 2)
PHASE_STEPS = [0, -2, 1, -1, 1, 0, -1, -2]
PARTITION_STEPS = [-1, 0, 0, -1, -1, 0, 0, -1]
PHASE_FRACTIONS = [k / 2 for k in PHASE_STEPS]
PARTITION_FRACTIONS = [float(k) for k in PARTITION_STEPS]


def _movie_echo_samples(padding=0):
    """Return fid samples whose value encodes (repetition, line, echo, read)."""
    readouts = np.zeros((2, 8, 3, 4 + padding), dtype=complex)
    for rep in range(2):
        for line in range(8):
            for echo in range(3):
                readouts[rep, line, echo, :4] = (
                    1000 * rep + 100 * line + 10 * echo + np.arange(4)
                )
    return readouts.reshape(-1)


def test_movie_echo_lines_follow_the_phase_lists_with_echoes_innermost():
    kspace = sort_movie_echo_kspace(
        _movie_echo_samples(padding=4),
        PHASE_FRACTIONS,
        PARTITION_FRACTIONS,
        matrix=MATRIX_3D,
        n_echoes=3,
        n_repetitions=2,
        samples_per_readout=8,
    )
    assert kspace.shape == (4, 4, 2, 3, 2)
    for line, (k1, k2) in enumerate(zip(PHASE_STEPS, PARTITION_STEPS, strict=True)):
        for echo in range(3):
            for rep in range(2):
                np.testing.assert_array_equal(
                    kspace[:, k1 + 2, k2 + 1, echo, rep],
                    1000 * rep + 100 * line + 10 * echo + np.arange(4),
                )


@pytest.mark.parametrize(
    ("phase", "partition", "match"),
    [
        (PHASE_FRACTIONS[:-1], PARTITION_FRACTIONS[:-1], "one entry per"),
        ([0.0] * 8, PARTITION_FRACTIONS, "twice"),
        ([0.25] + PHASE_FRACTIONS[1:], PARTITION_FRACTIONS, "ACQ_spatial_phase_1"),
        (PHASE_FRACTIONS, [1.0] + PARTITION_FRACTIONS[1:], "ACQ_spatial_phase_2"),
    ],
)
def test_invalid_movie_echo_phase_lists_are_rejected(phase, partition, match):
    with pytest.raises(ValueError, match=match):
        sort_movie_echo_kspace(
            _movie_echo_samples(),
            phase,
            partition,
            matrix=MATRIX_3D,
            n_echoes=3,
            n_repetitions=2,
            samples_per_readout=4,
        )


def test_movie_echo_fid_size_must_match_the_loops():
    with pytest.raises(ValueError, match="does not match the declared loops"):
        sort_movie_echo_kspace(
            _movie_echo_samples()[:-1],
            PHASE_FRACTIONS,
            PARTITION_FRACTIONS,
            matrix=MATRIX_3D,
            n_echoes=3,
            n_repetitions=2,
            samples_per_readout=4,
        )


def _movie_echo_handler(samples, **method_changes):
    method = {
        "Method": MOVIE_ECHO,
        "PVM_EncMatrix": list(MATRIX_3D),
        "PVM_EncNReceivers": 1,
        "PVM_NMovieFrames": 3,
        "PVM_EchoTime": 1.5,
        "EchoSpacing": 1.0,
        **method_changes,
    }
    acqp = {
        "ACQ_size": [8, 4, 2],
        "NR": 2,
        "GO_block_size": "Standard_KBlock_Format",
        "GO_raw_data_format": "GO_32BIT_SGN_INT",
        "BYTORDA": "little",
        "ACQ_spatial_phase_1": PHASE_FRACTIONS,
        "ACQ_spatial_phase_2": PARTITION_FRACTIONS,
    }
    return SimpleNamespace(
        matrix=np.array(MATRIX_3D),
        spatial_dimension="3D",
        method=method,
        acqp=acqp,
        load_fid_file=lambda: samples.copy(),
    )


def test_3d_movie_echo_scan_is_transformed_in_three_dimensions(monkeypatch):
    """Each readout of 4 int32 pairs is padded to a 1024-byte block."""
    captured = {}

    def finish(self, handler, kspace, dims, **kw):
        captured.update(kw, kspace=kspace)
        return xr.DataArray(kspace, dims=dims)

    monkeypatch.setattr(BrukerBssfpRawRecoStrategy, "_finish_reconstruction", finish)
    samples = _movie_echo_samples(padding=124)
    handler = _movie_echo_handler(samples)
    image = BrukerBssfpRawRecoStrategy().reconstruct(handler)

    assert image.dims == (
        "read_idx",
        "phase_idx",
        "slice_idx",
        "echo_idx",
        "repetition_idx",
        "channel_idx",
    )
    assert captured["spatial_dims"] == ("read_idx", "phase_idx", "slice_idx")
    np.testing.assert_allclose(image.echo_idx, [0.0015, 0.0025, 0.0035], atol=1e-15)
    assert image.echo_idx.attrs["unit"] == "s"
    np.testing.assert_array_equal(
        image.isel(phase_idx=2, slice_idx=0, echo_idx=1, repetition_idx=1).squeeze(),
        1000 + 10 + np.arange(4),
    )
    np.testing.assert_array_equal(handler.load_fid_file(), samples)


def test_3d_movie_echo_reconstruction_is_repeatable(monkeypatch):
    """Without FOV shift the finisher only transforms; no geometry is needed."""
    monkeypatch.setattr(
        "hypermri.reconstruction.strategies.bruker.cartesian._attach_image_geometry",
        lambda data, handler: data,
    )
    samples = _movie_echo_samples(padding=124)
    handler = _movie_echo_handler(samples)
    strategy = BrukerBssfpRawRecoStrategy()
    options = {"shift_xarray": False, "append_parameters": False}
    first = strategy.reconstruct(handler, **options)
    second = strategy.reconstruct(handler, **options)
    xr.testing.assert_identical(first, second)
    assert first.dtype == np.complex64


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"PVM_EncMatrix": [4, 2, 2]}, "fully sampled"),
        ({"PVM_EncNReceivers": 2}, "one receiver"),
        ({"EchoSpacing": None}, "EchoSpacing"),
    ],
)
def test_unsupported_3d_movie_echo_scans_are_refused(changes, match):
    handler = _movie_echo_handler(_movie_echo_samples(padding=124), **changes)
    with pytest.raises(ValueError, match=match):
        BrukerBssfpRawRecoStrategy().reconstruct(handler)


def test_2d_movie_echo_scans_are_refused():
    handler = _movie_echo_handler(_movie_echo_samples(padding=124))
    handler.spatial_dimension = "2D"
    with pytest.raises(ValueError, match="seq2d"):
        BrukerBssfpRawRecoStrategy().reconstruct(handler)
