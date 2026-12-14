"""Raw reconstruction for Bruker FISP/BSSFP movie and multi-echo acquisitions."""

from pathlib import Path

import numpy as np
from brukerapi.dataset import Dataset

from hypermri.reconstruction.axes import echo_axis_attrs
from hypermri.reconstruction.precision import parse_data_precision
from hypermri.utils.system.logging import init_default_logger

from ._storage import _raw_storage_dtype
from .cartesian import BrukerCartesianRawRecoStrategy

logger = init_default_logger(
    __name__, fstring="[%(levelname)s] %(name)s.%(funcName)s(): %(message)s "
)

# Multi-echo balanced-SSFP methods whose acquisition objects are echoes. The
# method parameter DelayArrayForTE lists one echo time in ms per object.
MULTI_ECHO_METHODS = frozenset({"<User:nmrsuFISP_H2_Fb>"})
# Multi-echo balanced-SSFP methods that count their echoes with
# PVM_NMovieFrames: every RF pulse is followed by PVM_NMovieFrames readouts
# of the same k-space line, and ParaVision stores these echoes in the
# FG_MOVIE frame group of 2dseq.
MOVIE_ECHO_METHODS = frozenset({"<User:fisp_me_backup>"})
# Multi-echo balanced-SSFP methods that count their echoes with
# PVM_NEchoImages and store them in the FG_ECHO frame group of 2dseq, which
# lists no echo times.
ECHO_IMAGE_METHODS = frozenset({"<User:me_bssfp_jakob>"})

# ParaVision reconstructs these scans in the standard Bruker loop order, with
# the phase-encoding lines inside each echo, while the pulse program reads all
# echoes of a line after each RF pulse. Its 2dseq frames therefore mix echoes.
MOVIE_ECHO_SCANNER_NOTE = (
    "ParaVision sorts the raw lines of this multi-echo bSSFP method in the "
    "wrong loop order, so each 2dseq echo frame mixes lines of several echoes. "
    "Use scan.reconstruct('raw') for echo-resolved images."
)


def multi_echo_times_s(method, n_echoes):
    """Return the echo times of a multi-echo bSSFP scan in seconds.

    Parameters
    ----------
    method : mapping
        Parsed Bruker ``method`` file. ``DelayArrayForTE`` holds one echo time
        in ms per acquired echo, in acquisition order.
    n_echoes : int
        Number of echoes the raw data hold (acquisition objects per slice).

    Returns
    -------
    numpy.ndarray
        Float64 echo times in s, shape ``(n_echoes,)``, strictly increasing.

    Raises
    ------
    ValueError
        If ``DelayArrayForTE`` is missing, has another length than
        ``n_echoes``, or is not finite, positive and strictly increasing.
    """
    values = method.get("DelayArrayForTE")
    times_ms = np.asarray([] if values is None else values, dtype=float).reshape(-1)
    if (
        times_ms.size != n_echoes
        or not np.all(np.isfinite(times_ms))
        or np.any(times_ms <= 0)
        or np.any(np.diff(times_ms) <= 0)
    ):
        raise ValueError(
            f"Multi-echo bSSFP method {method.get('Method')!r} needs "
            f"DelayArrayForTE with {n_echoes} positive, increasing echo times "
            f"in ms (one per acquired echo); got {times_ms.tolist()}."
        )
    return times_ms / 1000.0


def movie_echo_times_s(method):
    """Return the echo times of a bSSFP method that stores echoes as movie frames.

    The methods in ``MOVIE_ECHO_METHODS`` read every k-space line
    ``PVM_NMovieFrames`` times after each RF pulse. The method file lists only
    the first echo time ``PVM_EchoTime`` and the constant ``EchoSpacing``
    (both in ms), so echo ``k`` (counted from 0) is taken to lie at
    ``PVM_EchoTime + k * EchoSpacing``.

    Parameters
    ----------
    method : mapping
        Parsed Bruker ``method`` file. Not modified.

    Returns
    -------
    numpy.ndarray or None
        Float64 echo times in s, shape ``(PVM_NMovieFrames,)``, strictly
        increasing; None if ``method["Method"]`` is not in
        ``MOVIE_ECHO_METHODS``.

    Raises
    ------
    ValueError
        If ``PVM_NMovieFrames`` is not a positive integer or ``PVM_EchoTime``
        or ``EchoSpacing`` is missing, not finite or not positive.

    Examples
    --------
    >>> movie_echo_times_s({
    ...     "Method": "<User:fisp_me_backup>", "PVM_NMovieFrames": 3,
    ...     "PVM_EchoTime": 1.5, "EchoSpacing": 1.0,
    ... }).tolist()
    [0.0015, 0.0025, 0.0035]
    """
    if method.get("Method") not in MOVIE_ECHO_METHODS:
        return None
    return _echo_train_times_s(method, "PVM_NMovieFrames")


def echo_image_times_s(method):
    """Return the echo times of a bSSFP method that stores echoes as echo images.

    The methods in ``ECHO_IMAGE_METHODS`` read ``PVM_NEchoImages`` echoes
    after each RF pulse and ParaVision stores them in the ``FG_ECHO`` frame
    group of 2dseq. The method file lists only the first echo time
    ``PVM_EchoTime`` and the constant ``EchoSpacing`` (both in ms), so echo
    ``k`` (counted from 0) is taken to lie at ``PVM_EchoTime + k *
    EchoSpacing``.

    Parameters
    ----------
    method : mapping
        Parsed Bruker ``method`` file. Not modified.

    Returns
    -------
    numpy.ndarray or None
        Float64 echo times in s, shape ``(PVM_NEchoImages,)``, strictly
        increasing; None if ``method["Method"]`` is not in
        ``ECHO_IMAGE_METHODS``.

    Raises
    ------
    ValueError
        If ``PVM_NEchoImages`` is not a positive integer or ``PVM_EchoTime``
        or ``EchoSpacing`` is missing, not finite or not positive.

    Examples
    --------
    >>> echo_image_times_s({
    ...     "Method": "<User:me_bssfp_jakob>", "PVM_NEchoImages": 3,
    ...     "PVM_EchoTime": 0.5, "EchoSpacing": 2.0,
    ... }).tolist()
    [0.0005, 0.0025, 0.0045]
    """
    if method.get("Method") not in ECHO_IMAGE_METHODS:
        return None
    return _echo_train_times_s(method, "PVM_NEchoImages")


def _echo_train_times_s(method, count_parameter: str) -> np.ndarray:
    """Return ``PVM_EchoTime + k * EchoSpacing`` in s for the counted echoes."""
    try:
        n_echoes = int(np.asarray(method.get(count_parameter)).reshape(-1)[0])
        first_ms = float(np.asarray(method.get("PVM_EchoTime")).reshape(-1)[0])
        spacing_ms = float(np.asarray(method.get("EchoSpacing")).reshape(-1)[0])
    except (TypeError, ValueError, IndexError):
        n_echoes, first_ms, spacing_ms = 0, np.nan, np.nan
    if (
        n_echoes < 1
        or not (np.isfinite(first_ms) and np.isfinite(spacing_ms))
        or min(first_ms, spacing_ms) <= 0
    ):
        raise ValueError(
            f"Multi-echo bSSFP method {method.get('Method')!r} needs a positive "
            f"{count_parameter} (number of echoes) and positive PVM_EchoTime and "
            "EchoSpacing in ms; got "
            f"{method.get(count_parameter)!r}, {method.get('PVM_EchoTime')!r}, "
            f"{method.get('EchoSpacing')!r}."
        )
    return (first_ms + spacing_ms * np.arange(n_echoes)) / 1000.0


def _list_positions(fractions, size: int, parameter_name: str) -> np.ndarray:
    """Return matrix rows for Bruker phase-encoding fractions in [-1, 1)."""
    values = np.asarray(fractions, dtype=float).reshape(-1)
    positions = (values + 1.0) * size / 2.0
    rounded = np.rint(positions)
    if (
        values.size == 0
        or not np.all(np.isfinite(values))
        or not np.allclose(positions, rounded, atol=1e-6)
        or np.any(rounded < 0)
        or np.any(rounded >= size)
    ):
        raise ValueError(
            f"Invalid Bruker {parameter_name}: expected fractions k / ({size} / 2) "
            f"with integer k in [-{size // 2}, {size - size // 2 - 1}]."
        )
    return rounded.astype(int)


def sort_movie_echo_kspace(
    samples,
    phase1_fractions,
    phase2_fractions,
    *,
    matrix: tuple[int, int, int],
    n_echoes: int,
    n_repetitions: int,
    samples_per_readout: int,
):
    """Sort the readouts of a 3D multi-echo bSSFP scan into a k-space grid.

    The methods in ``MOVIE_ECHO_METHODS`` read every phase-encoding line
    ``n_echoes`` times after each RF pulse. The pulse program then advances
    the two phase-encoding lists ``ACQ_spatial_phase_1`` and
    ``ACQ_spatial_phase_2`` together, one entry per RF pulse, and repeats the
    volume ``n_repetitions`` times. The ``fid`` therefore holds, from the
    fastest to the slowest loop: read samples, echoes, list entries,
    repetitions. ParaVision's own reconstruction assumes the standard Bruker
    loop (``ACQ_phase_factor`` lines inside each echo) and mixes the echoes.

    Parameters
    ----------
    samples : numpy.ndarray
        One-dimensional complex samples of the ``fid`` in storage order,
        including the zero padding of each readout. Not modified.
    phase1_fractions, phase2_fractions : array_like
        ``ACQ_spatial_phase_1`` and ``ACQ_spatial_phase_2``: the phase
        encoding of each RF pulse as the fraction ``k / (N / 2)`` with the
        integer step ``k`` and the matrix size ``N`` of that direction. Both
        have one entry per RF pulse of a volume.
    matrix : tuple of int
        Read, phase and partition (slice) matrix sizes. Every grid point must
        be encoded exactly once per volume.
    n_echoes : int
        Readouts per RF pulse (``PVM_NMovieFrames``).
    n_repetitions : int
        Volumes in the file (``NR``).
    samples_per_readout : int
        Complex samples each readout occupies in the file, at least
        ``matrix[0]``; the samples after ``matrix[0]`` are storage padding.

    Returns
    -------
    numpy.ndarray
        Complex k-space of shape ``(read, phase, partition, echo,
        repetition)``, a new array, with the dtype of ``samples``.

    Raises
    ------
    ValueError
        If the lists do not have one entry per grid point, encode a point
        twice or lie outside the matrix, or the sample count does not match
        the declared loops.

    Examples
    --------
    >>> import numpy as np
    >>> samples = np.arange(2 * 2 * 1 * 3, dtype=complex)  # 2 lines, 3 echoes
    >>> kspace = sort_movie_echo_kspace(
    ...     samples, [-1, 0], [0, 0], matrix=(2, 2, 1), n_echoes=3,
    ...     n_repetitions=1, samples_per_readout=2,
    ... )
    >>> kspace.shape
    (2, 2, 1, 3, 1)
    """
    read_size, phase_size, partition_size = (int(size) for size in matrix)
    phase_rows = _list_positions(phase1_fractions, phase_size, "ACQ_spatial_phase_1")
    partition_rows = _list_positions(
        phase2_fractions, partition_size, "ACQ_spatial_phase_2"
    )
    n_lines = phase_size * partition_size
    if phase_rows.size != n_lines or partition_rows.size != n_lines:
        raise ValueError(
            "ACQ_spatial_phase_1 and ACQ_spatial_phase_2 need one entry per "
            f"phase-encoding line ({phase_size} x {partition_size} = {n_lines}); "
            f"got {phase_rows.size} and {partition_rows.size}."
        )
    flat_rows = phase_rows * partition_size + partition_rows
    if np.unique(flat_rows).size != n_lines:
        raise ValueError(
            "ACQ_spatial_phase_1 and ACQ_spatial_phase_2 encode a k-space line "
            "twice; each line must be acquired once per volume."
        )
    if samples_per_readout < read_size:
        raise ValueError(
            f"Readout storage of {samples_per_readout} samples is shorter than "
            f"the {read_size} read points."
        )
    samples = np.asarray(samples)
    expected = n_repetitions * n_lines * n_echoes * samples_per_readout
    if samples.size != expected:
        raise ValueError(
            "Multi-echo bSSFP fid size does not match the declared loops: "
            f"{samples.size} samples != {n_repetitions} repetitions x {n_lines} "
            f"lines x {n_echoes} echoes x {samples_per_readout} samples."
        )
    readouts = samples.reshape(n_repetitions, n_lines, n_echoes, samples_per_readout)
    kspace = np.zeros(
        (read_size, phase_size, partition_size, n_echoes, n_repetitions),
        dtype=samples.dtype,
    )
    # readouts[r, line, e, :read] -> kspace[:read, phase, partition, e, r]
    kspace[:, phase_rows, partition_rows, :, :] = readouts[
        :, :, :, :read_size
    ].transpose(3, 1, 2, 0)
    return kspace


class BrukerBssfpRawRecoStrategy(BrukerCartesianRawRecoStrategy):
    """Reconstruct Cartesian FISP/BSSFP data with movie and slice loops."""

    def reconstruct(self, handler, **reco_options):
        """Reconstruct Cartesian 2D BSSFP/FISP movie acquisitions.

        The Bruker reader decodes padding and binary format and sorts phase
        steps and acquisition objects once. Movie frames vary fastest inside
        slices, followed by repetitions and receivers. For multi-echo methods
        (``<User:nmrsuFISP_H2_Fb>``) the acquisition objects are echoes
        instead: they become ``echo_idx`` with echo times in s from
        ``DelayArrayForTE``, and one slice is required.
        Only read and phase axes are inverse transformed; missing phase rows
        are zero filled. The acquired arrays are never modified.

        3D multi-echo methods of ``MOVIE_ECHO_METHODS``
        (``<User:fisp_me_backup>``) read every phase-encoding line once per
        echo after each RF pulse. Their ``fid`` is sorted by
        :func:`sort_movie_echo_kspace` along ``ACQ_spatial_phase_1`` and
        ``ACQ_spatial_phase_2``; read, phase and partition (``slice_idx``)
        are inverse transformed, and the echoes become ``echo_idx`` with
        echo times in s from :func:`movie_echo_times_s`. Other 3D scans are
        refused.

        Parameters
        ----------
        handler : BrukerHandler
            Scan metadata and a nonempty ``fid`` file. Matrix, encoding steps,
            object counts and physical geometry must describe the acquisition.
        **reco_options : dict
            ``no_reconstruction`` returns None. ``data_precision`` chooses
            float16/float32 (complex64) or float64 (complex128) storage.
            ``shift_xarray`` enables FOV-offset correction (default True);
            ``fov_shift_sign`` is its sign (default 1). ``append_parameters``
            attaches scanner metadata (default True). Strategy defaults are
            resolved by the experiment API before this call.

        Returns
        -------
        xarray.DataArray or None
            Complex image intensities in scanner units. Dimensions follow
            read, phase and the documented acquisition loops (``echo_idx``
            in place of ``acquisition_idx`` for multi-echo methods), with index and
            spatial coordinates in mm provided by the Cartesian finisher.
            Reconstruction is eager, deterministic and does not cache raw data.

        Raises
        ------
        ValueError
            If geometry, encoding, object order or raw layout is inconsistent,
            or the scan is 3D and not a method of ``MOVIE_ECHO_METHODS``.
        OSError
            If the acquisition file cannot be read.
        brukerapi.exceptions.InvalidDataset
            If the declared storage layout does not match the file.

        Examples
        --------
        >>> image = scan.reconstruct("raw", data_precision="float64")  # doctest: +SKIP
        """
        if reco_options.get("no_reconstruction", False):
            return None
        precision = parse_data_precision(reco_options.get("data_precision", np.float32))

        method = getattr(handler, "method", None) or {}
        if method.get("Method") in MOVIE_ECHO_METHODS:
            return self._reconstruct_movie_echoes(handler, reco_options, precision)

        if str(getattr(handler, "spatial_dimension", "")).upper() == "3D":
            raise ValueError(
                "3D BSSFP raw reconstruction requires a validated phase/echo "
                "loop order and three-dimensional Fourier convention. "
                "Use scan.reconstruct('seq2d') or scan.plot(scan.scanner_data) "
                "for the labelled scanner reconstruction."
            )

        fid_path = Path(handler.path) / "fid"
        if not fid_path.is_file() or fid_path.stat().st_size <= 0:
            raise ValueError("BSSFP raw reconstruction requires a non-empty fid file.")

        dataset = Dataset(fid_path)
        raw = np.asarray(dataset.data)
        if raw.ndim != 5:
            raise ValueError(
                "Unsupported Bruker BSSFP fid layout: expected five axes "
                f"(read, phase, object, repetition, channel), got {raw.shape}."
            )

        matrix = self._integer_values(handler.matrix, "PVM_Matrix")
        if matrix.size < 3:
            raise ValueError(
                f"Invalid Bruker PVM_Matrix for BSSFP reconstruction: {matrix}."
            )
        read_size, phase_size = int(matrix[0]), int(matrix[1])
        if raw.shape[0] != read_size:
            raise ValueError(
                "BSSFP raw readout length does not match PVM_Matrix: "
                f"{raw.shape[0]} != {read_size}."
            )

        phase_order, phase_positions = self._phase_positions(
            method.get("PVM_EncSteps1"), phase_size, "PVM_EncSteps1"
        )
        if phase_order.size != raw.shape[1]:
            raise ValueError(
                "BSSFP PVM_EncSteps1 length does not match the decoded fid: "
                f"{phase_order.size} != {raw.shape[1]}."
            )

        movie_frames = self._positive_integer_parameter(
            method.get("PVM_NMovieFrames", 1), "PVM_NMovieFrames"
        )
        n_slices = self._positive_integer_parameter(
            getattr(handler, "n_slices", 1), "PVM_SPackArrNSlices"
        )
        n_repetitions = int(raw.shape[3])
        n_channels = int(raw.shape[4])
        object_count = int(raw.shape[2])
        loop_dim, echo_times_s = "acquisition_idx", None
        if method.get("Method") in MULTI_ECHO_METHODS:
            if n_slices != 1 or movie_frames != 1:
                raise ValueError(
                    f"Multi-echo bSSFP raw reconstruction of {method.get('Method')!r} "
                    "is verified for one slice without movie frames; got "
                    f"{n_slices} slice(s) and {movie_frames} movie frame(s). Use "
                    "scan.reconstruct('seq2d') for this scan."
                )
            # One object per echo; the echo is the loop that replaces movie frames.
            echo_times_s = multi_echo_times_s(method, object_count)
            loop_dim, movie_frames = "echo_idx", object_count
        if object_count != movie_frames * n_slices:
            raise ValueError(
                "BSSFP object count does not match movie/slice metadata: "
                f"{object_count} != {movie_frames} * {n_slices}."
            )

        # Dataset owns phase and ACQ_obj_order sorting. Validate the declared
        # permutation without applying it to the already-canonical object axis.
        self._object_order(handler, object_count)
        canonical = raw

        kspace = np.zeros(
            (
                read_size,
                phase_size,
                movie_frames,
                n_slices,
                n_repetitions,
                n_channels,
            ),
            dtype=canonical.dtype,
        )
        for object_index in range(object_count):
            movie_index = object_index % movie_frames
            slice_index = object_index // movie_frames
            kspace[:, phase_positions, movie_index, slice_index, :, :] = canonical[
                :, :, object_index, :, :
            ]

        image = self._finish_reconstruction(
            handler,
            kspace,
            [
                "read_idx",
                "phase_idx",
                loop_dim,
                "slice_idx",
                "repetition_idx",
                "channel_idx",
            ],
            spatial_dims=("read_idx", "phase_idx"),
            shift_xarray=reco_options.get("shift_xarray", True),
            fov_shift_sign=float(reco_options.get("fov_shift_sign", 1.0)),
            data_precision=precision,
            append_parameters=reco_options.get("append_parameters", True),
            description="Bruker FISP/BSSFP reconstruction from fid raw data",
            extra_attrs={
                "raw_source": "fid",
                "phase_encode_partial_fourier": raw.shape[1] != phase_size,
            },
        )
        if echo_times_s is not None:
            image = image.assign_coords(
                echo_idx=(
                    "echo_idx",
                    echo_times_s,
                    echo_axis_attrs("s"),
                )
            )
        return image

    def _reconstruct_movie_echoes(self, handler, reco_options, precision):
        """Reconstruct a 3D multi-echo bSSFP scan of ``MOVIE_ECHO_METHODS``.

        Reads the ``fid`` with ``handler.load_fid_file``, sorts it with
        :func:`sort_movie_echo_kspace` and transforms read, phase and
        partition (``slice_idx``). Echo times in s come from
        :func:`movie_echo_times_s`. Arguments and return value are those of
        :meth:`reconstruct`; only one receiver and fully sampled 3D matrices
        are supported, and anything else raises ``ValueError``.
        """
        method = getattr(handler, "method", None) or {}
        acqp = getattr(handler, "acqp", None) or {}
        name = method.get("Method")
        if str(getattr(handler, "spatial_dimension", "")).upper() != "3D":
            raise ValueError(
                f"Raw reconstruction of {name!r} is implemented for 3D scans; "
                "the 2D loop order is not verified. Use scan.reconstruct('seq2d')."
            )
        matrix = self._integer_values(handler.matrix, "PVM_Matrix")
        encoded = self._integer_values(method.get("PVM_EncMatrix"), "PVM_EncMatrix")
        if (
            matrix.size < 3
            or encoded.size < 3
            or not np.array_equal(matrix[:3], encoded[:3])
        ):
            raise ValueError(
                f"Raw reconstruction of {name!r} needs a fully sampled 3D matrix "
                f"(PVM_EncMatrix equal to PVM_Matrix); got {encoded.tolist()} "
                f"and {matrix.tolist()}."
            )
        channels = self._positive_integer_parameter(
            method.get("PVM_EncNReceivers", 1), "PVM_EncNReceivers"
        )
        if channels != 1:
            raise ValueError(
                f"Raw reconstruction of {name!r} supports one receiver; "
                f"PVM_EncNReceivers is {channels}."
            )
        read_size = int(matrix[0])
        acq_size = self._integer_values(acqp.get("ACQ_size"), "ACQ_size")
        if acq_size[0] != 2 * read_size:
            raise ValueError(
                f"ACQ_size[0]={acq_size[0]} does not declare {read_size} complex "
                "read points (expected twice PVM_Matrix[0])."
            )
        echo_times_s = movie_echo_times_s(method)
        repetitions = self._positive_integer_parameter(acqp.get("NR", 1), "NR")

        samples_per_readout = read_size
        block_format = acqp.get("GO_block_size")
        if block_format == "Standard_KBlock_Format":
            itemsize = _raw_storage_dtype(acqp).itemsize
            block_bytes = read_size * 2 * itemsize
            samples_per_readout = (
                ((block_bytes + 1023) // 1024) * 1024 // (2 * itemsize)
            )
        elif block_format != "continuous":
            raise ValueError(
                f"Unsupported GO_block_size={block_format!r} for {name!r}; "
                "expected Standard_KBlock_Format or continuous."
            )

        kspace = sort_movie_echo_kspace(
            handler.load_fid_file(),
            acqp.get("ACQ_spatial_phase_1"),
            acqp.get("ACQ_spatial_phase_2"),
            matrix=tuple(int(size) for size in matrix[:3]),
            n_echoes=echo_times_s.size,
            n_repetitions=repetitions,
            samples_per_readout=samples_per_readout,
        )[..., np.newaxis]
        image = self._finish_reconstruction(
            handler,
            kspace,
            [
                "read_idx",
                "phase_idx",
                "slice_idx",
                "echo_idx",
                "repetition_idx",
                "channel_idx",
            ],
            spatial_dims=("read_idx", "phase_idx", "slice_idx"),
            shift_xarray=reco_options.get("shift_xarray", True),
            fov_shift_sign=float(reco_options.get("fov_shift_sign", 1.0)),
            data_precision=precision,
            append_parameters=reco_options.get("append_parameters", True),
            description="Bruker multi-echo bSSFP 3D reconstruction from fid raw data",
            extra_attrs={"raw_source": "fid", "phase_encode_partial_fourier": False},
        )
        return image.assign_coords(
            echo_idx=("echo_idx", echo_times_s, echo_axis_attrs("s"))
        )
