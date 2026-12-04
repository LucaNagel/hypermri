"""
Specialized data loaders.

Contains loaders for physiological data (PC-SAM) and scan timing metadata.

PC-SAM raw trends (``.trd``) cannot be read. Open the trend in PC-SAM's trend
map and export it as text (``.txt``) first.

:func:`plot_pc_sam_phys_data` is a deprecated compatibility function; use
:meth:`hypermri.Study.plot_physiology` or
:func:`hypermri.visualization.physiology.plot_physiology` instead.
"""

import csv
import datetime
import io
import re
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from ..system.logging import init_default_logger

logger = init_default_logger(__name__)

#: Column of the breathing rate in breaths per minute.
RESPIRATION_COLUMN = "Resp/m"

#: Column of the body temperature in degrees Celsius.
TEMPERATURE_COLUMN = "°C"

_PC_SAM_ENCODING = "ISO-8859-1"


@dataclass(frozen=True)
class _PCSAMHeader:
    """Identity and times of one recording, from the first line of an export.

    ``start_time`` and ``stop_time`` are naive local times of the PC-SAM
    computer.
    """

    source_file: str
    start_time: datetime.datetime
    stop_time: datetime.datetime


def _decode(raw: bytes) -> tuple[str, bool]:
    """Decode PC-SAM text and report whether it was re-saved as UTF-8.

    PC-SAM writes ISO-8859-1, where ``°`` is the single byte 0xB0. That byte
    is invalid UTF-8, so a file that decodes as UTF-8 and contains non-ASCII
    characters was re-saved by an editor, for example on macOS. Editors that
    misread the byte write the replacement character U+FFFD instead of
    ``°``; PC-SAM's only such units, ``°C`` and ``°F``, are restored. A
    leading UTF-8 byte order mark is removed.
    """
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode(_PC_SAM_ENCODING), False
    resaved = raw.startswith(b"\xef\xbb\xbf") or not text.isascii()
    for unit in ("C", "F"):
        text = text.replace(f"\ufffd{unit}", f"°{unit}")
    return text, resaved


def _read_first_line(path: Path) -> str:
    """Return the first line of a file without reading the rest."""
    with open(path, "rb") as file:
        return _decode(file.readline())[0]


def _fixed_export_path(path: Path) -> Path:
    """Return where the ISO-8859-1 copy of a re-saved export is written."""
    return path.with_name(f"{path.stem}_fixed{path.suffix}")


def _read_export_text(path: Path) -> str:
    """Return the text of a PC-SAM export, repairing a UTF-8 re-save.

    For a file re-saved as UTF-8, warn and write an ISO-8859-1 copy next to
    it as ``<name>_fixed.txt``, unless that file exists. The original file is
    never changed; a copy that cannot be written only adds to the warning.
    """
    text, resaved = _decode(path.read_bytes())
    if not resaved:
        return text
    fixed = _fixed_export_path(path)
    if fixed.exists():
        note = f"{fixed.name} already exists and was left unchanged"
    else:
        try:
            fixed.write_bytes(text.encode(_PC_SAM_ENCODING, errors="replace"))
            note = f"an ISO-8859-1 copy was saved as {fixed}"
        except OSError as error:
            note = f"no fixed copy could be saved ({error})"
    warnings.warn(
        f"load_phys_data: {path} was re-saved as UTF-8, not in PC-SAM's "
        f"ISO-8859-1, for example by a text editor; it was read as UTF-8 and "
        f"{note}.",
        stacklevel=3,
    )
    return text


def _is_pc_sam_export(path: Path) -> bool:
    """Return whether the first line of a text file is a PC-SAM export header."""
    first_line = _read_first_line(path)
    return first_line.startswith('"Source File"') and "PC-SAM" in first_line


def _read_pc_sam_header(path: Path) -> _PCSAMHeader:
    """Read the recording's source file, start and stop from an export.

    The header names only one date. A stop time before the start time
    therefore belongs to the next day.
    """
    if not _is_pc_sam_export(path):
        raise ValueError(
            f"load_phys_data: {path} is not a PC-SAM text export. Open the "
            "trend in PC-SAM's trend map and export it as a .txt file; raw "
            ".trd files cannot be read."
        )
    fields = next(csv.reader([_read_first_line(path)], skipinitialspace=True))
    try:
        # Each name is followed by its value: "Start", "15:30:57", ...
        source_file, date, start, stop = (
            fields[fields.index(name) + 1]
            for name in ("Source File", "Date", "Start", "Stop")
        )
        start_time, stop_time = (
            datetime.datetime.strptime(f"{date} {clock}", "%m/%d/%y %H:%M:%S")
            for clock in (start, stop)
        )
    except (ValueError, IndexError) as error:
        raise ValueError(
            f"load_phys_data: the first line of {path} needs a Date "
            "(MM/DD/YY) and a Start and Stop time (HH:MM:SS); export the "
            "trend again in PC-SAM."
        ) from error
    if stop_time < start_time:
        stop_time += datetime.timedelta(days=1)
    return _PCSAMHeader(source_file, start_time, stop_time)


def load_phys_data(pc_sam_txt_file: str | Path) -> pd.DataFrame:
    """
    Load the physiological data of one PC-SAM text export.

    PC-SAM raw trends (``.trd``) cannot be read. Open the trend in PC-SAM's
    trend map and export it as text first.

    Parameters
    ----------
    pc_sam_txt_file : str or pathlib.Path
        Text file exported by PC-SAM, ISO-8859-1 encoded, with decimal commas.
        A file that an editor re-saved as UTF-8 is read as well, see Notes.

    Returns
    -------
    pandas.DataFrame
        One row per sample, with these columns and the other exported
        channels under their unit names:

        - ``Seconds``: PC-SAM's sample time in seconds.
        - ``Resp/m``: breathing rate in breaths per minute. 0 is kept,
          because it can be a real pause in breathing; negative values mean
          no signal and become NaN.
        - ``°C``: temperature in degrees Celsius. PC-SAM writes 0 or -1
          without a sensor signal; values of 0 and below become NaN.
        - ``Timestamp``: sample time counted from the recording start.
        - ``Timestamp_end``: sample time counted back from the recording
          stop. It equals ``Timestamp`` when no sample is missing.

        Both timestamps are naive local times of the PC-SAM computer. They
        match the scan times only if its clock agrees with the scanner's.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file is not a PC-SAM text export, its date or times cannot be
        read, or one of the three columns above is missing. The message names
        the file.

    Notes
    -----
    The first sample lies at the recording start. A recording whose stop time
    is before its start time ends on the next day. The file is read eagerly
    on every call and never modified.

    Saving an export again on macOS, for example in TextEdit, can change its
    encoding to UTF-8 and replace each ``°`` by the character ``�``, so the
    column ``°C`` is not found. Such a file is recognised, read as UTF-8 with
    ``°C`` and ``°F`` restored, and a :class:`UserWarning` is issued.
    As a side effect, an ISO-8859-1 copy ``<name>_fixed.txt`` is written next
    to it once, if that file does not exist yet and the folder is writable.

    Examples
    --------
    >>> data = load_phys_data("Trend1.txt")  # doctest: +SKIP
    >>> data[["Timestamp", "Resp/m", "°C"]]  # doctest: +SKIP
    """
    path = Path(pc_sam_txt_file)
    header = _read_pc_sam_header(path)
    data = pd.read_csv(
        io.StringIO(_read_export_text(path)),
        decimal=",",
        sep=", ",
        engine="python",
        skiprows=3,
    )
    data.columns = data.columns.str.strip('"')

    for column in ("Seconds", RESPIRATION_COLUMN, TEMPERATURE_COLUMN):
        if column not in data:
            raise ValueError(
                f"load_phys_data: {path} has no column {column!r}; include "
                "the breathing rate and Temp 1 in the PC-SAM text export."
            )
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data[RESPIRATION_COLUMN] = data[RESPIRATION_COLUMN].where(
        data[RESPIRATION_COLUMN] >= 0
    )
    data[TEMPERATURE_COLUMN] = data[TEMPERATURE_COLUMN].where(
        data[TEMPERATURE_COLUMN] > 0
    )

    seconds = data["Seconds"]
    data["Timestamp"] = header.start_time + pd.to_timedelta(
        seconds - seconds.min(), unit="s"
    )
    data["Timestamp_end"] = header.stop_time - pd.to_timedelta(
        seconds.max() - seconds, unit="s"
    )
    return data


def find_pc_sam_exports(folder: str | Path) -> list[Path]:
    """
    Find the PC-SAM text exports in a folder and its direct subfolders.

    Parameters
    ----------
    folder : str or pathlib.Path
        Folder to search, usually a study folder. Deeper levels, such as the
        reconstructions inside a scan folder, are not searched.

    Returns
    -------
    list of pathlib.Path
        Text files whose first line is a PC-SAM export header. Files in
        ``folder`` come first, then those in the subfolders, each in path
        order. Empty when there are none or ``folder`` is not a folder.

    Notes
    -----
    Only the first line of each ``.txt`` file is read. Raw ``.trd`` files are
    not listed, because only text exports can be loaded.

    Examples
    --------
    >>> find_pc_sam_exports("/data/study")  # doctest: +SKIP
    """
    folder = Path(folder)
    candidates = sorted(folder.glob("*.txt")) + sorted(folder.glob("*/*.txt"))
    return [path for path in candidates if path.is_file() and _is_pc_sam_export(path)]


def load_physiology(source: str | Path | Iterable[str | Path]) -> pd.DataFrame:
    """
    Load one or several PC-SAM text exports as one time-ordered table.

    PC-SAM raw trends (``.trd``) cannot be read. Open the trend in PC-SAM's
    trend map and export it as text first.

    Parameters
    ----------
    source : str, pathlib.Path or iterable of these
        One text export, a list of them, or a folder that
        :func:`find_pc_sam_exports` searches.

    Returns
    -------
    pandas.DataFrame
        The columns of :func:`load_phys_data`, ordered by ``Timestamp``, and
        ``Source File``: the raw PC-SAM file named in the export. A second
        export of the same recording is left out, and of samples with the
        same ``Timestamp`` the first is kept.

    Raises
    ------
    FileNotFoundError
        If ``source`` names no file, or its folder has no PC-SAM text export.
        The message explains how to export one.
    ValueError
        If a file is not a readable PC-SAM text export, see
        :func:`load_phys_data`.

    Notes
    -----
    Two exports hold the same recording when their source file, start and
    stop agree, so a ``_fixed.txt`` copy next to its original is read once.
    Files are read eagerly on every call and never modified; a file re-saved
    as UTF-8 gets a fixed copy, see :func:`load_phys_data`.

    Examples
    --------
    >>> data = load_physiology(["Trend1.txt", "Trend2.txt"])  # doctest: +SKIP
    """
    if not isinstance(source, (str, Path)):
        paths = [Path(path) for path in source]
    elif Path(source).is_dir():
        paths = find_pc_sam_exports(source)
    else:
        paths = [Path(source)]
    if not paths:
        raise FileNotFoundError(
            f"load_physiology: no PC-SAM text export found in {source}. Raw "
            "PC-SAM files (.trd) cannot be read: open the trend in PC-SAM's "
            "trend map, export it as a .txt file and save it in the study "
            "folder, or pass the path of the exported file."
        )

    recordings = {}
    for path in paths:
        header = _read_pc_sam_header(path)
        if header not in recordings:
            data = load_phys_data(path)
            data["Source File"] = header.source_file
            recordings[header] = data
    return (
        pd.concat(recordings.values(), ignore_index=True)
        .sort_values("Timestamp", kind="stable")
        .drop_duplicates("Timestamp")
        .reset_index(drop=True)
    )


class _MissingScanTimingError(KeyError):
    """A scan lacks a parameter that ``load_scan_timing`` needs."""

    def __str__(self) -> str:
        return str(self.args[0])


def _scan_name(scan) -> str:
    """Return the scan's display name; vendor handlers give theirs as text."""
    return getattr(scan, "display_name", None) or str(scan)


def _timing_parameter(scan, handler, dictionary_name: str, key: str) -> str:
    """Return one timing parameter or raise naming the scan and parameter."""
    dictionary = getattr(handler, dictionary_name, None)
    if dictionary is None:
        missing = f"no {dictionary_name} parameters"
    elif key not in dictionary:
        missing = f"no {dictionary_name} parameter {key!r}"
    else:
        return dictionary[key]
    raise _MissingScanTimingError(
        f"load_scan_timing: scan {_scan_name(scan)} has {missing}; only Bruker scans "
        "with a reconstruction record their timing."
    )


def _parse_scan_duration(scan, duration_str: str) -> datetime.timedelta:
    """Parse ``PVM_ScanTimeStr`` such as ``<0h1m0s500ms>``."""
    pattern = r"(?P<hours>\d+)h(?P<minutes>\d+)m(?P<seconds>\d+)s(?P<millis>\d+)ms"
    match = re.match(pattern, duration_str.strip("<>"))
    if not match:
        raise ValueError(
            f"load_scan_timing: scan {_scan_name(scan)} has PVM_ScanTimeStr "
            f"{duration_str!r}; expected the form '<0h1m0s500ms>'."
        )
    return datetime.timedelta(
        hours=int(match.group("hours")),
        minutes=int(match.group("minutes")),
        seconds=int(match.group("seconds")),
        milliseconds=int(match.group("millis")),
    )


def _parse_reconstruction_time(scan, reco_time: str) -> datetime.datetime:
    """Parse ``RECO_time`` to naive local scanner time, dropping fractions."""
    raw_str = reco_time.strip("<>").replace(",", ".")
    raw_str = raw_str[:-5] + ":" + raw_str[-2:]
    try:
        return datetime.datetime.strptime(raw_str[:-7], "%Y-%m-%dT%H:%M:%S")
    except ValueError as error:
        raise ValueError(
            f"load_scan_timing: scan {_scan_name(scan)} has RECO_time {reco_time!r}; "
            "expected the form '<2026-01-01T12:00:00,000+0100>'."
        ) from error


_SCAN_TIMING_COLUMNS = [
    "name",
    "nucleus",
    "measurement_start_time_obj",
    "measurement_end_time_obj",
]


def _scan_timing_row(scan) -> dict:
    """Return the timing table row of one scan or vendor handler."""
    handler = getattr(scan, "handler", scan)
    duration_str = _timing_parameter(scan, handler, "method", "PVM_ScanTimeStr")
    reco_time = _timing_parameter(scan, handler, "reco", "RECO_time")
    nucleus = _timing_parameter(scan, handler, "method", "PVM_Nucleus1")
    duration = _parse_scan_duration(scan, duration_str)
    end_time = _parse_reconstruction_time(scan, reco_time)
    return {
        "name": _scan_name(scan),
        "nucleus": nucleus,
        "measurement_start_time_obj": end_time - duration,
        "measurement_end_time_obj": end_time,
    }


def load_scan_timing(scan=None, scans=None):
    """Read acquisition timing from Bruker scan or handler metadata.

    Parameters
    ----------
    scan : MRIExperiment or vendor handler, optional
        Single scan used when scans is None. Its handler supplies method
        (PVM_ScanTimeStr and PVM_Nucleus1) and reco (RECO_time) dictionaries.
    scans : iterable of MRIExperiment or vendor handlers, optional
        Scan collection, preserving its order. Scans without these
        parameters, such as non-Bruker scans or scans without a
        reconstruction, are left out with a logged warning that names the
        scan and the missing parameter.

    Returns
    -------
    pandas.DataFrame
        Columns name, nucleus, measurement_start_time_obj and
        measurement_end_time_obj. The name is the scan's display name, for
        example ``"T2_TurboRARE (E5)"``. Times are naive local scanner
        datetimes; the scan duration includes millisecond resolution. The
        table has these columns even when every scan was left out.

    Raises
    ------
    KeyError
        If the single scan lacks a timing parameter; the message names the
        scan and the parameter.
    ValueError
        If the duration or reconstruction timestamp of any scan, single or in
        the collection, cannot be parsed; the message names the scan and the
        parameter.

    Notes
    -----
    This eager metadata-only operation neither loads samples nor changes inputs.
    Timing uses the handler's currently selected ``reco`` parameters. For Bruker,
    ``reco_parameter_source`` identifies their scan-relative file; existing
    reconstruction results retain their own ``bruker_reco_time`` snapshot.
    """
    if scans is None:
        return pd.DataFrame([_scan_timing_row(scan)])

    rows = []
    for item in scans:
        try:
            rows.append(_scan_timing_row(item))
        except _MissingScanTimingError as missing:
            logger.warning("Skipping scan without timing: %s", missing)
    return pd.DataFrame(rows, columns=_SCAN_TIMING_COLUMNS)


def load_pc_sam_temp_file(
    filepath: str, day: str, time_offset: float, plot: bool = False
) -> Optional[pd.DataFrame]:
    """Load PC-SAM temperature export into a dataframe.

    Parameters
    ----------
    filepath : str or pathlib.Path
        Location of the PC-SAM .txt file to load.
    day : str
        Acquisition day in YYYY-MM-DD format used to build full timestamps.
    time_offset : float
        Offset in seconds between the PC-SAM and MRI system clocks.
    plot : bool, optional
        If True plot the temperature trace after loading.

    Returns
    -------
    pandas.DataFrame or None
        Dataframe with DateTime, Timestamp and Temperature columns.
    """
    try:
        temperature_dataframe = pd.read_csv(
            filepath, encoding="ISO-8859-1", decimal=",", sep=", ", engine="python"
        )
    except UnicodeDecodeError:
        logger.error(
            "UTF8 codec error when reading %s, try removing the degree sign in the txt file."
            % filepath
        )
        return None

    day = day + " "
    temperature_dataframe.columns = temperature_dataframe.iloc[1]
    temperature_dataframe = temperature_dataframe.drop([0, 1, 2])
    temperature_dataframe = temperature_dataframe.reset_index()

    # Process temperature data
    try:
        # Convert timestamps and apply time offset
        temperature_dataframe["DateTime"] = pd.to_datetime(
            day + temperature_dataframe.iloc[:, 1], format="%Y-%m-%d %H:%M:%S"
        )
        temperature_dataframe["Timestamp"] = (
            temperature_dataframe["DateTime"].astype(int) / 10**9
        )
        temperature_dataframe["Timestamp"] = (
            temperature_dataframe["Timestamp"] + time_offset
        )

        # Extract temperature values
        temp_column = temperature_dataframe.columns[2]  # Temperature column
        temperature_dataframe["Temperature"] = pd.to_numeric(
            temperature_dataframe[temp_column], errors="coerce"
        )

    except Exception as e:
        logger.error(f"Error processing temperature data: {e}")
        return None

    if plot:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 6))
        plt.plot(
            temperature_dataframe["DateTime"], temperature_dataframe["Temperature"]
        )
        plt.xlabel("Time")
        plt.ylabel("Temperature (°C)")
        plt.title("PC-SAM Temperature Data")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

    return temperature_dataframe


def load_pc_sam_phys_file(pc_sam_txt_file: str = None, scan=None, scans=None):
    """
    Load both physiological data and scan metadata.

    Wrapper for load_phys_data and load_scan_timing.
    """
    df = load_phys_data(pc_sam_txt_file)
    scans_df = load_scan_timing(scan, scans)
    return df, scans_df


def plot_pc_sam_phys_data(
    pc_sam_txt_file: str | Path | None = None,
    scan=None,
    scans=None,
    *,
    savepath: str | Path = ".",
    savename: str = "physiology",
) -> None:
    """
    Show one PC-SAM text export with the scans of a study.

    .. deprecated:: 0.1.2
        Use :meth:`hypermri.Study.plot_physiology`, or
        :func:`hypermri.visualization.physiology.plot_physiology` without a
        study. This function only translates its arguments and shows that
        view.

    Parameters
    ----------
    pc_sam_txt_file : str or pathlib.Path
        PC-SAM text export, read by :func:`load_physiology`.
    scan : MRIExperiment or vendor handler, optional
        Single scan to mark, used when ``scans`` is None.
    scans : iterable of MRIExperiment or vendor handlers, optional
        Scans to mark, for example a :class:`hypermri.Study`.
    savepath : str or pathlib.Path, optional
        Initial folder for saved files. Default is the working directory.
    savename : str, optional
        Initial base name of saved files. Default is ``"physiology"``.

    Raises
    ------
    TypeError
        If ``pc_sam_txt_file`` is None.
    FileNotFoundError, ValueError
        If the text export cannot be read, see :func:`load_physiology`, or
        the scan times cannot be read, see :func:`load_scan_timing`.
    KeyError
        If the single ``scan`` has no timing, see :func:`load_scan_timing`.
    ImportError
        If the notebook packages are missing.

    Notes
    -----
    Emits a DeprecationWarning and displays the view in the notebook.
    """
    warnings.warn(
        "plot_pc_sam_phys_data is deprecated; use study.plot_physiology(...) or "
        "hypermri.visualization.physiology.plot_physiology(...).",
        DeprecationWarning,
        stacklevel=2,
    )
    if pc_sam_txt_file is None:
        raise TypeError(
            "plot_pc_sam_phys_data: pc_sam_txt_file is required; pass the path "
            "of a PC-SAM text export."
        )
    from IPython.display import display

    from hypermri.visualization.physiology import plot_physiology

    has_scans = scan is not None or scans is not None
    view = plot_physiology(
        load_physiology(pc_sam_txt_file),
        scan_times=load_scan_timing(scan, scans) if has_scans else None,
        save_folder=savepath,
        save_name=savename,
    )
    display(view)
