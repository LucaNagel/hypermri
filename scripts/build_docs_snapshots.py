#!/usr/bin/env python3
"""Write the viewer snapshots embedded in the documentation.

The tutorial pages show interactive viewers of the public Lego phantom
(BrukerAPI test data set, Zenodo DOI 10.5281/zenodo.4048253, CC-BY-4.0). The
documentation build does not download that 780 MB dataset, so the views are
saved once with :meth:`hypermri.visualization.scan_view.ScanView.to_html` and
committed to ``docs/source/_static/snapshots``. Run this script again after a
change to the viewer or to the reconstruction of these scans::

    python scripts/build_docs_snapshots.py /path/to/20200612_094625_lego_phantom_3_1_2

The views of the hyperpolarized example datasets (``EXAMPLE_VIEWS``) are too
large for the repository. The documentation build writes them into its HTML
output when their dataset is in the local cache (see ``docs/source/conf.py``).

Animal names and IDs are left out of every snapshot. Each snapshot loads
Plotly.js from jsDelivr (``plotly_js="cdn"``), so a page
holds only the viewer code and the data of the shown plane.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = PROJECT_ROOT / "docs" / "source" / "_static" / "snapshots"
BSSFP_DATASET = "hp_pyruvate_bssfp_mouse"
PHIP_DATASET = "hp_pyruvate_phip_rat_kidney"
IDENTIFYING_PARAMETERS = frozenset({"subject_name", "subject_id"})
"""Rows of the viewer's parameter table that are never published."""


def _rare(study):
    """RARE anatomy (scan 8): the first view of the getting-started page."""
    return study[8].plot()


def _csi_map(study):
    """CSI (scan 30) on the RARE anatomy (scan 8): landing and viewer pages."""
    return study[30].plot(anatomy=study[8])


def _nspect(study):
    """Unlocalized spectra over repetitions (scan 33): spectra without a map."""
    return study[33].plot()


def _flash_raw(study):
    """FLASH (scan 3) reconstructed from raw k-space by HyperMRI."""
    from hypermri.visualization.scan_view import plot_scan

    scan = study[3]
    return plot_scan(scan.reconstruct("raw"), scan=scan, name="raw")


def _flash_scanner(study):
    """FLASH (scan 3) as reconstructed by ParaVision (2dseq)."""
    from hypermri.visualization.scan_view import plot_scan

    scan = study[3]
    return plot_scan(scan.reconstruct("seq2d"), scan=scan, name="2dseq")


SNAPSHOTS: dict[str, Callable] = {
    "rare": _rare,
    "csi_map": _csi_map,
    "nspect": _nspect,
    "flash_raw": _flash_raw,
    "flash_scanner": _flash_scanner,
}


def _bssfp_t2_cor(study):
    """Pyruvate bSSFP (scan 21) on the coronal T2 image: the landing page."""
    return study[21].plot(anatomy=study[22])


def _axial_kidney_slice(view):
    """Show the axial bSSFP slice that contains both kidneys."""
    view.state.spatial.slice_indices["read_idx"] = 14
    view.set_view_plane("read_idx")
    return view


def _bssfp_t2_ax(study):
    """Pyruvate bSSFP on the axial T2 image, in the axial plane of the kidneys."""
    return _axial_kidney_slice(study[21].plot(anatomy=study[20]))


def _kidney_coverage(study):
    """Share of every bSSFP voxel that lies in a kidney mask, on the axial T2."""
    from hypermri.datasets import fetch_example_data
    from hypermri.utils.io.files import load_data

    masks = fetch_example_data(BSSFP_DATASET, quiet=True) / "masks"
    t2_ax, bssfp = study[20], study[21]
    t2_ax.masks = t2_ax.masks.assign(
        Kidney_Left=load_data(file_path=str(masks), file_name="t2_ax_left_kidney"),
        Kidney_Right=load_data(file_path=str(masks), file_name="t2_ax_right_kidney"),
    )
    coverage = t2_ax.project_masks_to(
        bssfp, spatial_dims=("read_idx", "phase_idx", "slice_idx")
    )
    return _axial_kidney_slice(bssfp.plot(overlay=coverage, anatomy=t2_ax))


BSSFP_VIEWS: dict[str, Callable] = {
    "bssfp_t2_cor": _bssfp_t2_cor,
    "bssfp": lambda study: study[21].plot(),
    "t2_cor": lambda study: study[22].plot(),
    "t2_ax": lambda study: study[20].plot(),
    "bssfp_t2_ax": _bssfp_t2_ax,
    "t2_ax_fieldmap": lambda study: study[20].plot(overlay=study[9]),
    # Last, because it adds masks to the axial scan.
    "kidney_coverage": _kidney_coverage,
}
"""Views of the bSSFP example on the landing page and its tutorial."""


def _phip_fit_params(study):
    """Fit settings of the PHIP tutorial page for its five metabolites.

    The start frequencies are those that ``find_npeaks_nd`` finds on the PHIP
    tutorial page; each line may move by up to 40 Hz, and the fit uses 11
    grid points and 3 passes, as there.
    """
    from hypermri.analysis.spectroscopy.fitting import def_fit_params

    start_freqs_hz = {
        "Pyruvate": -438.30,
        "Lactate": 479.82,
        "Alanine": -16.15,
        "Pyruvatehydrate": 191.47,
        "Urea": -982.70,
    }
    return def_fit_params(
        data=study[27].data,
        fit_params={
            "metabs": list(start_freqs_hz),
            "metabs_freqs_hz": list(start_freqs_hz.values()),
            "min_t2_s": [0.01] * len(start_freqs_hz),
            "max_t2_s": [0.06] * len(start_freqs_hz),
            "metabs_freq_ranges": [40] * len(start_freqs_hz),
            "npoints": 11,
            "rep_fitting": 3,
        },
    )


def _phip_nspect_fit(study):
    """The second PHIP shot with its fitted spectra on the T2 reference."""
    from hypermri.analysis.spectroscopy.fitting import fit_spectrum

    fits = fit_spectrum(data=study[27].data, fit_params=_phip_fit_params(study))
    return study[27].plot(overlay=fits, anatomy=study[35])


def _phip_stacked_fit(study):
    """The four PHIP shots stacked along ``run_idx`` with their fitted spectra."""
    from hypermri.analysis.spectroscopy.fitting import fit_spectrum
    from hypermri.utils.study.manipulation import stack_scans_from_study
    from hypermri.visualization.state import PlotState

    stacked = stack_scans_from_study(
        study=study,
        scan_indices=[5, 27, 29, 32],
        stack_dim_name="run_idx",
        average_repetitions=False,
    )
    state = PlotState()
    state.spectral.time_course_window = (0, 50)
    fits = fit_spectrum(data=stacked.data, fit_params=_phip_fit_params(study))
    return stacked.plot(overlay=fits, state=state)


PHIP_VIEWS: dict[str, Callable] = {
    "phip_nspect_t2": lambda study: study[27].plot(anatomy=study[35]),
    "phip_nspect_fit": _phip_nspect_fit,
    "phip_stacked_fit": _phip_stacked_fit,
}
"""Views of the PHIP pyruvate tutorial."""


EXAMPLE_VIEWS: dict[str, dict[str, Callable]] = {
    BSSFP_DATASET: BSSFP_VIEWS,
    PHIP_DATASET: PHIP_VIEWS,
}
"""Views of each example dataset, written only by the documentation build."""


def remove_identifiers(view) -> None:
    """Remove the animal's name and ID from the parameter table of a view.

    Parameters
    ----------
    view : hypermri.visualization.scan_view.ScanView
        View that will be saved. Its parameter table is changed in place; the
        scan keeps its parameters.
    """
    view._parameters = [
        row for row in view._parameters if row["name"] not in IDENTIFYING_PARAMETERS
    ]


def _write_views(study, views: dict[str, Callable], output: Path) -> list[Path]:
    """Save each view of ``study`` as ``<name>.html`` without identifiers."""
    output.mkdir(parents=True, exist_ok=True)
    written = []
    for name, make_view in views.items():
        path = output / f"{name}.html"
        view = make_view(study)
        remove_identifiers(view)
        view.to_html(path, plotly_js="cdn")
        written.append(path)
    return written


def build_example_views(
    dataset: str, output: Path, skip: set[str] | frozenset[str] = frozenset()
) -> list[Path]:
    """Write the views of a cached example dataset.

    Parameters
    ----------
    dataset : str
        Key of :data:`EXAMPLE_VIEWS`, the registry name of the dataset.
    output : pathlib.Path
        Directory for the HTML files, normally ``_static/generated`` of a
        built documentation; created when missing.
    skip : set of str, optional
        Names of views of the dataset not to write, for example
        ``{"phip_stacked_fit"}``, whose spectral fit takes minutes.

    Returns
    -------
    list of pathlib.Path
        Written files, one ``<name>.html`` per view of the dataset that is
        not skipped.

    Raises
    ------
    KeyError
        If ``dataset`` has no views in :data:`EXAMPLE_VIEWS`, or if ``skip``
        names a view the dataset does not have.

    Notes
    -----
    The dataset is downloaded first when it is not in the cache. Call
    :func:`hypermri.datasets.is_dataset_cached` before to avoid that. The
    kidney masks of the bSSFP example are pickle files; they are loaded only
    from the archive whose checksum the dataset registry pins.
    """
    from hypermri import Study
    from hypermri.datasets import fetch_example_data

    views = EXAMPLE_VIEWS[dataset]
    unknown = set(skip) - set(views)
    if unknown:
        raise KeyError(
            f"build_example_views: {sorted(unknown)} are not views of {dataset}; "
            f"its views are {sorted(views)}."
        )
    views = {name: make_view for name, make_view in views.items() if name not in skip}
    study = Study(fetch_example_data(dataset, quiet=True), verbose=False)
    return _write_views(study, views, output)


def build_snapshots(phantom: Path, output: Path, names: list[str]) -> list[Path]:
    """Write the selected snapshots and return their paths.

    Parameters
    ----------
    phantom : pathlib.Path
        Unpacked Lego phantom study folder (it contains the scan folders
        ``3`` to ``48``).
    output : pathlib.Path
        Directory for the HTML files; created when missing.
    names : list of str
        Keys of :data:`SNAPSHOTS` to write.

    Returns
    -------
    list of pathlib.Path
        Written files, one ``<name>.html`` per key.

    Raises
    ------
    FileNotFoundError
        If ``phantom`` is not a directory.
    """
    from hypermri import Study

    if not phantom.is_dir():
        raise FileNotFoundError(
            f"Lego phantom folder {phantom} does not exist; download it from "
            "https://doi.org/10.5281/zenodo.4048253 and unpack the zip file."
        )
    study = Study(phantom, verbose=False)
    return _write_views(study, {name: SNAPSHOTS[name] for name in names}, output)


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and write the snapshots.

    Parameters
    ----------
    argv : list of str or None
        Command-line arguments without the program name; None reads
        ``sys.argv``.

    Returns
    -------
    int
        Process exit code, 0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("phantom", type=Path, help="Lego phantom study folder")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=sorted(SNAPSHOTS),
        default=sorted(SNAPSHOTS),
        help="write only these snapshots",
    )
    parser.add_argument("--output", type=Path, default=SNAPSHOT_DIR)
    args = parser.parse_args(argv)
    for path in build_snapshots(args.phantom, args.output, args.only):
        print(f"{path.relative_to(PROJECT_ROOT)}  {path.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
