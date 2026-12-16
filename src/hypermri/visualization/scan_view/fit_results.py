"""Saved fits and the fitted curves drawn in the curve panel.

Part of :class:`~hypermri.visualization.scan_view.ScanView`: the methods of
``_FitResults`` use the traits and state that ``ScanView`` sets up, so the
class is only meant as a base of ``ScanView``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import xarray as xr

from hypermri._optional import _import_optional
from hypermri.analysis.fitting.models.quantitative.ideal import MODEL as IDEAL_MODEL
from hypermri.analysis.fitting.models.spectroscopy.fid_model import MODEL as FID_MODEL
from hypermri.visualization.fit_tool import (
    mask_fit_table,
    voxel_amplitude_course,
    voxel_fit_table,
)
from hypermri.visualization.ideal_tool import (
    ideal_maps,
)
from hypermri.visualization.kinetics_tool import (
    TIME_DIM as KINETICS_TIME_DIM,
)
from hypermri.visualization.kinetics_tool import (
    kinetics_model_courses,
)
from hypermri.visualization.metabolite_split import (
    METABOLITE_SPLIT_DIM,
)
from hypermri.visualization.render_data import (
    FIT_RESIDUAL_OVERLAY,
    FIT_RESIDUAL_ZERO_OVERLAY,
    _is_dce_signal_fit,
    add_fit_residual_overlay,
)
from hypermri.visualization.saved_fits import (
    FIT_TOOL_MODELS,
    SavedFit,
    check_fit_name,
    save_fit,
    saved_fits,
)
from hypermri.visualization.spatial_overlay import (
    normalize_overlays,
    preferred_fit_variable,
)

_import_optional("anywidget")
_import_optional("cmap")

from hypermri.visualization.scan_view.layers import (  # noqa: E402
    _overlay_source,
    _spectral_overlay_names,
)
from hypermri.visualization.scan_view.options import (  # noqa: E402
    _TOOL_OVERLAY_NAMES,
    IDEAL_OVERLAY_NAME,
    KINETICS_OVERLAY_NAME,
    OVERLAY_SPECTRUM_COLOURS,
    QUANTITATIVE_FIT_OVERLAY_NAME,
    SPECTRAL_DIM,
    SPECTRAL_FIT_OVERLAY_NAME,
    _json_values,
)


def _saved_fit_mismatch(maps: xr.Dataset, data: xr.DataArray) -> bool:
    """Return whether saved fit maps do not belong to the voxels of ``data``.

    Every dimension of the maps that ``data`` also has must have the same
    size or size 1, and the maps must share at least one dimension with
    ``data`` other than ``acquisition_idx``.
    """
    shared = False
    for variable in maps.data_vars.values():
        for dim, size in variable.sizes.items():
            if dim not in data.dims or dim == SPECTRAL_DIM:
                continue
            if size != 1 and data.sizes[dim] != size:
                return True
            shared = True
    return not shared


class _FitResults:
    """Saved fits and the fitted curves drawn in the curve panel of :class:`ScanView`."""

    # ── saved fits ─────────────────────────────────────────────────────

    @property
    def saved_fits(self) -> dict[str, SavedFit]:
        """Fits saved on the plotted object, by name.

        Returns
        -------
        dict of str to SavedFit
            ``scan.saved_fits`` of a plotted scan or ``attrs["saved_fits"]``
            of a plotted DataArray (see
            :func:`~hypermri.visualization.saved_fits.saved_fits`); empty
            before the first :meth:`save_fit`.
        """
        return saved_fits(self._model.data_obj)

    def save_fit(self, name: str = "", tool: str | None = None) -> str:
        """Save the last fit of a fit tool on the plotted object.

        The result of the last run of the spectral fit tool, the quantitative
        tool or the IDEAL tool is copied into ``saved_fits`` of the plotted
        object (``scan.saved_fits``, or ``data.attrs["saved_fits"]`` of a
        plotted DataArray) under ``name``. The view also keeps its maps as
        the overlay ``name``, which stays when the tool runs again. A view
        opened later on the same object shows the saved fits as overlays.
        Nothing is written to disk.

        Parameters
        ----------
        name : str, optional
            Name of the fit: a letter, then letters, digits, ``_`` or ``-``.
            Empty chooses ``"spectral_<n>"`` for a spectral fit and
            ``"<model>_<n>"`` otherwise, for example ``"t2_1"`` or
            ``"ideal_1"``. A fit saved before under the same name is replaced.
        tool : {"spectral", "quantitative", "ideal"} or None, optional
            Tool whose fit is saved. None takes the only tool with a fit.

        Returns
        -------
        str
            The name the fit is saved under.

        Raises
        ------
        ValueError
            If the tool has no fit yet, ``tool`` is None while several tools
            have one, the name is not valid, or the name is taken by an
            overlay that is not a saved fit.

        Examples
        --------
        >>> view = plot_scan(scan)  # doctest: +SKIP
        >>> # run the spectral fit tool in the browser, then
        >>> view.save_fit("pyruvate_lactate")  # doctest: +SKIP
        'pyruvate_lactate'
        >>> scan.saved_fits["pyruvate_lactate"].results  # doctest: +SKIP
        """
        fits = self._tool_fits()
        if tool is None:
            if len(fits) != 1:
                raise ValueError(
                    "ScanView.save_fit: "
                    + (
                        "run a fit first."
                        if not fits
                        else f"choose the tool, one of {sorted(fits)}."
                    )
                )
            tool = next(iter(fits))
        if tool not in FIT_TOOL_MODELS:
            raise ValueError(
                "ScanView.save_fit tool must be one of "
                f"{tuple(FIT_TOOL_MODELS)}; got {tool!r}."
            )
        if tool not in fits:
            raise ValueError(
                f"ScanView.save_fit: the {tool} tool has no fit yet; run it first."
            )
        fit, overlay_name = fits[tool]
        name = (
            check_fit_name(name)
            if str(name).strip()
            else self._default_fit_name(
                fit.tool if fit.tool == "spectral" else fit.model
            )
        )
        if name in _TOOL_OVERLAY_NAMES or (
            name in self._overlays and name not in self.saved_fits
        ):
            raise ValueError(
                f"ScanView.save_fit: the overlay {name!r} already exists; "
                "choose another name."
            )
        save_fit(self._model.data_obj, name, fit)
        self._overlays = {**self._overlays, name: self._overlays[overlay_name]}
        self._overlay_cache = None
        self._render()
        return name

    def _tool_fits(self) -> dict[str, tuple[SavedFit, str]]:
        """Return the last fit of each tool that has one, with its overlay name."""
        fits: dict[str, tuple[SavedFit, str]] = {}
        if self._fit is not None and SPECTRAL_FIT_OVERLAY_NAME in self._overlays:
            fit_params, fit_results = self._fit
            fits["spectral"] = (
                SavedFit("spectral", FID_MODEL, fit_results, fit_params),
                SPECTRAL_FIT_OVERLAY_NAME,
            )
        if (
            self._curve_fit is not None
            and QUANTITATIVE_FIT_OVERLAY_NAME in self._overlays
        ):
            model, result = self._curve_fit
            fits["quantitative"] = (
                SavedFit("quantitative", model.model, result),
                QUANTITATIVE_FIT_OVERLAY_NAME,
            )
        if self._ideal is not None and IDEAL_OVERLAY_NAME in self._overlays:
            fits["ideal"] = (
                SavedFit("ideal", IDEAL_MODEL, self._ideal),
                IDEAL_OVERLAY_NAME,
            )
        return fits

    def _default_fit_name(self, prefix: str) -> str:
        """Return ``"<prefix>_<n>"`` with the smallest free number ``n``."""
        taken = set(self.saved_fits) | set(self._overlays)
        number = 1
        while f"{prefix}_{number}" in taken:
            number += 1
        return f"{prefix}_{number}"

    def _save_fit_from_browser(
        self, content: dict[str, Any], tool: str, state: Any
    ) -> None:
        """Save a tool's fit under the typed name and note where it is."""
        name = self.save_fit(str(content.get("name") or ""), tool)
        where = (
            'attrs["saved_fits"] of the data'
            if isinstance(self._model.data_obj, xr.DataArray | xr.Dataset)
            else "scan.saved_fits"
        )
        state.message = (
            f"Fit saved as {name!r} in {where}; overlay {name!r} keeps its maps."
        )

    def _load_saved_fits(self) -> None:
        """Show the fits saved on the plotted object as overlays.

        A saved fit whose voxel dimensions do not match the shown data, or
        whose name is already an overlay, is left out. When the view had no
        overlay before, the first saved map is chosen but not shown.
        """
        shown: dict[str, xr.Dataset] = {}
        for name, fit in self.saved_fits.items():
            if not isinstance(fit, SavedFit) or name in self._overlays:
                continue
            maps = ideal_maps(fit.results) if fit.tool == "ideal" else fit.results
            if _saved_fit_mismatch(maps, self._data):
                continue
            shown[name] = maps
        if not shown:
            return
        overlays, _ = normalize_overlays(
            shown,
            self.state.spatial.coordinate_mode,
            geometry_reference=self._data,
        )
        first_overlay = not self._overlays
        self._overlays = {**self._overlays, **overlays}
        self._overlay_cache = None
        if first_overlay:
            name, maps = next(iter(shown.items()))
            variable = (
                self.saved_fits[name].model
                if self.saved_fits[name].model in maps
                else preferred_fit_variable(maps.data_vars)
            )
            overlay = self.state.overlay
            layer = f"{name}_{variable}"
            # Limits saved with the view settings belong to the saved layer.
            new_layer = layer != overlay.active_variable
            overlay.active_variable = layer
            overlay.visible = False
            if new_layer:
                self._restore_overlay_range()

    # ── Other split metabolite ────────────────────────────────────────

    def _update_other_metabolite(self, *, force: bool = False) -> None:
        """Send the curve of the other split metabolite at the selected voxel.

        With the interleaved metabolites split (two entries of
        ``metabolite_idx``) and ``state.spectral.show_secondary_metabolite_curve``
        on, the curve panel also shows the curve of the metabolite the slider
        does not select, at the same voxel, as ``plot`` does. It comes from one
        render payload with the other ``metabolite_idx``; the state itself is
        not changed. The curve is recomputed only when the selected voxel
        changes, unless ``force``.
        """
        if (
            self._curve_dim is None
            or self._kspace_shown()
            or self._metabolite_split is None
            or self._data is not self._metabolite_split[1]
            or not self.state.spectral.show_secondary_metabolite_curve
        ):
            self._other_voxel = None
            self._other_metabolite = {}
            return
        indices = self.state.spatial.slice_indices
        voxel = tuple(int(indices.get(dim, 0)) for dim in self._spatial_dims)
        if voxel == self._other_voxel and not force:
            return
        self._other_voxel = voxel
        shown = min(max(int(indices.get(METABOLITE_SPLIT_DIM, 0)), 0), 1)
        other = {**indices, METABOLITE_SPLIT_DIM: 1 - shown}
        state = replace(
            self.state, spatial=replace(self.state.spatial, slice_indices=other)
        )
        payload = self._model.get_render_payload(self._data, state)
        if payload.spectral_y is None:
            self._other_metabolite = {}
            return
        selection = self._selection_from_state(n_curve=max(self._curve_x.size, 1))
        self._other_metabolite = {
            "row": selection["row"],
            "column": selection["column"],
            "name": f"{METABOLITE_SPLIT_DIM} {1 - shown}",
            "y": _json_values(np.asarray(payload.spectral_y, dtype=float)),
        }

    # ── Fitted spectrum ────────────────────────────────────────────────

    def _fit_datasets(self) -> dict[str, xr.Dataset]:
        """Return the fit result Datasets whose fitted spectra can be shown.

        These are the Dataset overlays and ``scan.fit_results``, the same
        candidates ``plot`` reconstructs its "Fit" curve from.
        """
        fits = {
            name: value
            for name, value in self._overlays.items()
            if isinstance(value, xr.Dataset)
        }
        own = getattr(self._model.data_obj, "fit_results", None)
        # The overlay "spectral_fit" already shows the fit of this view or the stored one.
        fits.pop(QUANTITATIVE_FIT_OVERLAY_NAME, None)
        fits.pop(IDEAL_OVERLAY_NAME, None)
        fits.pop(KINETICS_OVERLAY_NAME, None)
        if isinstance(own, xr.Dataset) and SPECTRAL_FIT_OVERLAY_NAME not in fits:
            fits["fit_results"] = own
        return fits

    def _update_fit_curves(self, *, force: bool = False) -> None:
        """Send the fitted and overlay spectra of the selected voxel to the curve panel.

        The curves come from the same render payload as the spectrum of
        ``plot`` (:meth:`PlotDataModel.get_render_payload` with the fit
        Datasets and the overlay layers with spectra as overlays), so
        reconstruction, FFT, complex part and metabolite mode match it. Fits
        are sent while ``state.spectral.show_fit``, overlay spectra while
        the overlay is visible. Without either, or when the curve is not a
        spectrum, nothing is sent. The result is recomputed only when
        the selected voxel changes, unless ``force``. The result tables of
        the fit and kinetics tools and the mask statistics follow the
        selected voxel, too.
        """
        self._update_fit_table()
        self._update_fit_starts()
        self._update_kinetics_table()
        self._update_curve_fit_table()
        self._update_mask_statistics()
        self._update_fit_amplitude_course()
        if self._kspace_shown():
            self._fit_voxel = None
            self._fit_curves = {}
            return
        curve_fits = [fit[0] for fit in (self._curve_fit, self._curve_test_fit) if fit]
        if any(model.dim == self._curve_dim for model in curve_fits):
            self._update_curve_fit_curves(force=force)
            return
        fits = (
            self._fit_datasets()
            if self._curve_dim == SPECTRAL_DIM and self.state.spectral.show_fit
            else {}
        )
        if self._curve_dim != SPECTRAL_DIM and self.state.spectral.show_fit:
            # A Tofts DCE fit is drawn over the time course in signal units.
            fits = {
                name: fit
                for name, fit in self._fit_datasets().items()
                if _is_dce_signal_fit(fit, self._curve_dim)
            }
        if self._curve_dim == SPECTRAL_DIM and self.state.overlay.visible:
            fits.update(
                {
                    name: _overlay_source(self._overlays, name)
                    for name in _spectral_overlay_names(self._overlays)
                }
            )
        if not fits:
            self._fit_voxel = None
            self._fit_curves = {}
            return
        indices = self.state.spatial.slice_indices
        voxel = tuple(int(indices.get(dim, 0)) for dim in self._spatial_dims)
        if voxel == self._fit_voxel and not force:
            return
        self._fit_voxel = voxel
        # A fit of other averaged repetitions is drawn dashed, without residual.
        note = next(
            (
                note
                for fit in fits.values()
                if isinstance(fit, xr.Dataset)
                and (note := self._other_average_note(fit)) is not None
            ),
            None,
        )
        x, curves = self._fit_curves_at({}, fits, residual=note is None)
        spectra = {name for name, fit in fits.items() if isinstance(fit, xr.DataArray)}
        for curve in curves:
            if note is not None and curve["name"] not in spectra:
                curve["name"] = f"{curve['name']} {note}"
                curve["dash"] = "dash"
            curve["y"] = _json_values(curve["y"])
            if "x" in curve:
                curve["x"] = _json_values(curve["x"])
        selection = self._selection_from_state(n_curve=max(self._curve_x.size, 1))
        self._fit_curves = (
            {
                "row": selection["row"],
                "column": selection["column"],
                "x": x.tolist(),
                "curves": curves,
            }
            if curves
            else {}
        )

    def _update_fit_table(self) -> None:
        """Send the spectral fit tool's fitted values of the selected voxel to the browser.

        Empty without a fit of the spectral fit tool. The values come from
        :func:`~hypermri.visualization.fit_tool.voxel_fit_table`.
        """
        if self._fit is None:
            self._fit_table = {}
            return
        self._fit_table = voxel_fit_table(
            self._fit[1], self.state.spatial.slice_indices
        )

    def _update_mask_statistics(self) -> None:
        """Send mean and spread of the fitted values inside each mask.

        The fit is the spectral fit tool's, else ``scan.fit_results``; the values come
        from :func:`~hypermri.visualization.fit_tool.mask_fit_table` at the
        selected position of the dimensions the masks do not cover. Empty
        without masks or without a fit.
        """
        fit_results = self._value_fit()
        if (
            fit_results is None
            or "fit_freqs" not in fit_results
            or not self._mask_store
        ):
            self._mask_statistics = {}
            return
        self._mask_statistics = mask_fit_table(
            fit_results, self._mask_store, self.state.spatial.slice_indices
        )

    def _value_fit(self) -> xr.Dataset | None:
        """Return the fit whose values the table, statistics and time panel show.

        The fit of the spectral fit tool, else ``scan.fit_results``; None without one.
        """
        if self._fit is not None and self._fit[1] is not None:
            return self._fit[1]
        own = getattr(self._model.data_obj, "fit_results", None)
        return own if isinstance(own, xr.Dataset) else None

    def _update_fit_amplitude_course(self) -> None:
        """Send the fitted amplitudes of the selected voxel along the time axis.

        The courses come from
        :func:`~hypermri.visualization.fit_tool.voxel_amplitude_course` for
        the time panel's dimension. The fit is the spectral fit tool's, else the
        first of the fit Datasets of the curve panel (:meth:`_fit_datasets`)
        that runs along that dimension with as many entries as the data.
        Empty without a time panel, without such a fit, or while fitted
        curves are hidden. With the "cumulative sum" repetition processing
        the amplitudes are summed over the same repetition range as the
        spectra. ``state.spectral.fit_course_quantity`` chooses between the
        FID amplitude and the peak height of each line in the spectrum
        (:meth:`set_fit_course_quantity`).
        """
        time_dim = self._time_dim
        spectral = self.state.spectral
        cumulative_range = None
        if spectral.cum_sum_repetitions and time_dim == "repetition_idx":
            last = self._data.sizes[time_dim] - 1
            end = last if spectral.rep_avg_end is None else spectral.rep_avg_end
            cumulative_range = (int(spectral.rep_avg_start), int(min(end, last)))
        quantity = spectral.fit_course_quantity
        n_samples = spectral.npoints or self._data.sizes.get(SPECTRAL_DIM)
        candidates = [self._fit[1]] if self._fit is not None else []
        candidates += list(self._fit_datasets().values())
        if time_dim is None or not self.state.spectral.show_fit:
            candidates = []
        n_time = self._data.sizes.get(time_dim, 0) if time_dim else 0
        for fit_results in candidates:
            if fit_results is None:
                continue
            courses = voxel_amplitude_course(
                fit_results,
                self.state.spatial.slice_indices,
                time_dim,
                cumulative_range=cumulative_range,
                quantity=quantity,
                n_samples=n_samples,
            )
            if courses and len(courses[0]["y"]) == n_time:
                break
        else:
            self._fit_time_course = {}
            return
        selection = self._selection_from_state(n_curve=max(self._curve_x.size, 1))
        self._fit_time_course = {
            "row": selection["row"],
            "column": selection["column"],
            "lines": courses,
            "quantity": quantity,
            "models": self._kinetics_model_courses(
                fit_results, courses, time_dim, cumulative_range, quantity
            ),
        }

    def _kinetics_model_courses(
        self,
        fit_results: xr.Dataset,
        courses: list[dict[str, Any]],
        time_dim: str,
        cumulative_range: tuple[int, int] | None,
        quantity: str,
    ) -> list[dict[str, Any]]:
        """Return the kinetics model curves of the selected voxel.

        The curves of :func:`~hypermri.visualization.kinetics_tool.kinetics_model_courses`
        are fitted to the FID amplitudes of the spectral fit tool's fit, so they are
        only shown next to those amplitudes along the repetitions, without
        the cumulative sum. Each curve carries ``index``, the position of
        its line in ``courses``, so the browser draws it in that line's
        colour. Empty otherwise.
        """
        kinetics = self._current_kinetics()
        if (
            kinetics is None
            or kinetics[0] is not fit_results
            or time_dim != KINETICS_TIME_DIM
            or cumulative_range is not None
            or quantity != "amplitude"
        ):
            return []
        _, result, pyruvate, lactate = kinetics
        names = [course["name"] for course in courses]
        line_names = {"pyruvate": pyruvate, "lactate": lactate}
        return [
            {**model, "index": names.index(line_names[model["line"]])}
            for model in kinetics_model_courses(
                result, self.state.spatial.slice_indices
            )
            if line_names[model["line"]] in names
        ]

    def _update_curve_fit_curves(self, *, force: bool = False) -> None:
        """Send the curve fit of the selected voxel to the curve panel."""
        if not self.state.spectral.show_fit:
            self._fit_voxel = None
            self._fit_curves = {}
            return
        indices = self.state.spatial.slice_indices
        voxel = tuple(sorted((dim, int(i)) for dim, i in indices.items()))
        if voxel == self._fit_voxel and not force:
            return
        self._fit_voxel = voxel
        curves = self._curve_fit_curves()
        selection = self._selection_from_state(n_curve=max(self._curve_x.size, 1))
        self._fit_curves = (
            {
                "row": selection["row"],
                "column": selection["column"],
                "x": self._curve_x.tolist(),
                "curves": curves,
            }
            if curves
            else {}
        )

    def _fit_curves_at(
        self,
        voxel: dict[str, int],
        fits: dict[str, xr.Dataset | xr.DataArray],
        *,
        residual: bool = False,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Return the fitted spectra of one voxel as the voxel curve panel shows them.

        ``voxel`` replaces entries of ``state.spatial.slice_indices`` (empty
        for the selected voxel); the state itself is not changed. The curves
        come from :meth:`PlotDataModel.get_render_payload` with the fit
        Datasets as overlays, as in ``plot``; DataArrays in ``fits`` are
        overlay spectra, processed like the data and drawn in
        ``OVERLAY_SPECTRUM_COLOURS``. Each curve is a dict with ``name``,
        ``y`` (float array on the returned axis) and ``color``.
        With ``residual`` and ``state.spectral.show_fit_residual``, the fit
        residual and its zero line follow, shifted below the curves as in
        ``plot`` (:func:`add_fit_residual_overlay`); a curve on its own axis,
        such as the two-point zero line, carries that axis as ``x``. A
        curve drawn as markers only, such as the frames a DCE fit left out,
        carries the Plotly marker symbol as ``marker``.

        Raises
        ------
        ValueError
            When an overlay spectrum in ``fits`` cannot be processed like the
            data; the message names the overlay.
        """
        state = self.state
        if voxel:
            indices = {**state.spatial.slice_indices, **voxel}
            state = replace(
                state, spatial=replace(state.spatial, slice_indices=indices)
            )
        payload = self._model.get_render_payload(self._data, state, overlays=fits)
        if payload.spatial_error and any(
            isinstance(value, xr.DataArray) for value in fits.values()
        ):
            raise ValueError(
                "ScanView could not compute the overlay spectra of the selected "
                f"voxel: {payload.spatial_error.splitlines()[0]}"
            )
        if residual:
            add_fit_residual_overlay(payload, state)
        x = payload.metadata.get("fit_x_axis")
        x = np.asarray(payload.spectral_x if x is None else x, dtype=float)
        colours = dict(payload.metadata.get("spectral_overlay_colors", {}))
        spectra = [
            name for name, value in fits.items() if isinstance(value, xr.DataArray)
        ]
        for number, name in enumerate(spectra):
            colours[name] = OVERLAY_SPECTRUM_COLOURS[
                number % len(OVERLAY_SPECTRUM_COLOURS)
            ]
        labels = payload.metadata.get("spectral_overlay_legend_labels", {})
        markers = payload.metadata.get("overlay_markers", {})
        curves = []
        for name, y in payload.overlays.items():
            if y is None:
                continue
            values = np.asarray(y, dtype=float).ravel()
            own_x = payload.metadata.get(f"overlay_x_{name}")
            curve = {
                "name": str(
                    labels.get(name, name)
                    if name in (FIT_RESIDUAL_OVERLAY, FIT_RESIDUAL_ZERO_OVERLAY)
                    else name
                ),
                "y": values,
                "color": colours.get(name, "#d62728"),
            }
            if own_x is not None and np.size(own_x) == values.size:
                if values.size != x.size or not np.array_equal(own_x, x):
                    curve["x"] = np.asarray(own_x, dtype=float).ravel()
            elif values.size != x.size:
                continue
            if name == FIT_RESIDUAL_ZERO_OVERLAY:
                curve["dash"] = "dash"
            if name in markers:
                curve["marker"] = markers[name]
            curves.append(curve)
        return x, curves
