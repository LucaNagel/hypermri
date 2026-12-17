"""Python half of the analysis tools: fit, curve fit, signal decay, IDEAL, kinetics.

Part of :class:`~hypermri.visualization.scan_view.ScanView`: the methods of
``_Tools`` use the traits and state that ``ScanView`` sets up, so the
class is only meant as a base of ``ScanView``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr

from hypermri._optional import _import_optional
from hypermri.analysis.repetitions import (
    average_repetitions,
    averaged_range,
    carry_averaged_range,
    fitted_data,
)
from hypermri.analysis.spectroscopy.frequency import freq_hz_to_ppm
from hypermri.analysis.spectroscopy.peak_fit_setup import frequency_axis_hz
from hypermri.visualization.curve_fit_tool import (
    CurveFitRun,
    CurveModel,
    curve_fit_curves,
    curve_fit_run,
    curve_fit_settings,
    curve_fit_summary,
    curve_fit_table,
    curve_model,
    curve_test_fit_summary,
    restore_curve_fit_run,
    run_curve_fit,
    run_curve_test_fit,
    set_curve_fit_option,
    voxel_parameters,
)
from hypermri.visualization.fit_tool import (
    add_peak,
    add_residual_line,
    align_spectra,
    detect_peaks,
    edit_peak,
    fit_run,
    fit_tool_settings,
    lines_from_fit,
    next_problem_voxel,
    refit_voxel,
    remove_peak,
    restore_fit_run,
    run_fit,
    set_fit_option,
    store_fit_on_scan,
    stored_fit,
    voxel_start_values,
)
from hypermri.visualization.ideal_tool import (
    ECHO_DIM,
    ideal_maps,
    ideal_run,
    ideal_settings,
    ideal_summary,
    restore_ideal_run,
    run_ideal,
    set_ideal_option,
)
from hypermri.visualization.kinetics_tool import (
    TIME_DIM as KINETICS_TIME_DIM,
)
from hypermri.visualization.kinetics_tool import (
    KineticsRun,
    kinetics_maps,
    kinetics_run,
    kinetics_settings,
    kinetics_summary,
    kinetics_table,
    restore_kinetics_run,
    run_kinetics,
    set_kinetics_option,
)
from hypermri.visualization.signal_decay_tool import (
    FILTER_OPTIONS,
    SignalDecayState,
    confirm_signal_decay,
    new_signal_decay_state,
    set_signal_decay_option,
    signal_decay_filter_params,
    signal_decay_reference_curves,
    signal_decay_reference_name,
    signal_decay_settings,
)
from hypermri.visualization.spatial_overlay import (
    normalize_overlays,
    preferred_fit_variable,
)

_import_optional("anywidget")
_import_optional("cmap")

from hypermri.visualization.scan_view.options import (  # noqa: E402
    IDEAL_OVERLAY_NAME,
    KINETICS_OVERLAY_NAME,
    QUANTITATIVE_FIT_OVERLAY_NAME,
    SPECTRAL_DIM,
    SPECTRAL_FIT_OVERLAY_NAME,
)
from hypermri.visualization.scan_view.secondary_slices import (  # noqa: E402
    _follow_map,
)


def _stored_fit_mismatch(fit_results: xr.Dataset, data: xr.DataArray) -> str | None:
    """Return why a stored fit does not belong to the voxels of ``data``.

    Every dimension of ``fit_freqs`` other than ``metabolite`` must have the
    size of the same dimension of ``data``, or size 1. Returns None when the
    fit matches, else a short reason for the tool message.
    """
    for dim, size in fit_results["fit_freqs"].sizes.items():
        if dim == "metabolite" or size == 1:
            continue
        if data.sizes.get(dim) != size:
            return (
                f"its {dim} has {size} entries but the shown data have "
                f"{data.sizes.get(dim, 0)}"
            )
    return None


class _Tools:
    """Python half of the analysis tools: fit, curve fit, signal decay and IDEAL of :class:`ScanView`."""

    # ── spectral fit tool ────────────────────────────────────────────────

    def _fit_input(self, curve_dim: str = SPECTRAL_DIM) -> xr.DataArray:
        """Return the samples a fit of the shown curves fits.

        While the display averages repetitions, a fit fits that mean, as
        :func:`~hypermri.analysis.repetitions.average_repetitions` of the
        shown range; its results record the range. A curve along
        ``repetition_idx`` keeps every repetition, as the curve panel does.
        """
        averaged = self._averaged_repetitions()
        if averaged is None or curve_dim == "repetition_idx":
            return self._data
        return average_repetitions(self._data, *averaged)

    def _fit_tool_offered(self) -> bool:
        """Whether the shown data are spectra the spectral fit tool can fit."""
        return (
            self._spectroscopic
            and self._variable is None
            and self._curve_dim == SPECTRAL_DIM
        )

    def _fit_tool_listed(self) -> bool:
        """Whether the tool menu lists the spectral fit tool.

        Besides spectra, multi-echo data with the echoes as curve list it:
        choosing the tool shows their echoes as spectrum
        (:meth:`_open_fit_tool_on_echoes`).
        """
        return self._fit_tool_offered() or (
            self._echo_spectrum is not None and self._variable is None
        )

    def _open_fit_tool_on_echoes(self) -> None:
        """Show multi-echo data as spectra when the spectral fit tool is chosen.

        Does nothing when the shown data are already spectra or have no echo
        spectrum.
        """
        if self._echo_spectrum is None or self._fit_tool_offered():
            return
        self.set_echoes_as_spectrum(True)

    def _echoes_as_curve(self) -> xr.DataArray | None:
        """Return the echoes as curve while they are shown as spectrum.

        The curve-fit and IDEAL tools fit along ``echo_idx``. While multi-echo
        data are shown as spectrum, the menu still lists them and choosing
        one shows the echoes as curve again (:meth:`_close_echo_spectrum`).
        None when the view has no echo spectrum, shows the echoes as curve,
        shows a fit-result variable or holds aligned spectra.
        """
        if (
            self._echo_spectrum is None
            or self._data is self._echo_spectrum[0]
            or self._variable is not None
            or self._before_alignment is not None
        ):
            return None
        return self._echo_spectrum[0]

    def _close_echo_spectrum(self) -> None:
        """Show multi-echo data with the echoes as curve for an echo tool.

        Does nothing unless the echoes are shown as spectrum and can be
        switched back (:meth:`_echoes_as_curve`).
        """
        if self._echoes_as_curve() is not None:
            self.set_echoes_as_spectrum(False)

    def _send_fit_tool(self) -> None:
        """Send the peak table and settings of the spectral fit tool to the browser."""
        self._fit_tool = {
            **fit_tool_settings(self._fit_tool_state),
            "offered": self._fit_tool_listed(),
            "fitted": self._fit is not None,
            "aligned": self._before_alignment is not None,
            "earlier_fit": "" if self._earlier_fit is None else self._earlier_fit[0],
            "search_bands": self._search_bands(),
            "history": self._fit_history.browser_items(),
        }
        self._update_fit_starts()

    def _seeding_fit(self) -> xr.Dataset | None:
        """Return the earlier fit that gives a spectral fit its start values.

        Only an earlier fit with the repetition averaging of the fitted
        spectra (:meth:`_fit_input`) seeds, because only then are its voxels
        the same.
        """
        earlier = None if self._earlier_fit is None else self._earlier_fit[1]
        averaged = self._averaged_repetitions()
        if earlier is not None and averaged_range(earlier) != averaged:
            return None
        return earlier

    def _update_fit_starts(self) -> None:
        """Send the start values a fit run gives the table rows in the selected voxel.

        Rows that start from the earlier fit start at a different value in
        every voxel; the values come from
        :func:`~hypermri.visualization.fit_tool.voxel_start_values`. Empty
        while the spectral fit tool is not offered.
        """
        if not self._fit_tool_offered():
            self._fit_starts = []
            return
        self._fit_starts = voxel_start_values(
            self._fit_tool_state,
            self._seeding_fit(),
            self.state.spatial.slice_indices,
        )

    def _search_bands(self) -> list[dict[str, list[float] | None]]:
        """Return the frequency search range of every table line.

        Per row ``{"Hz": [low, high], "ppm": [low, high] or None}``: the start
        frequency plus and minus half the search width, in both spectral
        units so the curve panel can draw it in the shown one. ``ppm`` is None
        when the data have no ppm calibration.
        """
        bands = []
        for peak in self._fit_tool_state.peaks:
            half = 0.5 * float(peak.freq_range_hz)
            hz = [float(peak.freq_hz) - half, float(peak.freq_hz) + half]
            try:
                ppm = freq_hz_to_ppm(freq_hz=np.asarray(hz), scan=self._model.data_obj)
                ppm = None if ppm is None else [float(value) for value in ppm]
            except (TypeError, ValueError, KeyError, AttributeError):
                ppm = None
            bands.append({"Hz": hz, "ppm": ppm})
        return bands

    def _load_stored_fit(self) -> None:
        """Show a spectral fit stored on the scan and keep it as start values.

        The fit of :func:`~hypermri.visualization.fit_tool.stored_fit` becomes
        the hidden overlay "spectral_fit" (its maps and fitted spectra) and the source
        of start values for the spectral fit tool. A fit whose voxel dimensions do not
        match the shown data, or a fit of aligned spectra while the acquired
        spectra are shown, is not used; the tool message says why.
        """
        if not self._fit_tool_offered():
            return
        found = stored_fit(self._scan)
        if found is None:
            return
        name, fit_results, fit_params = found
        try:
            reason = _stored_fit_mismatch(
                fit_results, fitted_data(self._data, fit_results)
            )
        except ValueError as error:
            reason = str(error)
        if reason is None and "frequency_alignment_offset_hz" in getattr(
            getattr(self._scan, "data_review", None), "coords", {}
        ):
            reason = "it belongs to aligned spectra"
        if reason is not None:
            self._fit_tool_state.message = f"Stored fit {name} not used: {reason}."
            return
        self._earlier_fit = (name, fit_results)
        if fit_params is not None:
            self._fit = (fit_params, fit_results)
            self._record_fit_run("stored fit", keep_settings=False)
        if SPECTRAL_FIT_OVERLAY_NAME not in self._overlays:
            overlays, _ = normalize_overlays(
                {SPECTRAL_FIT_OVERLAY_NAME: fit_results},
                self.state.spatial.coordinate_mode,
                geometry_reference=self._data,
            )
            first_overlay = not self._overlays
            self._overlays = {**self._overlays, **overlays}
            self._overlay_cache = None
            overlay = self.state.overlay
            if overlay.active_variable not in self._overlay_names():
                overlay.active_variable = (
                    f"{SPECTRAL_FIT_OVERLAY_NAME}_"
                    f"{preferred_fit_variable(fit_results.data_vars)}"
                )
                self._restore_overlay_range()
            if first_overlay:
                # Shown only when the overlay is switched on.
                overlay.visible = False
        self._fit_tool_state.message = (
            f"Stored fit {name} shown as overlay {SPECTRAL_FIT_OVERLAY_NAME!r}; "
            "'Lines from fit' takes its lines and start values."
        )

    def _apply_browser_fit_action(self, content: dict[str, Any]) -> None:
        """Dispatch one spectral fit tool message from the browser."""
        if not self._fit_tool_offered():
            raise ValueError(
                "Fit tool: the shown data are not spectra along acquisition_idx."
            )
        tool = self._fit_tool_state
        action = content.get("action")
        if action == "detect":
            detect_peaks(tool, self._fit_input())
        elif action == "add_at_cursor":
            add_peak(tool, self._cursor_frequency_hz())
        elif action == "edit":
            edit_peak(
                tool, int(content["row"]), str(content["column"]), content["value"]
            )
        elif action == "remove":
            remove_peak(tool, int(content["row"]))
        elif action == "option":
            set_fit_option(tool, str(content["name"]), content["value"])
        elif action == "run":
            self._run_fit_tool()
        elif action == "lines_from_fit":
            if self._earlier_fit is None:
                raise ValueError(
                    "Fit tool: there is no earlier fit to take lines from."
                )
            lines_from_fit(tool, self._earlier_fit[1])
        elif action == "save":
            self._save_fit_from_browser(content, "spectral", tool)
        elif action == "refit_voxel":
            self._refit_selected_voxel()
        elif action == "next_problem":
            self._select_next_problem_voxel()
        elif action == "residual_line":
            fit_params, fit_results = self._shown_fit("Line from residual")
            add_residual_line(
                tool,
                fitted_data(self._data, fit_results),
                fit_params,
                self.state.spatial.slice_indices,
                (float(content["low_hz"]), float(content["high_hz"])),
            )
        elif action == "show_run":
            self._show_fit_run(int(content["index"]))
        elif action == "align":
            self._align_spectra()
        elif action == "undo_align":
            self._undo_alignment()
        else:
            raise ValueError(f"Fit tool: unknown action {action!r}.")

    def _cursor_frequency_hz(self) -> float:
        """Return the frequency in Hz of the spectral cursor."""
        axis = frequency_axis_hz(self._data)
        index = self.state.spectral.selected_spectral_index or 0
        return float(axis[min(max(int(index), 0), axis.size - 1)])

    def _run_fit_tool(self) -> None:
        """Fit all voxels, store the fit on the scan and show it.

        While repetitions are averaged, the mean is fitted (see
        :meth:`_fit_input`). Start values come only from an earlier fit with
        the same averaging, because its voxels are the same.
        """
        data = self._fit_input()
        fit_params, fit_results = run_fit(
            self._fit_tool_state,
            data,
            scan=self._scan,
            earlier_fit=self._seeding_fit(),
        )
        carry_averaged_range(fit_params, data)
        carry_averaged_range(fit_results, data)
        self._show_fit(fit_params, fit_results)
        self._record_fit_run("fit")

    def _record_fit_run(self, kind: str, *, keep_settings: bool = True) -> None:
        """Add the shown fit with the tool's table to the fit history.

        The run remembers the data it belongs to and the alignment state,
        so that showing it again also brings back aligned or acquired
        spectra. It becomes the highlighted run.
        """
        fit_params, fit_results = self._shown_fit("Fit history")
        run = fit_run(
            self._fit_tool_state,
            self._fit_history.next_number,
            kind,
            fit_params,
            fit_results,
            keep_settings=keep_settings,
        )
        self._fit_history.record(run, (self._data, self._before_alignment))

    def _show_fit_run(self, index: int) -> None:
        """Show an earlier fit of the history with its table and settings.

        The fit becomes the shown fit again (overlay, fitted spectra, start
        values of the next fit and the fit stored on the scan), and the view
        shows the spectra it was fitted to.
        """
        run, (data, before_alignment) = self._fit_history.select(index)
        restore_fit_run(self._fit_tool_state, run)
        self._data = data
        self._before_alignment = before_alignment
        self._show_fit(run.fit_params, run.fit_results)
        self._fit_history.shown = index

    def _shown_fit(self, step: str) -> tuple[xr.Dataset, xr.Dataset]:
        """Return the fit of the shown spectra, or fail naming ``step``."""
        if self._fit is None:
            raise ValueError(f"{step}: fit all voxels first.")
        return self._fit

    def _refit_selected_voxel(self) -> None:
        """Fit the selected voxel again with the table and show the result."""
        fit_params, fit_results = self._shown_fit("Refit voxel")
        updated = refit_voxel(
            self._fit_tool_state,
            fitted_data(self._data, fit_results),
            fit_params,
            fit_results,
            self.state.spatial.slice_indices,
            scan=self._scan,
        )
        self._show_fit(fit_params, updated)
        self._record_fit_run("refit voxel")

    def _select_next_problem_voxel(self) -> None:
        """Select the next voxel in the order of fit problems.

        A voxel in another slice moves the map to that slice, as a linked
        pointer does.
        """
        _, fit_results = self._shown_fit("Next problem voxel")
        indices = self.state.spatial.slice_indices
        target = next_problem_voxel(self._fit_tool_state, fit_results, indices)
        plane_moved = any(
            indices.get(dim, 0) != index
            for dim, index in target.items()
            if dim not in self._spatial_dims
        )
        indices.update(target)
        if plane_moved:
            self._map_plane_moved()
        self._render()

    def _align_spectra(self) -> None:
        """Show the spectra shifted to the weighted mean fitted frequency.

        The view shows the aligned copy and its shifted fit; the scan keeps
        its acquired data and gets the aligned fit and samples under the
        review names of :func:`store_fit_on_scan`.
        """
        if self._fit is None:
            raise ValueError("Fit tool: run the fit before aligning the spectra.")
        if self._metabolite_split is not None:
            raise ValueError(
                "Fit tool: spectra of a view with a metabolite split cannot be aligned."
            )
        fit_params, fit_results = self._fit
        if averaged_range(fit_results) is not None:
            raise ValueError(
                "Fit tool: a fit of averaged repetitions cannot align the "
                "spectra; fit the individual repetitions (Repetitions: "
                "individual) to align them."
            )
        aligned, aligned_params, aligned_results = align_spectra(
            self._fit_tool_state, self._data, fit_params, fit_results, scan=self._scan
        )
        if self._before_alignment is None:
            self._before_alignment = (self._data, fit_params, fit_results)
        self._data = aligned
        self._show_fit(aligned_params, aligned_results)

    def _undo_alignment(self) -> None:
        """Show the spectra before the first alignment and their fit again."""
        if self._before_alignment is None:
            raise ValueError("Fit tool: the spectra are not aligned.")
        data, fit_params, fit_results = self._before_alignment
        self._before_alignment = None
        self._data = data
        self._show_fit(fit_params, fit_results)
        self._fit_tool_state.message = "Alignment undone."

    def _show_fit(self, fit_params: xr.Dataset, fit_results: xr.Dataset) -> None:
        """Keep a fit of the shown data, store it on the scan and show it.

        The fit also becomes the source of start values for the next fit.
        No run of the fit history is highlighted until the caller records or
        restores one.
        """
        self._fit = (fit_params, fit_results)
        self._fit_history.shown = None
        self._earlier_fit = ("last fit", fit_results)
        if self._scan is not None:
            store_fit_on_scan(
                self._scan,
                fit_params,
                fit_results,
                fitted_data(self._data, fit_results),
            )
        self._show_result_maps(
            SPECTRAL_FIT_OVERLAY_NAME,
            fit_results,
            preferred_fit_variable(fit_results.data_vars),
        )

    def _show_result_maps(
        self,
        name: str,
        result: xr.Dataset,
        variable: str,
        *,
        first_range_mode: str | None = None,
    ) -> None:
        """Show fit result maps as the overlay ``name`` and redraw.

        The overlay replaces an earlier one of the same name; ``variable``
        becomes the shown overlay map. Shown for the first time, it starts at
        its default colour range (see :meth:`ScanView.set_overlay`), in
        ``first_range_mode`` when given; later results keep the range mode
        and the limits the user chose.
        """
        overlays, _ = normalize_overlays(
            {name: result},
            self.state.spatial.coordinate_mode,
            geometry_reference=self._data,
        )
        overlay = self.state.overlay
        layer = f"{name}_{variable}"
        first_shown = layer not in self._overlay_ranges
        layer_changed = layer != overlay.active_variable
        if layer_changed:
            self._remember_overlay_range()
        self._overlays = {**self._overlays, **overlays}
        self._overlay_cache = None
        overlay.active_variable = layer
        overlay.visible = True
        _follow_map(overlay)
        if first_shown and first_range_mode is not None:
            overlay.range_mode = first_range_mode
        if first_shown or layer_changed:
            self._restore_overlay_range()
        self._overlay_ranges.setdefault(layer, None)
        self._render()
        self._controls = self._current_controls()
        self._update_fit_curves(force=True)
        self._update_roi_mean()

    # ── quantitative fit tool ─────────────────────────────────────────────────

    @property
    def quantitative_fit_result(self) -> xr.Dataset | None:
        """Result of the last run of the quantitative fit tool, or None.

        Returns
        -------
        xarray.Dataset or None
            The fit result of :func:`~hypermri.visualization.curve_fit_tool.run_curve_fit`
            (for example ``adc`` in mm²/s, ``t2`` or ``t1`` in ms), with the
            voxel dimensions of the shown data. It is kept in the view until
            the next run; :meth:`save_fit` stores a copy on the plotted object.
        """
        return None if self._curve_fit is None else self._curve_fit[1]

    def _shown_curve_model(self) -> CurveModel | None:
        """Return the curve-fit model of the shown curve axis, or None."""
        if self._variable is not None:
            return None
        return curve_model(self._data, self._curve_dim, self._curve_fit_state)

    def _send_curve_fit_tool(self) -> None:
        """Send model and settings of the quantitative fit tool to the browser.

        While multi-echo data are shown as spectrum, the settings describe
        the model of the echoes as curve, which choosing the tool shows.
        """
        model = self._shown_curve_model()
        echoes = self._echoes_as_curve()
        if model is None and echoes is not None:
            model = curve_model(echoes, ECHO_DIM, self._curve_fit_state)
        self._curve_fit_tool = {
            **curve_fit_settings(self._curve_fit_state, model),
            "fitted": self._curve_fit is not None
            and model is not None
            and self._curve_fit[0] == model,
            "history": self._curve_fit_history.browser_items(),
        }

    def _apply_browser_curve_fit_action(self, content: dict[str, Any]) -> None:
        """Dispatch one curve-fit message from the browser."""
        action = content.get("action")
        if action == "option":
            set_curve_fit_option(
                self._curve_fit_state, str(content.get("name")), content.get("value")
            )
        elif action == "run":
            self._run_curve_fit()
        elif action == "test":
            self._run_curve_test_fit()
        elif action == "show_run":
            self._show_curve_fit_run(int(content["index"]))
        elif action == "save":
            self._save_fit_from_browser(content, "quantitative", self._curve_fit_state)
        else:
            raise ValueError(f"ScanView: unknown curve-fit action {action!r}.")

    def _required_curve_model(self) -> CurveModel:
        """Return the curve-fit model of the shown curve axis or raise."""
        model = self._shown_curve_model()
        if model is None:
            raise ValueError(
                "Curve fit: choose b-values, echoes or inversion times as curve axis."
            )
        return model

    def _run_curve_fit(self) -> None:
        """Fit the model of the curve axis in all voxels and show the maps.

        The map is then shown alone: overlay opacity 1, map opacity 0 above
        an anatomy. The first map of a model starts at its default colour
        range in overlay units; later fits keep the range the user chose.
        """
        model = self._required_curve_model()
        data = self._fit_input(model.dim)
        result = carry_averaged_range(
            run_curve_fit(data, model, self._curve_fit_state), data
        )
        self._curve_fit_history.record(
            curve_fit_run(
                self._curve_fit_state,
                self._curve_fit_history.next_number,
                model,
                result,
            )
        )
        self._curve_fit_state.message = curve_fit_summary(model, result)
        self.state.overlay.alpha = 1.0
        if self._anatomy_data() is not None:
            self.state.anatomy.opacity = 0.0
        self._show_curve_fit(self._curve_fit_history.runs[-1])

    def _show_curve_fit_run(self, index: int) -> None:
        """Show an earlier fit of the curve-fit history with its settings.

        The fit becomes the shown curve fit again (overlay ``curve_fit``,
        fit curves, result table and the fit "Save fit" stores). The display
        settings the user chose stay.
        """
        run, _ = self._curve_fit_history.select(index)
        restore_curve_fit_run(self._curve_fit_state, run)
        self._show_curve_fit(run)

    def _show_curve_fit(self, run: CurveFitRun) -> None:
        """Make a run of the curve-fit history the shown fit and draw its map."""
        self._curve_fit = (run.curve_model, run.result)
        self._curve_test_fit = None
        self._show_result_maps(
            QUANTITATIVE_FIT_OVERLAY_NAME,
            run.result,
            run.curve_model.result_variable,
            first_range_mode="Values",
        )

    def _run_curve_test_fit(self) -> None:
        """Fit the model in the selected voxel only and show its curve and values."""
        model = self._required_curve_model()
        indices = self.state.spatial.slice_indices
        data = self._fit_input(model.dim)
        result = carry_averaged_range(
            run_curve_test_fit(data, model, self._curve_fit_state, indices), data
        )
        self._curve_test_fit = (model, self._curve_voxel(model), result)
        self._curve_fit_state.message = curve_test_fit_summary(model, result)
        self._update_fit_curves(force=True)

    def _curve_voxel(self, model: CurveModel) -> dict[str, int]:
        """Return the selected voxel: its index along every non-curve dimension."""
        indices = self.state.spatial.slice_indices
        return {
            dim: int(indices.get(dim, 0)) for dim in self._data.dims if dim != model.dim
        }

    def _selected_curve_fit(
        self,
    ) -> tuple[CurveModel, xr.Dataset, dict[str, int], bool] | None:
        """Return the curve fit that answers for the selected voxel, or None.

        A test fit of the selected voxel comes first, then the fit of all
        voxels. Returns (model, result, voxel indices in the result, whether
        it is a test fit); None when no fit belongs to the shown curve axis.
        """
        if self._variable is not None:
            return None
        if self._curve_test_fit is not None:
            model, voxel, result = self._curve_test_fit
            if model.dim == self._curve_dim and voxel == self._curve_voxel(model):
                return model, result, {}, True
        if self._curve_fit is not None:
            model, result = self._curve_fit
            if model.dim == self._curve_dim:
                return model, result, self.state.spatial.slice_indices, False
        return None

    def _curve_fit_curves(self) -> list[dict[str, Any]]:
        """Return fit curve and residual of the selected voxel for the curve panel."""
        selected = self._selected_curve_fit()
        if selected is None:
            return []
        model, result, indices, _ = selected
        selection = self._selection_from_state(n_curve=max(self._curve_x.size, 1))
        measured = self._plane_curves[selection["row"], selection["column"]]
        parameters = voxel_parameters(result, indices)
        raw_measured = None
        if self.state.spectral.spec_part == "Rephased":
            # Reuse the measured curve's own phase and sign, instead of the
            # fit curve estimating its own, which need not agree. Built as
            # run_curve_test_fit selects a voxel: dimensions of the fit
            # input itself, not of self._data (repetition averaging may
            # have removed one).
            fit_source = self._fit_input(model.dim)
            selected_indices = self.state.spatial.slice_indices
            voxel = {
                dim: min(max(int(selected_indices.get(dim, 0)), 0), size - 1)
                for dim, size in fit_source.sizes.items()
                if dim != model.dim
            }
            raw_measured = np.asarray(fit_source.isel(voxel).values).reshape(-1)
        curves = curve_fit_curves(
            model,
            parameters,
            self._curve_x,
            measured,
            self.state,
            raw_measured=raw_measured,
        )
        note = self._other_average_note(result)
        if note is None or not curves:
            return curves
        # The shown curve is not the fitted mean: no residual against it.
        fit = curves[0]
        return [{**fit, "name": f"{fit['name']} {note}", "dash": "dash"}]

    def _update_curve_fit_table(self) -> None:
        """Send the curve-fit values of the selected voxel to the browser."""
        selected = self._selected_curve_fit()
        if selected is None:
            self._curve_fit_table = {}
            return
        model, result, indices, test_fit = selected
        self._curve_fit_table = curve_fit_table(
            model, result, indices, test_fit=test_fit
        )

    # ── signal-decay tool ──────────────────────────────────────────────

    def _offer_signal_decay(self, prepared: Any, state: SignalDecayState) -> None:
        """Open the signal-decay tool for prepared CSI raw data.

        Used once by
        :func:`~hypermri.visualization.signal_decay.plot_signal_decay`, right
        after the view of ``prepared.original`` is built. Applies the
        starting filter, shows the filtered or unfiltered data and chooses
        the tool.
        """
        self._signal_decay = (prepared, state)
        self._filter_signal_decay()
        self.tool = "signal_decay"

    def _scan_offers_signal_decay(self) -> bool:
        """Return whether the scan of the view has CSI raw data for the tool.

        True for a scan with ``plot_signal_decay`` (CSI) whose raw data
        (``rawdatajob0`` or ``fid``) are loaded. Reads attributes only; the
        raw data are prepared when the tool is first chosen.
        """
        scan = self._scan
        if scan is None or not callable(getattr(scan, "plot_signal_decay", None)):
            return False
        handler = getattr(scan, "handler", None)
        return any(
            getattr(handler, name, None) is not None for name in ("rawdatajob0", "fid")
        )

    def _switch_signal_decay(self, chosen: bool) -> None:
        """Show the filtered raw data while the tool is chosen in a scan view.

        In a view of a CSI scan (not opened by
        :func:`~hypermri.visualization.signal_decay.plot_signal_decay`),
        choosing the tool the first time prepares the raw data of the scan
        (:class:`~hypermri.visualization.signal_decay._SignalDecayData`,
        no filter) and shows its reconstruction; choosing another tool shows
        the data of the view again. Filter and choices are kept for the next
        time. The raw data on the scan are never changed.
        """
        if self._signal_decay is not None and self._signal_decay_restore is None:
            return
        if chosen:
            if self._signal_decay is None:
                if not self._scan_offers_signal_decay():
                    return
                from hypermri.visualization.signal_decay import _SignalDecayData

                try:
                    prepared = _SignalDecayData(self._scan, None)
                except (ValueError, RuntimeError, NotImplementedError) as error:
                    self._signal_decay_prepare_error = (
                        f"Signal decay: the raw data of the scan cannot be "
                        f"prepared: {error}"
                    )
                    self._send_signal_decay_tool()
                    return
                self._signal_decay_restore = self._data
                self._offer_signal_decay(prepared, new_signal_decay_state(prepared))
            else:
                self._signal_decay_restore = self._data
                self._filter_signal_decay(refilter=False)
            return
        if self._signal_decay_restore is not None:
            self._show_data(self._signal_decay_restore)

    def _signal_decay_shows_raw_data(self) -> bool:
        """Return whether the view shows the data of the signal-decay tool."""
        if self._signal_decay is None:
            return False
        return self._signal_decay_restore is None or self.tool == "signal_decay"

    def _send_signal_decay_tool(self) -> None:
        """Send choices and decay curves of the signal-decay tool.

        Before the tool was first chosen in a view of a CSI scan with raw
        data, only ``{"offered": True, "pending": True, "message"}`` is sent.
        """
        if self._signal_decay is None:
            self._signal_decay_tool = (
                {
                    "offered": True,
                    "pending": True,
                    "message": self._signal_decay_prepare_error
                    or "Preparing the raw data of the scan …",
                }
                if self._scan_offers_signal_decay()
                else {}
            )
            return
        prepared, state = self._signal_decay
        repetition = int(self.state.spatial.slice_indices.get("repetition_idx", 0))
        self._signal_decay_tool = signal_decay_settings(
            state, prepared, repetition, filter_error=self._signal_decay_error
        )

    def _apply_browser_signal_decay_action(self, content: dict[str, Any]) -> None:
        """Dispatch one signal-decay message from the browser."""
        prepared, state = self._signal_decay
        action = content.get("action")
        if action == "option":
            name = str(content.get("name"))
            set_signal_decay_option(state, name, content.get("value"))
            state.message = ""
            if name in FILTER_OPTIONS or name == "shown_data":
                self._filter_signal_decay(refilter=name != "shown_data")
            elif name in ("show_reference", "show_residual"):
                self._update_signal_decay_reference()
        elif action == "confirm":
            if self._signal_decay_error is not None:
                raise ValueError(
                    "Signal decay: the filter cannot be applied, so it cannot "
                    f"be confirmed: {self._signal_decay_error}"
                )
            state.message = confirm_signal_decay(state, prepared)
        else:
            raise ValueError(f"ScanView: unknown signal-decay action {action!r}.")

    def _filter_signal_decay(self, *, refilter: bool = True) -> None:
        """Filter the raw data with the chosen filter and show the result.

        The view shows the reconstruction ``state.shown_data`` names
        (filtered, original or their difference), or the original one when
        the filter fails; the failure is kept for the tool's message and
        disables "Confirm". Nothing is shown while another tool is chosen
        in a scan view.
        """
        prepared, state = self._signal_decay
        if refilter:
            try:
                prepared.update(
                    signal_decay_filter_params(state, prepared.spatial_spacing_mm)
                )
            except (ValueError, RuntimeError, NotImplementedError) as error:
                self._signal_decay_error = str(error)
                state.message = f"Filter failed: {error}"
            else:
                self._signal_decay_error = None
        if self._signal_decay_error is None:
            try:
                shown = prepared.shown(state.shown_data)
            except ValueError as error:
                state.message = str(error)
                shown = prepared.original
        else:
            shown = prepared.original
        if self._signal_decay_shows_raw_data():
            self._show_data(shown)

    def _signal_decay_reference_data(self) -> xr.DataArray | None:
        """Return the reference reconstruction of the signal-decay tool, or None.

        None while the view does not show the data of the tool, the filter failed, the difference is
        shown or neither reference nor residual is switched on.
        """
        if (
            not self._signal_decay_shows_raw_data()
            or self._signal_decay_error is not None
        ):
            return None
        prepared, state = self._signal_decay
        name = signal_decay_reference_name(state)
        return None if name is None else prepared.shown(name)

    def _update_signal_decay_reference(self) -> None:
        """Send the reference curve and residual of the selected voxel.

        The reference reconstruction is processed like the shown data (same
        render state, spatial filter and image or k-space), once per render;
        the curve of the selected voxel is then taken from its curve block,
        so a new selection needs no new processing. Nothing is sent without
        a curve panel, without reference (see
        :func:`~hypermri.visualization.signal_decay_tool.signal_decay_reference_name`)
        or when the reference block does not match the shown block.
        """
        reference = self._signal_decay_reference_data()
        if reference is None or self._curve_dim is None:
            self._signal_decay_reference_block = None
            self._reference_curves = {}
            return
        cached = self._signal_decay_reference_block
        if cached is None or cached[0] is not reference:
            min_to_nan = self.state.spatial.min_to_nan
            self.state.spatial.min_to_nan = False
            try:
                payload = self._model.get_render_payload(
                    self._shown_data(data=reference),
                    self.state,
                    include_curve_block=True,
                )
            finally:
                self.state.spatial.min_to_nan = min_to_nan
            block = payload.curve_block
            cached = (
                reference,
                None if block is None else np.asarray(block, dtype=float),
            )
            self._signal_decay_reference_block = cached
        block = cached[1]
        if block is None or block.shape != self._plane_curves.shape:
            self._reference_curves = {}
            return
        selection = self._selection_from_state(n_curve=max(self._curve_x.size, 1))
        row, column = selection["row"], selection["column"]
        curves = signal_decay_reference_curves(
            self._signal_decay[1],
            self._curve_x,
            self._plane_curves[row, column],
            block[row, column],
        )
        self._reference_curves = (
            {
                "row": row,
                "column": column,
                "x": self._curve_x.tolist(),
                "curves": curves,
            }
            if curves
            else {}
        )

    # ── IDEAL tool ─────────────────────────────────────────────────────

    @property
    def ideal_result(self) -> xr.Dataset | None:
        """Result of the last run of the IDEAL tool, or None.

        Returns
        -------
        xarray.Dataset or None
            The result of :func:`~hypermri.visualization.ideal_tool.run_ideal`:
            complex ``fit_amps`` (signal units, dimension ``metabolite``
            last) and, when fitted, ``field_offset`` in Hz. It is kept in the
            view until the next run; :meth:`save_fit` stores a copy on the
            plotted object. The overlay ``"ideal"``
            shows the magnitude maps of it (:func:`~hypermri.visualization.ideal_tool.ideal_maps`).
        """
        return self._ideal

    def _send_ideal_tool(self) -> None:
        """Send the settings of the IDEAL tool to the browser.

        While multi-echo data are shown as spectrum, the settings describe
        the echoes as curve, which choosing the tool shows.
        """
        # A shown fit-result variable is no echo signal.
        data = self._data
        curve_dim = self._curve_dim if self._variable is None else None
        echoes = self._echoes_as_curve()
        if echoes is not None:
            data, curve_dim = echoes, ECHO_DIM
        self._ideal_tool = {
            **ideal_settings(self._ideal_state, data, curve_dim),
            "fitted": self._ideal is not None,
            "history": self._ideal_history.browser_items(),
        }

    def _apply_browser_ideal_action(self, content: dict[str, Any]) -> None:
        """Dispatch one IDEAL message from the browser."""
        action = content.get("action")
        if action == "option":
            set_ideal_option(
                self._ideal_state, str(content.get("name")), content.get("value")
            )
        elif action == "run":
            self._run_ideal()
        elif action == "show_run":
            self._show_ideal_run(int(content["index"]))
        elif action == "save":
            self._save_fit_from_browser(content, "ideal", self._ideal_state)
        else:
            raise ValueError(f"ScanView: unknown IDEAL action {action!r}.")

    def _run_ideal(self) -> None:
        """Separate the components in all voxels and show their maps."""
        if self._variable is not None or self._curve_dim != "echo_idx":
            raise ValueError("IDEAL: choose the echoes (echo_idx) as curve axis.")
        result = run_ideal(self._data, self._ideal_state)
        self._ideal_history.record(
            ideal_run(self._ideal_state, self._ideal_history.next_number, result)
        )
        self._ideal_state.message = ideal_summary(result)
        self._show_ideal(result)

    def _show_ideal_run(self, index: int) -> None:
        """Show an earlier run of the IDEAL history with its settings."""
        run, _ = self._ideal_history.select(index)
        restore_ideal_run(self._ideal_state, run)
        self._show_ideal(run.result)

    def _show_ideal(self, result: xr.Dataset) -> None:
        """Make an IDEAL result the shown one and draw its maps."""
        self._ideal = result
        maps = ideal_maps(result)
        self._show_result_maps(IDEAL_OVERLAY_NAME, maps, next(iter(maps.data_vars)))

    # ── kinetics tool ──────────────────────────────────────────────────

    @property
    def kinetics_result(self) -> xr.Dataset | None:
        """Result of the last run of the kinetics tool, or None.

        Returns
        -------
        xarray.Dataset or None
            The result of
            :func:`~hypermri.analysis.spectroscopy.fit_pyruvate_lactate_kinetics`
            for the current fit of the spectral fit tool: ``k_pl_per_s`` and the
            other rates and T1 values per voxel, the model curves and the
            fit status. None before a run or after a new spectral fit. The
            overlay ``"kinetics"`` shows its maps
            (:func:`~hypermri.visualization.kinetics_tool.kinetics_maps`).
        """
        return None if self._current_kinetics() is None else self._kinetics[1]

    def _current_kinetics(self) -> tuple[xr.Dataset, xr.Dataset, str, str] | None:
        """Return the kinetics run that belongs to the current spectral fit."""
        if self._kinetics is None or self._fit is None:
            return None
        return self._kinetics if self._kinetics[0] is self._fit[1] else None

    def _scan_flip_angle_deg(self) -> float | None:
        """Return the excitation flip angle of the plotted scan, or None."""
        try:
            angle = float(getattr(self._scan, "flipangle_deg", None))
        except (TypeError, ValueError, AttributeError, KeyError):
            return None
        return angle if np.isfinite(angle) else None

    def _frame_times(self) -> xr.DataArray | None:
        """Return the ``time`` coordinate of the data along the repetitions."""
        time = self._data.coords.get("time")
        if time is None or time.dims != (KINETICS_TIME_DIM,):
            return None
        return time

    def _send_kinetics_tool(self) -> None:
        """Send the settings of the kinetics tool to the browser.

        The tool is not offered while the view averages repetitions: the
        kinetics follow the signal along the repetitions.
        """
        fit_results = None if self._fit is None else self._fit[1]
        if self._averaged_repetitions() is not None:
            fit_results = None
        axis_has_time = self._frame_times() is not None or (
            fit_results is not None
            and "time" in fit_results.get("fit_amps", xr.DataArray()).coords
        )
        self._kinetics_tool = {
            **kinetics_settings(
                self._kinetics_state,
                fit_results,
                scan_flip_angle_deg=self._scan_flip_angle_deg(),
                axis_has_time=axis_has_time,
            ),
            "fitted": self._current_kinetics() is not None,
            "history": self._kinetics_history_items(),
        }

    def _kinetics_history_items(self) -> list[dict[str, Any]]:
        """Return the kinetics history; a run counts as shown only with its fit."""
        items = self._kinetics_history.browser_items()
        if self._current_kinetics() is None:
            for item in items:
                item["shown"] = False
        return items

    def _apply_browser_kinetics_action(self, content: dict[str, Any]) -> None:
        """Dispatch one kinetics message from the browser."""
        action = content.get("action")
        if action == "option":
            set_kinetics_option(
                self._kinetics_state, str(content.get("name")), content.get("value")
            )
        elif action == "run":
            self._run_kinetics()
        elif action == "show_run":
            self._show_kinetics_run(int(content["index"]))
        else:
            raise ValueError(f"ScanView: unknown kinetics action {action!r}.")

    def _run_kinetics(self) -> None:
        """Fit kPL in every voxel of the spectral fit and show the kPL map."""
        if self._fit is None:
            raise ValueError(
                "Kinetics: fit the spectra with the spectral fit tool first."
            )
        if self._averaged_repetitions() is not None:
            raise ValueError(
                "Kinetics: the view averages the repetitions; choose "
                "Repetitions: individual to fit the kinetics."
            )
        fit_results = self._fit[1]
        result, pyruvate, lactate = run_kinetics(
            fit_results,
            self._kinetics_state,
            scan_flip_angle_deg=self._scan_flip_angle_deg(),
            frame_times=self._frame_times(),
        )
        run = kinetics_run(
            self._kinetics_state,
            self._kinetics_history.next_number,
            fit_results,
            result,
            pyruvate,
            lactate,
        )
        self._kinetics_history.record(run)
        self._kinetics_state.message = kinetics_summary(result)
        self._show_kinetics(run)

    def _show_kinetics_run(self, index: int) -> None:
        """Show an earlier run of the kinetics history with its settings.

        A kinetics run belongs to one spectral fit. When another spectral
        fit is shown, that fit of the fit history is shown again first.
        """
        run, _ = self._kinetics_history.select(index)
        if self._fit is None or self._fit[1] is not run.fit_results:
            spectral = next(
                (
                    position
                    for position, spectral_run in enumerate(self._fit_history.runs)
                    if spectral_run.fit_results is run.fit_results
                ),
                None,
            )
            if spectral is None:
                raise ValueError(
                    f"Kinetics history: the spectral fit of kinetics fit "
                    f"{run.number} is no longer in the fit history; run the "
                    "kinetics fit again on the shown spectral fit."
                )
            self._show_fit_run(spectral)
        restore_kinetics_run(self._kinetics_state, run)
        self._show_kinetics(run)

    def _show_kinetics(self, run: KineticsRun) -> None:
        """Make a kinetics run the shown one: map, result table and courses."""
        self._kinetics = (
            run.fit_results,
            run.result,
            run.pyruvate_name,
            run.lactate_name,
        )
        self._show_result_maps(
            KINETICS_OVERLAY_NAME, kinetics_maps(run.result), "k_pl_per_s"
        )
        self._update_kinetics_table()
        self._update_fit_amplitude_course()

    def _update_kinetics_table(self) -> None:
        """Send the kinetics results of the selected voxel to the browser."""
        kinetics = self._current_kinetics()
        self._kinetics_table = (
            {}
            if kinetics is None
            else kinetics_table(kinetics[1], self.state.spatial.slice_indices)
        )
