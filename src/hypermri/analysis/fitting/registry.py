"""Legacy fitting registry containing adapters to scientific domain workflows.

DCE and quantitative defaults are compatibility views of explicit domain maps;
named fits and the generic facade use domain execution directly. Registry
aliases, such as the result model names, are supported model names. Registry
construction reads no acquired data, fits no curves and creates no result cache.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import xarray as xr

PrepareParamsCallable = Callable[
    [xr.DataArray | None, dict | xr.Dataset | None, bool],
    xr.Dataset | None,
]
FitCallable = Callable[
    [xr.DataArray | None, dict | xr.Dataset | None, bool],
    xr.Dataset | None,
]
ReconstructCallable = Callable[..., xr.DataArray]


@dataclass(slots=True)
class FittingModelSpec:
    """Registry description for a fitting model.

    Parameters
    ----------
    model : str
        Name that selects the model, for example ``"t1"``, ``"tofts"`` or
        ``"fid_pseudo_inv"``. It is the value of the model module's ``MODEL``
        constant and the name accepted by ``fit`` and ``prepare_fit_params``.
    aliases : tuple of str, optional
        Further names that select the same model, for example the model name
        stored in fit results of older versions.
    prepare_params : callable or None, optional
        Called as ``prepare_params(data, fit_params, return_params_info)``;
        returns the prepared options as an ``xarray.Dataset`` or None.
    fit : callable or None, optional
        Called as ``fit(data, fit_params, return_params_info)``; returns the
        fitted parameter maps or None when only the options are checked.
    reconstruct : callable or None, optional
        Model function that computes the signal from fitted parameters.
    describe_params : callable or None, optional
        Returns the description of the model's fit options.

    Notes
    -----
    The specification holds references only; creating it fits nothing and
    reads no data.
    """

    model: str
    aliases: tuple[str, ...] = ()
    prepare_params: PrepareParamsCallable | None = None
    fit: FitCallable | None = None
    reconstruct: ReconstructCallable | None = None
    describe_params: Callable[..., object] | None = None


@dataclass(slots=True)
class FittingRegistry:
    """In-memory registry for fitting models and aliases."""

    _models: dict[str, FittingModelSpec] = field(default_factory=dict)
    _aliases: dict[str, str] = field(default_factory=dict)

    def register(self, spec: FittingModelSpec) -> FittingModelSpec:
        self._models[spec.model] = spec
        self._aliases[spec.model] = spec.model
        for alias in spec.aliases:
            self._aliases[alias] = spec.model
        return spec

    def get(self, model_name: str) -> FittingModelSpec:
        canonical_name = self._aliases.get(model_name)
        if canonical_name is None:
            raise KeyError(model_name)
        return self._models[canonical_name]

    def resolve_name(self, model_name: str) -> str:
        return self.get(model_name).model

    def resolve_result_model(self, result_ds: xr.Dataset) -> FittingModelSpec:
        model_name = result_ds.attrs.get("model_name")
        if not model_name:
            raise KeyError("model_name")
        return self.get(model_name)

    def list_models(self) -> tuple[str, ...]:
        return tuple(self._models)


_REGISTRY = FittingRegistry()
_DEFAULTS_REGISTERED = False


def _normalize_quantitative_fit_params(
    fit_params: dict | xr.Dataset | None,
) -> dict | None:
    if fit_params is None:
        return None
    if isinstance(fit_params, xr.Dataset):
        return dict(fit_params.attrs)
    return fit_params


def register_default_models() -> None:
    """Populate the legacy registry with adapters for existing fitting models.

    Returns
    -------
    None
        The shared registry is populated on the first call; later calls are
        deterministic no-ops. DCE and quantitative fit adapters delegate to their
        domain dictionaries and contain no numerical implementation. Each
        model is also registered under its documented aliases.
        This imports model definitions without fitting or reading acquired data.
    """
    global _DEFAULTS_REGISTERED
    if _DEFAULTS_REGISTERED:
        return

    from hypermri.analysis.dce.model_selection import _DCE_MODELS
    from hypermri.analysis.quantitative.fitting import _QUANTITATIVE_MODELS

    from . import spectroscopy
    from .models.quantitative import adc, b1, ideal, t1, t2

    quantitative_modules = {
        t1.MODEL: _QUANTITATIVE_MODELS[t1.MODEL][0],
        adc.MODEL: _QUANTITATIVE_MODELS[adc.MODEL][0],
        **{
            key: dce_model.module
            for key, dce_model in _DCE_MODELS.items()
            if getattr(dce_model.module, "_prepare_fit_params", None) is not None
        },
        b1.MODEL: _QUANTITATIVE_MODELS[b1.MODEL][0],
        ideal.MODEL: _QUANTITATIVE_MODELS[ideal.MODEL][0],
        t2.MODEL: _QUANTITATIVE_MODELS[t2.MODEL][0],
    }
    reconstructors = {
        t1.MODEL: t1.inversion_recovery_model,
        adc.MODEL: adc.monoexponential_adc_model,
        **{
            key: dce_model.module._reconstruct
            for key, dce_model in _DCE_MODELS.items()
            if getattr(dce_model.module, "_prepare_fit_params", None) is not None
        },
        b1.MODEL: b1.b1_sinusoidal_model,
        ideal.MODEL: None,
        t2.MODEL: t2.monoexponential_t2_model,
    }

    for model, mod in quantitative_modules.items():
        prepare_params = getattr(mod, "_prepare_fit_params", None)
        if prepare_params is None:
            prepare_params = getattr(mod, f"prepare_{model}_fit_params_dataset")
        aliases = (mod.RESULT_MODEL_NAME,) if mod.RESULT_MODEL_NAME != model else ()

        _REGISTRY.register(
            FittingModelSpec(
                model=model,
                aliases=aliases,
                prepare_params=lambda data, fit_params=None, return_params_info=False, *, _prepare=prepare_params: (
                    _prepare(data, fit_params, return_params_info)
                ),
                fit=lambda data, fit_params=None, return_params_info=False, *, _model=model: (
                    None
                    if return_params_info
                    else _fit_registered_prepared(data, _model, fit_params)
                ),
                reconstruct=reconstructors[model],
                describe_params=(
                    mod._describe_params
                    if hasattr(mod, "_describe_params")
                    else getattr(mod, f"get_{model}_params_info")
                ),
            )
        )

    from .models.spectroscopy import fid_model as fid_pseudo_inv

    _REGISTRY.register(
        FittingModelSpec(
            model=fid_pseudo_inv.MODEL,
            aliases=("FID", "fid", "fit_data_pseudo_inv"),
            prepare_params=lambda data, fit_params=None, return_params_info=False: (
                fit_params
                if isinstance(fit_params, xr.Dataset) and not return_params_info
                else spectroscopy.def_fit_params(
                    data=data,
                    fit_params=fit_params
                    if isinstance(fit_params, dict) or fit_params is None
                    else dict(fit_params.attrs),
                    return_params_info=return_params_info,
                )
            ),
            fit=lambda data, fit_params=None, return_params_info=False: (
                None
                if return_params_info
                else spectroscopy.fit_data_pseudo_inv(
                    data=data,
                    fit_params=fit_params
                    if isinstance(fit_params, xr.Dataset)
                    else spectroscopy.def_fit_params(
                        data=data,
                        fit_params=fit_params,
                    ),
                )
            ),
            reconstruct=fid_pseudo_inv.fid_model,
            describe_params=fid_pseudo_inv.get_fid_pseudo_inv_params_info,
        )
    )

    for model, dce_model in _DCE_MODELS.items():
        if getattr(dce_model.module, "_prepare_fit_params", None) is not None:
            continue
        _REGISTRY.register(
            FittingModelSpec(
                model=model,
                aliases=(),
                reconstruct=dce_model.module._reconstruct,
            )
        )

    _DEFAULTS_REGISTERED = True


def _fit_registered_prepared(data, model, fit_params):
    """Translate prepared legacy attributes and delegate to the scientific owner."""
    from hypermri.analysis.dce.execution import _fit_prepared_dce_maps
    from hypermri.analysis.dce.model_selection import _DCE_MODELS
    from hypermri.analysis.quantitative.fitting import _QUANTITATIVE_MODELS

    params = _normalize_quantitative_fit_params(fit_params)
    if model in _DCE_MODELS:
        return _fit_prepared_dce_maps(data, model, params)
    return _QUANTITATIVE_MODELS[model][1](data, xr.Dataset(attrs=params))


def get_registry() -> FittingRegistry:
    """Return the singleton fitting registry with defaults loaded."""
    register_default_models()
    return _REGISTRY
