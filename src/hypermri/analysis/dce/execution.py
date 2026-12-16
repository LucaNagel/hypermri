"""Execute prepared DCE concentration maps without generic facade dispatch.

Existing model preparers own scientific defaults and validation. The shared
voxel executor retains float64 calculation, model-specific status/count dtypes,
labelled dimensions, coordinates and reconstruction metadata. Functions are
eager, deterministic for fixed options/backends and create no result cache.
"""

from __future__ import annotations

import xarray as xr

from hypermri.analysis.fitting.voxelwise import VoxelwiseExecutor


def _prepare_dce_params(data, model, fit_params=None, return_params_info=False):
    """Delegate once to the model's established parameter preparer."""
    from .model_selection import _DCE_MODELS

    prepare = getattr(_DCE_MODELS[model].module, "_prepare_fit_params", None)
    if prepare is None:
        raise ValueError(f"Model '{model}' does not provide parameter preparation.")
    return prepare(data, fit_params, return_params_info)


def _fit_dce_maps(data, model, fit_params=None, return_params_info=False):
    """Prepare once and run the existing model callback through one voxel loop.

    With ``return_params_info`` the options are prepared and validated, and
    None is returned without fitting; the public ``fit`` documents this
    validation-only mode.
    """
    if not isinstance(fit_params, xr.Dataset):
        fit_params = _prepare_dce_params(data, model, fit_params)
    if return_params_info:
        return None
    return _fit_prepared_dce_maps(data, model, dict(fit_params.attrs))


def _fit_prepared_dce_maps(data, model, params):
    """Run an already-prepared legacy or domain parameter mapping once."""
    from .model_selection import _DCE_MODELS

    module = _DCE_MODELS[model].module
    return VoxelwiseExecutor().execute(
        data=data,
        model=model,
        fit_params=params,
        single_voxel_fit_func=module._fit_voxel,
        output_param_names=module._output_param_names(params),
        dynamic_dim=params.get("dynamic_dim", "repetition_idx"),
        model_name=module.RESULT_MODEL_NAME,
    )
