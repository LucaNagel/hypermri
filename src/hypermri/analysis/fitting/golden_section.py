"""Vectorized golden-section fit of a monoexponential decay.

:func:`fit_exponential_decay` fits ``y = scale * exp(-decay * x)`` and
:func:`fit_exponential_decay_with_offset` fits
``y = offset + scale * exp(-decay * x)``, independently for every "pixel"
along the leading axes of an array. The inversion-recovery model
``A * (1 - 2*exp(-t/T1)) + B`` is also ``fit_exponential_decay_with_offset``
under ``offset = A + B``, ``scale = -2*A``: its decay never reaches zero, so
it needs no dedicated no-offset fitter the way T2/ADC-style decay to zero
does. A golden-section search finds the decay rate; the linear parameters
(scale, and offset if present) are solved in closed form at each candidate
decay. ``y`` is treated as complex; real input returns a scale/offset
without imaginary part. Weights and physical units are the caller's
responsibility.
"""

from __future__ import annotations

import numpy as np

_INVPHI = (np.sqrt(5) - 1) / 2  # 1 / golden ratio


def fit_exponential_decay(
    x: np.ndarray,
    y: np.ndarray,
    bounds: tuple[float, float],
    tol: float = 1e-6,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit ``y = scale * exp(-decay * x)`` per pixel via golden-section search.

    Assumes the sum-of-squared-errors curve over ``decay`` has a single
    minimum within ``bounds`` for every pixel.

    Parameters
    ----------
    x : numpy.ndarray, shape (n_x,)
        Real sample positions, shared by every pixel.
    y : numpy.ndarray, shape (..., n_x)
        Measured finite samples; cast to complex128. Samples to leave out
        need weight 0 and any finite value, because 0 * NaN is NaN.
    bounds : tuple of float
        ``(low, high)`` search range of the decay rate in 1/unit of ``x``,
        finite with ``low < high``.
    tol : float, optional
        Absolute precision of the fitted decay rate, in 1/unit of ``x``.
    weights : numpy.ndarray or None, optional
        Non-negative per-sample weight, broadcastable to ``y`` (0 excludes a
        sample). None weights every sample equally.

    Returns
    -------
    decay, scale, sse : numpy.ndarray
        Each shaped like ``y.shape[:-1]``. ``scale`` is complex when ``y``
        is complex and has an imaginary part of zero for real input.
        A pixel with only zero weights has a NaN scale and no usable decay.

    Examples
    --------
    >>> x = np.array([0.0, 1.0, 2.0])
    >>> decay, scale, sse = fit_exponential_decay(x, 3 * np.exp(-x / 2), (0.1, 5))
    >>> round(float(decay), 4)
    0.5
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.complex128)
    pixel_shape = y.shape[:-1]
    y_flat = y.reshape(-1, y.shape[-1])
    w_flat = _flat_weights(weights, y.shape)

    def sse_only(decay):
        sse, _ = _sse_and_scale(decay, x, y_flat, w_flat)
        return sse

    # A pixel weighted entirely to zero (e.g. every sample masked out by a
    # caller) divides 0/0 in the closed-form scale; its result is unusable
    # either way, so the expected warning is silenced rather than raised.
    with np.errstate(invalid="ignore"):
        decay_fit = _golden_section_minimize(sse_only, bounds, tol, y_flat.shape[0])
        sse_fit, scale_fit = _sse_and_scale(decay_fit, x, y_flat, w_flat)
    return (
        decay_fit.reshape(pixel_shape),
        scale_fit.reshape(pixel_shape),
        sse_fit.reshape(pixel_shape),
    )


def fit_exponential_decay_with_offset(
    x: np.ndarray,
    y: np.ndarray,
    bounds: tuple[float, float],
    tol: float = 1e-6,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit ``y = offset + scale * exp(-decay * x)`` per pixel via golden section.

    Same contract as :func:`fit_exponential_decay`; ``offset`` is solved
    jointly with ``scale`` in closed form (2-basis-function normal
    equations) at each candidate decay.

    Returns
    -------
    decay, scale, offset, sse : numpy.ndarray
        Each shaped like ``y.shape[:-1]``; ``scale``/``offset`` are complex
        when ``y`` is complex, real for real input.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.complex128)
    pixel_shape = y.shape[:-1]
    y_flat = y.reshape(-1, y.shape[-1])
    w_flat = _flat_weights(weights, y.shape)

    def sse_only(decay):
        sse, _, _ = _sse_scale_and_offset(decay, x, y_flat, w_flat)
        return sse

    with np.errstate(invalid="ignore"):
        decay_fit = _golden_section_minimize(sse_only, bounds, tol, y_flat.shape[0])
        sse_fit, scale_fit, offset_fit = _sse_scale_and_offset(
            decay_fit, x, y_flat, w_flat
        )
    return (
        decay_fit.reshape(pixel_shape),
        scale_fit.reshape(pixel_shape),
        offset_fit.reshape(pixel_shape),
        sse_fit.reshape(pixel_shape),
    )


def _flat_weights(weights, y_shape: tuple[int, ...]) -> np.ndarray:
    """Return weights broadcast to `y_shape` and flattened like the pixel batch."""
    if weights is None:
        return np.ones(y_shape[-1], dtype=np.float64)
    return np.broadcast_to(np.asarray(weights, dtype=np.float64), y_shape).reshape(
        -1, y_shape[-1]
    )


def _golden_section_minimize(sse_only, bounds, tol, n_pixels: int) -> np.ndarray:
    """Return the per-pixel decay minimizing ``sse_only``, via golden section.

    The bracket shrinks by ``_INVPHI`` every iteration regardless of a
    pixel's data, so the iteration count needed to reach ``tol`` is fixed.
    """
    low = np.full(n_pixels, bounds[0], dtype=float)
    high = np.full(n_pixels, bounds[1], dtype=float)
    n_iter = int(np.ceil(np.log(tol / (bounds[1] - bounds[0])) / np.log(_INVPHI)))

    left_probe = high - _INVPHI * (high - low)
    right_probe = low + _INVPHI * (high - low)
    f_left_probe = sse_only(left_probe)
    f_right_probe = sse_only(right_probe)

    for _ in range(n_iter):
        take_left = f_left_probe < f_right_probe

        reused_probe = np.where(take_left, left_probe, right_probe)
        reused_f = np.where(take_left, f_left_probe, f_right_probe)

        low = np.where(take_left, low, left_probe)
        high = np.where(take_left, right_probe, high)

        # One new probe per pixel per iteration; the other is reused.
        candidate = np.where(
            take_left,
            high - _INVPHI * (high - low),
            low + _INVPHI * (high - low),
        )
        f_candidate = sse_only(candidate)

        left_probe = np.where(take_left, candidate, reused_probe)
        right_probe = np.where(take_left, reused_probe, candidate)
        f_left_probe = np.where(take_left, f_candidate, reused_f)
        f_right_probe = np.where(take_left, reused_f, f_candidate)

    return (low + high) / 2


def _sse_and_scale(decay, x, y, w):
    """Weighted closed-form scale and SSE of the no-offset model, per pixel."""
    X = np.exp(-decay[:, None] * x[None, :])
    wX = w * X
    scale = np.sum(wX * y, axis=-1) / np.sum(wX * X, axis=-1)
    resid = y - scale[:, None] * X
    sse = np.sum(w * np.real(resid * np.conj(resid)), axis=-1)
    return sse, scale


def _sse_scale_and_offset(decay, x, y, w):
    """Weighted closed-form scale, offset and SSE of the offset model, per pixel."""
    X = np.exp(-decay[:, None] * x[None, :])
    S11 = np.sum(w, axis=-1)
    S12 = np.sum(w * X, axis=-1)
    S22 = np.sum(w * X * X, axis=-1)
    b1 = np.sum(w * y, axis=-1)
    b2 = np.sum(w * X * y, axis=-1)

    det = S11 * S22 - S12**2
    offset = (S22 * b1 - S12 * b2) / det
    scale = (S11 * b2 - S12 * b1) / det

    resid = y - offset[:, None] - scale[:, None] * X
    sse = np.sum(w * np.real(resid * np.conj(resid)), axis=-1)
    return sse, scale, offset
