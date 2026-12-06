"""Numerical fluxes and limited reconstructions for conservation laws."""

import numpy as np


def ghost_cells(state, boundary, odd_component=None):
    """Pad the final axis with one periodic, outflow, or reflective ghost."""
    if boundary == "periodic":
        left, right = state[..., -1:], state[..., :1]
    elif boundary == "outflow":
        left, right = state[..., :1], state[..., -1:]
    elif boundary == "wall":
        if odd_component is None:
            raise ValueError("specify which component changes sign at a wall")
        left, right = state[..., :1].copy(), state[..., -1:].copy()
        left[odd_component] *= -1
        right[odd_component] *= -1
    else:
        raise ValueError("boundary must be periodic, outflow, or wall")
    return np.concatenate((left, state, right), axis=-1)


def flux_divergence(flux, dx):
    """Difference the two outward face fluxes of each cell."""
    return np.diff(flux, axis=-1) / dx


def upwind_flux(left, right, velocity):
    """Godunov flux for a constant-speed scalar transport equation."""
    return velocity * np.where(velocity >= 0, left, right)


def burgers_flux(left, right):
    """Godunov flux for q_t + (q²/2)_x = 0, including transonic fans."""
    flux_left, flux_right = left**2 / 2, right**2 / 2
    expansion = np.where(left >= 0, flux_left, np.where(right <= 0, flux_right, 0))
    compression = np.where(left + right >= 0, flux_left, flux_right)
    return np.where(left <= right, expansion, compression)


def minmod(*differences):
    """Choose the smallest magnitude for slopes that agree in sign."""
    values = np.stack(np.broadcast_arrays(*differences))
    return np.where(
        (values > 0).all(axis=0), values.min(axis=0),
        np.where((values < 0).all(axis=0), values.max(axis=0), 0),
    )


def reconstruct(padded, boundary, limiter):
    """Return left and right interface traces from padded scalar averages."""
    if limiter == "constant":
        return padded[..., :-1], padded[..., 1:]
    back = padded[..., 1:-1] - padded[..., :-2]
    forward = padded[..., 2:] - padded[..., 1:-1]
    if limiter == "minmod":
        slope = minmod(back, forward)
    elif limiter == "mc":
        slope = minmod(2 * back, (back + forward) / 2, 2 * forward)
    else:
        raise ValueError("limiter must be constant, minmod, or mc")
    slope = ghost_cells(slope, boundary)
    return (
        padded[..., :-1] + slope[..., :-1] / 2,
        padded[..., 1:] - slope[..., 1:] / 2,
    )


def rusanov_flux(left, right, flux_left, flux_right, max_speed):
    """Combine the average physical flux with local Lax–Friedrichs dissipation."""
    return (flux_left + flux_right - max_speed * (right - left)) / 2


def hll_flux(left, right, flux_left, flux_right, lower, upper):
    """Compute an HLL flux from estimates of the fastest left and right waves."""
    lower = np.minimum(lower, 0)
    upper = np.maximum(upper, 0)
    numerator = upper * flux_left - lower * flux_right + lower * upper * (right - left)
    width = upper - lower
    flux = np.zeros_like(numerator, dtype=np.result_type(numerator, float))
    return np.divide(numerator, width, out=flux, where=width > 0)
