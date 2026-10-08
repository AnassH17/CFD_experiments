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
