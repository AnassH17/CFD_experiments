"""Steady 1D advection–diffusion with prescribed boundary values."""

from dataclasses import dataclass
from math import isfinite

import numpy as np


def _validate(speed, diffusivity, left_value, right_value):
    if not all(isfinite(q) for q in (speed, diffusivity, left_value, right_value)):
        raise ValueError("speed, diffusivity, and boundary values must be finite")
    if diffusivity <= 0:
        raise ValueError("diffusivity must be positive")


def exact_profile(grid, x, *, speed, diffusivity, left_value=0.0, right_value=1.0):
    """Return the steady exponential layer without overflow at large Péclet number."""
    _validate(speed, diffusivity, left_value, right_value)
    eta = (np.asarray(x, dtype=float) - grid.left) / (grid.right - grid.left)
    if not np.isfinite(eta).all() or np.any((eta < 0) | (eta > 1)):
        raise ValueError("locations must lie within the domain")
    peclet = speed * (grid.right - grid.left) / diffusivity
    if peclet == 0:
        weight = eta
    elif peclet > 0:
        weight = np.exp(peclet * (eta - 1)) * np.expm1(-peclet * eta) / np.expm1(-peclet)
    else:
        weight = np.expm1(peclet * eta) / np.expm1(peclet)
    return left_value + (right_value - left_value) * weight
