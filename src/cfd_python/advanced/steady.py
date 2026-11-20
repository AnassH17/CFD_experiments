"""Steady 1D advection–diffusion with prescribed boundary values."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.linalg import solve_banded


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


@dataclass(frozen=True)
class SteadyTransport:
    values: np.ndarray
    flux: np.ndarray
    cell_peclet: float


def _flux_coefficients(speed, diffusivity, spacing, scheme):
    diffusion = diffusivity / spacing
    if scheme == "centered":
        return speed / 2 + diffusion, speed / 2 - diffusion
    if scheme == "upwind":
        return max(speed, 0) + diffusion, min(speed, 0) - diffusion
    if scheme == "fitted":
        # Bernoulli factors avoid subtracting two large convective fluxes.
        peclet = abs(speed) * spacing / diffusivity
        if peclet == 0:
            downstream = diffusion
        else:
            downstream = abs(speed) * np.exp(-peclet) / -np.expm1(-peclet)
        return downstream + max(speed, 0), -downstream + min(speed, 0)
    raise ValueError("scheme must be centered, upwind, or fitted")


def solve(grid, *, speed, diffusivity, left_value=0.0, right_value=1.0, scheme="upwind"):
    """Match the flux at all faces using a tridiagonal finite-volume system."""
    _validate(speed, diffusivity, left_value, right_value)
    a, b = _flux_coefficients(speed, diffusivity, grid.dx, scheme)
    left_a, left_b = _flux_coefficients(speed, diffusivity, grid.dx / 2, scheme)
    right_a, right_b = left_a, left_b
    if scheme == "centered":
        boundary_diffusion = 2 * diffusivity / grid.dx
        left_a, left_b = speed + boundary_diffusion, -boundary_diffusion
        right_a, right_b = boundary_diffusion, speed - boundary_diffusion

    matrix = np.zeros((3, grid.cells))
    matrix[0, 1:] = b
    matrix[1] = a - b
    matrix[1, 0] = a - left_b
    matrix[1, -1] = right_a - b
    matrix[2, :-1] = -a
    rhs = np.zeros(grid.cells)
    rhs[0] = left_a * left_value
    rhs[-1] = -right_b * right_value

    values = solve_banded((1, 1), matrix, rhs)
    flux = np.concatenate((
        [left_a * left_value + left_b * values[0]],
        a * values[:-1] + b * values[1:],
        [right_a * values[-1] + right_b * right_value],
    ))
    return SteadyTransport(values, flux, speed * grid.dx / diffusivity)
