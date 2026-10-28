"""Poisson and Laplace problems on rectangular grids with fixed boundaries."""

import math

import numpy as np
from scipy.fft import dstn, idstn


def _validate(field, dx, dy):
    if field.ndim != 2 or min(field.shape) < 3 or not np.isfinite(field).all():
        raise ValueError("the grid must be a finite 2D array, at least 3 by 3")
    if not (math.isfinite(dx) and dx > 0 and math.isfinite(dy) and dy > 0):
        raise ValueError("dx and dy must be finite and positive")


def laplacian(field, dx, dy):
    """Return the five-point Laplacian at interior nodes, in [y, x] order."""
    field = np.asarray(field, dtype=float)
    _validate(field, dx, dy)
    center = field[1:-1, 1:-1]
    return (
        (field[1:-1, :-2] - 2 * center + field[1:-1, 2:]) / dx**2
        + (field[:-2, 1:-1] - 2 * center + field[2:, 1:-1]) / dy**2
    )


def _sine_eigenvalues(count, spacing):
    mode = np.arange(1, count + 1)
    return -4 * np.sin(np.pi * mode / (2 * (count + 1)))**2 / spacing**2


def solve_poisson(source, dx, dy, *, boundary=None):
    """Solve ∇²q = source at interior nodes with Dirichlet edge values.

    The source is node-centered and its outer ring is ignored. Only the outer
    ring of boundary is used. Without boundary, the edges are zero.
    """
    source = np.asarray(source, dtype=float)
    _validate(source, dx, dy)
    result = np.zeros_like(source)
    if boundary is not None:
        boundary = np.asarray(boundary, dtype=float)
        if boundary.shape != source.shape or not np.isfinite(boundary).all():
            raise ValueError("boundary must be finite and match the source shape")
        result[[0, -1], :] = boundary[[0, -1], :]
        result[:, [0, -1]] = boundary[:, [0, -1]]

    forcing = source[1:-1, 1:-1] - laplacian(result, dx, dy)
    ny, nx = forcing.shape
    eigenvalues = _sine_eigenvalues(ny, dy)[:, None] + _sine_eigenvalues(nx, dx)
    modes = dstn(forcing, type=1, norm="ortho") / eigenvalues
    result[1:-1, 1:-1] = idstn(modes, type=1, norm="ortho")
    return result


def solve_laplace(boundary, dx, dy):
    """Solve the zero-source Dirichlet problem for the supplied edge values."""
    return solve_poisson(np.zeros(np.shape(boundary)), dx, dy, boundary=boundary)
