"""A compatible discrete divergence, gradient, and pressure projection."""

from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import factorized


@dataclass(frozen=True)
class MACGrid:
    """Cell-centered pressure and face-centered velocity in [y, x] order."""

    nx: int
    ny: int
    lx: float = 1.0
    ly: float = 1.0
    periodic_x: bool = False

    def __post_init__(self):
        if any(not isinstance(n, Integral) or n < 3 for n in (self.nx, self.ny)):
            raise ValueError("nx and ny must be integers of at least three")
        if not (math.isfinite(self.lx) and self.lx > 0 and math.isfinite(self.ly) and self.ly > 0):
            raise ValueError("domain lengths must be finite and positive")

    @property
    def dx(self):
        return self.lx / self.nx

    @property
    def dy(self):
        return self.ly / self.ny

    @property
    def centers(self):
        return (np.arange(self.nx) + 0.5) * self.dx, (np.arange(self.ny) + 0.5) * self.dy

    @property
    def velocity_shapes(self):
        u_width = self.nx if self.periodic_x else self.nx + 1
        return (self.ny, u_width), (self.ny + 1, self.nx)

    def divergence(self, u, v):
        """Return the net outward flux per unit volume in each cell."""
        u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        if (u.shape, v.shape) != self.velocity_shapes:
            raise ValueError("velocity arrays must match the face grids")
        du = np.roll(u, -1, axis=1) - u if self.periodic_x else np.diff(u, axis=1)
        return du / self.dx + np.diff(v, axis=0) / self.dy

    def gradient(self, pressure):
        """Return pressure differences on the faces, with zero wall-normal gradient."""
        pressure = np.asarray(pressure, dtype=float)
        if pressure.shape != (self.ny, self.nx):
            raise ValueError("pressure must match the cell grid")
        if self.periodic_x:
            gx = (pressure - np.roll(pressure, 1, axis=1)) / self.dx
        else:
            gx = np.zeros(self.velocity_shapes[0])
            gx[:, 1:-1] = np.diff(pressure, axis=1) / self.dx
        gy = np.zeros(self.velocity_shapes[1])
        gy[1:-1] = np.diff(pressure, axis=0) / self.dy
        return gx, gy

    def cell_velocity(self, u, v):
        """Average face velocities to cell centers for plots and diagnostics."""
        u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        if (u.shape, v.shape) != self.velocity_shapes:
            raise ValueError("velocity arrays must match the face grids")
        left = u if self.periodic_x else u[:, :-1]
        right = np.roll(u, -1, axis=1) if self.periodic_x else u[:, 1:]
        return (left + right) / 2, (v[:-1] + v[1:]) / 2


def _pressure_laplacian_1d(size, spacing, periodic):
    neighbors = np.ones(size - 1)
    matrix = diags((neighbors, -2 * np.ones(size), neighbors), (-1, 0, 1), format="lil")
    if periodic:
        matrix[0, -1] = matrix[-1, 0] = 1
    else:
        matrix[0, 0] = matrix[-1, -1] = -1
    return matrix.tocsc() / spacing**2


class PressureProjector:
    """Remove cell divergence using a reusable sparse pressure solve."""

    def __init__(self, grid):
        self.grid = grid
        x = _pressure_laplacian_1d(grid.nx, grid.dx, grid.periodic_x)
        y = _pressure_laplacian_1d(grid.ny, grid.dy, False)
        operator = kron(eye(grid.ny), x) + kron(y, eye(grid.nx))
        # Fix one pressure value to remove the constant null mode.
        self._solve = factorized(operator.tocsc()[1:, 1:])

    def project(self, u, v, dt=1.0):
        """Return corrected face velocities and zero-mean kinematic pressure."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        source = self.grid.divergence(u, v) / dt
        if not (np.isfinite(u).all() and np.isfinite(v).all()):
            raise ValueError("velocity must be finite")
        if np.any(v[[0, -1]]) or (not self.grid.periodic_x and np.any(u[:, [0, -1]])):
            raise ValueError("wall-normal velocity must be zero")

        source -= source.mean()
        pressure = np.zeros(source.size)
        pressure[1:] = self._solve(source.ravel()[1:])
        pressure = pressure.reshape(source.shape)
        pressure -= pressure.mean()
        gx, gy = self.grid.gradient(pressure)
        return u - dt * gx, v - dt * gy, pressure
