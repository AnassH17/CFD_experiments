"""Cell-centered Cartesian grids for finite-volume models."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class LineGrid:
    """A uniform domain partitioned into cell averages."""

    cells: int
    left: float = 0.0
    right: float = 1.0

    def __post_init__(self):
        if not isinstance(self.cells, Integral) or self.cells < 3:
            raise ValueError("cells must be an integer of at least three")
        if not (isfinite(self.left) and isfinite(self.right) and self.left < self.right):
            raise ValueError("domain bounds must be finite and increasing")

    @property
    def dx(self):
        return (self.right - self.left) / self.cells

    @property
    def faces(self):
        return np.linspace(self.left, self.right, self.cells + 1)

    @property
    def centers(self):
        return self.left + (np.arange(self.cells) + 0.5) * self.dx


def cell_averages(grid, profile, *, quadrature=4):
    """Average a vectorized smooth profile in each cell with Gauss quadrature."""
    if not isinstance(quadrature, Integral) or quadrature < 1:
        raise ValueError("quadrature must be a positive integer")
    nodes, weights = np.polynomial.legendre.leggauss(quadrature)
    samples = grid.centers[:, None] + grid.dx * nodes / 2
    values = np.broadcast_to(np.asarray(profile(samples), dtype=float), samples.shape)
    if not np.isfinite(values).all():
        raise ValueError("profile must be finite")
    return (values @ weights) / 2


def step_averages(grid, jump, left, right):
    """Average two constant states separated by a discontinuity at jump."""
    if not isfinite(jump):
        raise ValueError("jump location must be finite")
    left, right = np.broadcast_arrays(np.asarray(left, dtype=float), np.asarray(right, dtype=float))
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        raise ValueError("step states must be finite")
    fraction = np.clip((jump - grid.faces[:-1]) / grid.dx, 0, 1)
    return fraction * left[..., None] + (1 - fraction) * right[..., None]
