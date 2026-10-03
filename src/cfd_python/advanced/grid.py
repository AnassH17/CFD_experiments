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
