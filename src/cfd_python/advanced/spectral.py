"""Fourier pseudo-spectral methods for periodic incompressible flow."""

from dataclasses import dataclass
from math import isfinite, pi
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class PeriodicBox:
    """Uniform periodic samples in [y, x] order with no duplicate endpoints."""

    nx: int
    ny: int
    lx: float = 2 * pi
    ly: float = 2 * pi

    def __post_init__(self):
        if any(not isinstance(n, Integral) or n < 6 for n in (self.nx, self.ny)):
            raise ValueError("periodic axes require at least six samples")
        if not (isfinite(self.lx) and isfinite(self.ly) and self.lx > 0 and self.ly > 0):
            raise ValueError("periodic lengths must be finite and positive")

    @property
    def shape(self):
        return self.ny, self.nx

    @property
    def dx(self):
        return self.lx / self.nx

    @property
    def dy(self):
        return self.ly / self.ny

    @property
    def coordinates(self):
        return np.arange(self.nx) * self.dx, np.arange(self.ny) * self.dy

    @property
    def wave_numbers(self):
        kx = 2 * pi * np.fft.fftfreq(self.nx, self.dx)
        ky = 2 * pi * np.fft.fftfreq(self.ny, self.dy)
        return kx[None, :], ky[:, None]


def _field(box, field):
    field = np.asarray(field, dtype=float)
    if field.shape != box.shape or not np.isfinite(field).all():
        raise ValueError("field must be finite and match the periodic box")
    return field


def _inverse(modes):
    return np.fft.ifft2(modes).real


def derivatives(box, field):
    """Return first Fourier derivatives along x and y."""
    modes = np.fft.fft2(_field(box, field))
    kx, ky = box.wave_numbers
    return _inverse(1j * kx * modes), _inverse(1j * ky * modes)
