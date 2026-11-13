"""Fourier pseudo-spectral methods for periodic incompressible flow."""

from dataclasses import dataclass
from math import isfinite, pi
from numbers import Integral

import numpy as np

from .explicit import integrate, ssp_rk3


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


def _vorticity(box, vorticity):
    values = _field(box, vorticity)
    tolerance = 1e-12 * max(np.max(np.abs(values)), 1.0)
    if abs(values.mean()) > tolerance:
        raise ValueError("periodic vorticity must have zero mean")
    return values - values.mean()


def _velocity(modes, kx, ky, squared):
    psi = np.divide(modes, squared, out=np.zeros_like(modes), where=squared > 0)
    return _inverse(1j * ky * psi), _inverse(-1j * kx * psi)


def velocity_from_vorticity(box, vorticity):
    """Invert the periodic streamfunction Poisson equation for zero-mean velocity."""
    kx, ky = box.wave_numbers
    # Odd derivatives of real, even-length Nyquist modes vanish at every node.
    modes = np.fft.fft2(_vorticity(box, vorticity))
    if box.nx % 2 == 0:
        modes[:, box.nx // 2] = 0
    if box.ny % 2 == 0:
        modes[box.ny // 2, :] = 0
    return _velocity(modes, kx, ky, kx**2 + ky**2)


def dealias_mask(box):
    """Keep wave indices strictly below one third of each axis length."""
    mx = np.rint(box.nx * np.fft.fftfreq(box.nx))
    my = np.rint(box.ny * np.fft.fftfreq(box.ny))
    return (3 * np.abs(mx) < box.nx) & (3 * np.abs(my[:, None]) < box.ny)


@dataclass(frozen=True)
class VorticityFlow:
    vorticity: np.ndarray
    u: np.ndarray
    v: np.ndarray
    time: float
    steps: int


def solve(box, initial, duration, *, viscosity=0.01, cfl=0.35):
    """Advance the dealiased 2D Navier–Stokes vorticity equation with SSPRK3."""
    if not isfinite(viscosity) or viscosity < 0:
        raise ValueError("viscosity must be finite and nonnegative")
    if cfl > 0.5:
        raise ValueError("use cfl <= 0.5 with spectral advection")
    kx, ky = box.wave_numbers
    squared = kx**2 + ky**2
    keep = dealias_mask(box)
    initial_modes = np.fft.fft2(_vorticity(box, initial)) * keep
    initial_modes[0, 0] = 0
    diffusion_rate = viscosity * np.max(squared[keep])

    def rate(modes):
        u, v = _velocity(modes, kx, ky, squared)
        return np.max(np.abs(u)) / box.dx + np.max(np.abs(v)) / box.dy + diffusion_rate

    def tendency(modes):
        u, v = _velocity(modes, kx, ky, squared)
        wx, wy = _inverse(1j * kx * modes), _inverse(1j * ky * modes)
        convection = np.fft.fft2(u * wx + v * wy) * keep
        convection[0, 0] = 0
        return -convection - viscosity * squared * modes

    result = integrate(initial_modes, duration, cfl, rate, tendency, ssp_rk3)
    u, v = _velocity(result.values, kx, ky, squared)
    return VorticityFlow(_inverse(result.values), u, v, result.time, result.steps)


def taylor_green(box, time=0.0, viscosity=0.01):
    """Return a single decaying streamfunction mode and its exact velocity."""
    if not all(isfinite(q) and q >= 0 for q in (time, viscosity)):
        raise ValueError("time and viscosity must be finite and nonnegative")
    x, y = box.coordinates
    kx, ky = 2 * pi / box.lx, 2 * pi / box.ly
    xx, yy = kx * x[None, :], ky * y[:, None]
    squared = kx**2 + ky**2
    decay = np.exp(-viscosity * squared * time)
    u = decay * ky * np.sin(xx) * np.cos(yy)
    v = -decay * kx * np.cos(xx) * np.sin(yy)
    omega = decay * squared * np.sin(xx) * np.sin(yy)
    return VorticityFlow(omega, u, v, time, 0)


def invariants(flow):
    """Return area-averaged kinetic energy, enstrophy, and vorticity."""
    return {
        "energy": float(np.mean(flow.u**2 + flow.v**2) / 2),
        "enstrophy": float(np.mean(flow.vorticity**2) / 2),
        "mean_vorticity": float(np.mean(flow.vorticity)),
    }


def energy_spectrum(box, u, v):
    """Sum mode energies into shells of the fundamental wave-number width."""
    u_hat = np.fft.fft2(_field(box, u))
    v_hat = np.fft.fft2(_field(box, v))
    kx, ky = box.wave_numbers
    width = 2 * pi / max(box.lx, box.ly)
    shell = np.rint(np.hypot(kx, ky) / width).astype(int)
    weights = (np.abs(u_hat)**2 + np.abs(v_hat)**2) / (2 * u_hat.size**2)
    energies = np.bincount(shell.ravel(), weights=weights.ravel())
    return width * np.arange(energies.size), energies
