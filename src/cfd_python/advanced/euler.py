"""One-dimensional ideal-gas dynamics in conservative form."""

from math import isfinite

import numpy as np

from .explicit import forward_euler, integrate
from .fv import flux_divergence, ghost_cells, hll_flux, rusanov_flux


def _check_gamma(gamma):
    if not isfinite(gamma) or gamma <= 1:
        raise ValueError("gamma must be finite and greater than one")


def conserved(density, velocity, pressure, gamma=1.4):
    """Convert primitives to [density, momentum, total energy] per unit volume."""
    _check_gamma(gamma)
    rho, u, p = np.broadcast_arrays(
        np.asarray(density, dtype=float), np.asarray(velocity, dtype=float),
        np.asarray(pressure, dtype=float),
    )
    if not all(np.isfinite(a).all() for a in (rho, u, p)) or np.any((rho <= 0) | (p <= 0)):
        raise ValueError("states must be finite with positive density and pressure")
    return np.stack((rho, rho * u, p / (gamma - 1) + rho * u**2 / 2))


def primitive(state, gamma=1.4):
    """Recover density, velocity, and pressure from conservative variables."""
    _check_gamma(gamma)
    rho, momentum, energy = np.asarray(state, dtype=float)
    if not np.isfinite(rho).all() or np.any(rho <= 0):
        raise ValueError("density must be finite and positive")
    u = momentum / rho
    p = (gamma - 1) * (energy - momentum * u / 2)
    if not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError("pressure must be finite and positive")
    return rho, u, p


def sound_speed(density, pressure, gamma=1.4):
    """Return the ideal-gas acoustic speed for positive thermodynamic states."""
    return np.sqrt(gamma * np.asarray(pressure) / density)


def _flux(state, u, pressure):
    rho, momentum, energy = state
    return np.stack((momentum, rho * u**2 + pressure, u * (energy + pressure)))


def physical_flux(state, gamma=1.4):
    """Return the physical Euler flux in the conserved variables."""
    _, u, pressure = primitive(state, gamma)
    return _flux(state, u, pressure)


def _wave_data(left, right, gamma):
    rho_l, u_l, p_l = primitive(left, gamma)
    rho_r, u_r, p_r = primitive(right, gamma)
    a_l = sound_speed(rho_l, p_l, gamma)
    a_r = sound_speed(rho_r, p_r, gamma)
    lower = np.minimum(u_l - a_l, u_r - a_r)
    upper = np.maximum(u_l + a_l, u_r + a_r)
    return (rho_l, u_l, p_l), (rho_r, u_r, p_r), lower, upper


def interface_flux(left, right, *, gamma=1.4, method="hll"):
    """Approximate the intercell Euler flux from the two input states."""
    data_l, data_r, lower, upper = _wave_data(left, right, gamma)
    flux_l = _flux(left, data_l[1], data_l[2])
    flux_r = _flux(right, data_r[1], data_r[2])
    if method == "hll":
        return hll_flux(left, right, flux_l, flux_r, lower, upper)
    if method == "rusanov":
        speed = np.maximum(np.abs(lower), np.abs(upper))
        return rusanov_flux(left, right, flux_l, flux_r, speed)
    raise ValueError("method must be hll or rusanov")


def solve(grid, initial, duration, *, gamma=1.4, cfl=0.45, boundary="outflow", method="hll"):
    """Evolve gas cell averages with first-order interface states."""
    initial = np.asarray(initial, dtype=float)
    if initial.shape != (3, grid.cells):
        raise ValueError("expected three conserved components per cell")
    primitive(initial, gamma)
    if cfl > 0.5:
        raise ValueError("use cfl <= 0.5 for Euler")
    if boundary not in ("outflow", "periodic", "wall") or method not in ("hll", "rusanov"):
        raise ValueError("unsupported Euler boundary or flux method")

    def rate(q):
        rho, u, p = primitive(q, gamma)
        return np.max(np.abs(u) + sound_speed(rho, p, gamma)) / grid.dx

    def tendency(q):
        padded = ghost_cells(q, boundary, odd_component=1)
        flux = interface_flux(padded[:, :-1], padded[:, 1:], gamma=gamma, method=method)
        return -flux_divergence(flux, grid.dx)

    result = integrate(initial, duration, cfl, rate, tendency, forward_euler)
    primitive(result.values, gamma)
    return result
