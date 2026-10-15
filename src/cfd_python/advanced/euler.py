"""One-dimensional ideal-gas dynamics in conservative form."""

from math import isfinite

import numpy as np


def _check_gamma(gamma):
    if not isfinite(gamma) or gamma <= 1:
        raise ValueError("gamma must be finite and greater than one")


def conserved(density, velocity, pressure, gamma=1.4):
    """Convert primitives to [density, momentum, total energy] per unit volume."""
    _check_gamma(gamma)
    rho, u, p = np.broadcast_arrays(density, velocity, pressure)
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
