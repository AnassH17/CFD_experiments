"""One-dimensional shallow-water flow with wet and dry cells."""

from math import isfinite

import numpy as np

from .fv import hll_flux


def _check_gravity(gravity):
    if not isfinite(gravity) or gravity <= 0:
        raise ValueError("gravity must be finite and positive")


def conservative(depth, velocity):
    """Return [depth, discharge] for each point."""
    h, u = np.broadcast_arrays(np.asarray(depth, dtype=float), np.asarray(velocity, dtype=float))
    if not (np.isfinite(h).all() and np.isfinite(u).all()) or np.any(h < 0):
        raise ValueError("depth must be finite and nonnegative, and velocity finite")
    return np.stack((h, h * u))


def primitive(state):
    """Recover depth and velocity, assigning velocity zero in dry cells."""
    h, discharge = np.asarray(state, dtype=float)
    if not (np.isfinite(h).all() and np.isfinite(discharge).all()) or np.any(h < 0):
        raise ValueError("water state must be finite with nonnegative depth")
    if np.any((h == 0) & (discharge != 0)):
        raise ValueError("dry cells must have zero discharge")
    u = np.divide(discharge, h, out=np.zeros_like(h), where=h > 0)
    return h, u


def _flux(state, depth, velocity, gravity):
    return np.stack((state[1], state[1] * velocity + gravity * depth**2 / 2))


def physical_flux(state, gravity=9.81):
    """Return the discharge and hydrostatic-plus-advective momentum flux."""
    _check_gravity(gravity)
    return _flux(state, *primitive(state), gravity)


def interface_flux(left, right, gravity=9.81):
    """HLL flux using dry-bed front speeds at wet–dry interfaces."""
    _check_gravity(gravity)
    h_l, u_l = primitive(left)
    h_r, u_r = primitive(right)
    c_l, c_r = np.sqrt(gravity * h_l), np.sqrt(gravity * h_r)
    lower = np.minimum(u_l - c_l, u_r - c_r)
    upper = np.maximum(u_l + c_l, u_r + c_r)
    lower = np.where(h_l == 0, u_r - 2 * c_r, lower)
    upper = np.where(h_r == 0, u_l + 2 * c_l, upper)
    return hll_flux(
        left, right, _flux(left, h_l, u_l, gravity), _flux(right, h_r, u_r, gravity),
        lower, upper,
    )
