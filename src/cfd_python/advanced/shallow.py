"""One-dimensional shallow-water flow with wet and dry cells."""

from math import isfinite

import numpy as np

from .explicit import forward_euler, integrate
from .fv import flux_divergence, ghost_cells, hll_flux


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


def hydrostatic_flux(left, right, bed_left, bed_right, gravity=9.81):
    """Return pressure-corrected fluxes for the cells on the two sides."""
    h_l, u_l = primitive(left)
    h_r, u_r = primitive(right)
    crest = np.maximum(bed_left, bed_right)
    h_face_l = np.maximum(0, h_l - (crest - bed_left))
    h_face_r = np.maximum(0, h_r - (crest - bed_right))
    flux = interface_flux(conservative(h_face_l, u_l), conservative(h_face_r, u_r), gravity)
    left_flux = flux.copy()
    right_flux = flux.copy()
    left_flux[1] += gravity * (h_l**2 - h_face_l**2) / 2
    right_flux[1] += gravity * (h_r**2 - h_face_r**2) / 2
    return left_flux, right_flux


def solve(grid, initial, duration, *, gravity=9.81, boundary="wall", bed=None, cfl=0.45):
    """Evolve shallow-water cell averages over a flat or variable bed."""
    _check_gravity(gravity)
    initial = np.asarray(initial, dtype=float)
    if initial.shape != (2, grid.cells):
        raise ValueError("expected depth and discharge for each grid cell")
    primitive(initial)
    if cfl > 0.5:
        raise ValueError("use cfl <= 0.5 for shallow water")
    if boundary not in ("wall", "outflow", "periodic"):
        raise ValueError("unsupported shallow-water boundary")
    padded_bed = None
    if bed is not None:
        bed = np.asarray(bed, dtype=float)
        if bed.shape != (grid.cells,) or not np.isfinite(bed).all():
            raise ValueError("bed elevations must be finite and match the grid")
        padded_bed = ghost_cells(bed, "outflow" if boundary == "wall" else boundary)

    def rate(q):
        h, u = primitive(q)
        return np.max(np.abs(u) + 2 * np.sqrt(gravity * h)) / grid.dx

    def tendency(q):
        padded = ghost_cells(q, boundary, odd_component=1)
        left, right = padded[:, :-1], padded[:, 1:]
        if padded_bed is None:
            return -flux_divergence(interface_flux(left, right, gravity), grid.dx)
        flux_l, flux_r = hydrostatic_flux(left, right, padded_bed[:-1], padded_bed[1:], gravity)
        return -(flux_l[:, 1:] - flux_r[:, :-1]) / grid.dx

    result = integrate(initial, duration, cfl, rate, tendency, forward_euler)
    primitive(result.values)
    return result


def dry_dam_reference(x, time, *, depth=1.0, gravity=9.81):
    """Ritter's flat-bed solution for stationary water to the left of x=0."""
    _check_gravity(gravity)
    if not isfinite(depth) or depth <= 0 or not isfinite(time) or time < 0:
        raise ValueError("depth must be positive and time nonnegative")
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("locations must be finite")
    if time == 0:
        return np.stack((np.where(x < 0, depth, 0), np.zeros_like(x)))
    speed = np.sqrt(gravity * depth)
    xi = x / time
    fan = (xi > -speed) & (xi < 2 * speed)
    wave_depth = (np.clip(2 * speed - xi, 0, 3 * speed)**2) / (9 * gravity)
    u = np.where(fan, 2 * (speed + xi) / 3, 0)
    return np.stack((wave_depth, u))
