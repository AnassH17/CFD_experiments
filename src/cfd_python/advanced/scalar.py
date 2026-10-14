"""Finite-volume advection and inviscid Burgers on a uniform line."""

from math import isfinite

import numpy as np

from .explicit import forward_euler, integrate, ssp_rk2
from .fv import burgers_flux, flux_divergence, ghost_cells, reconstruct, upwind_flux


def _solve(grid, initial, duration, cfl, boundary, limiter, flux, max_speed):
    initial = np.asarray(initial, dtype=float)
    if initial.shape != (grid.cells,) or not np.isfinite(initial).all():
        raise ValueError("initial cell averages must be finite and match the grid")
    if boundary not in ("periodic", "outflow"):
        raise ValueError("scalar boundary must be periodic or outflow")
    if limiter not in ("constant", "minmod", "mc"):
        raise ValueError("limiter must be constant, minmod, or mc")
    if limiter != "constant" and cfl > 0.5:
        raise ValueError("use cfl <= 0.5 with limited reconstruction")

    def tendency(q):
        left, right = reconstruct(ghost_cells(q, boundary), boundary, limiter)
        return -flux_divergence(flux(left, right), grid.dx)

    return integrate(
        initial, duration, cfl, lambda q: max_speed(q) / grid.dx, tendency,
        forward_euler if limiter == "constant" else ssp_rk2,
    )


def advection(grid, initial, duration, *, speed=1.0, cfl=0.45, boundary="periodic", limiter="mc"):
    """Translate scalar cell averages with a signed, constant transport speed."""
    if not isfinite(speed):
        raise ValueError("speed must be finite")
    return _solve(
        grid, initial, duration, cfl, boundary, limiter,
        lambda left, right: upwind_flux(left, right, speed), lambda q: abs(speed),
    )


def burgers(grid, initial, duration, *, cfl=0.45, boundary="periodic", limiter="mc"):
    """Evolve periodic or transmissive cell averages under Burgers' flux."""
    return _solve(
        grid, initial, duration, cfl, boundary, limiter, burgers_flux,
        lambda q: np.max(np.abs(q)),
    )
