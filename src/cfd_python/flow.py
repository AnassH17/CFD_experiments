"""Educational incompressible flow solver on a staggered Cartesian grid."""

from dataclasses import dataclass
import math

import numpy as np

from .projection import MACGrid, PressureProjector


@dataclass(frozen=True)
class FlowResult:
    grid: MACGrid
    u: np.ndarray
    v: np.ndarray
    pressure: np.ndarray
    time: float
    steps: int


def _momentum_rhs(field, west, east, south, north, u, v, grid, viscosity):
    dux = np.where(u >= 0, field - west, east - field) / grid.dx
    duy = np.where(v >= 0, field - south, north - field) / grid.dy
    laplacian = (
        (west - 2 * field + east) / grid.dx**2
        + (south - 2 * field + north) / grid.dy**2
    )
    return -u * dux - v * duy + viscosity * laplacian


def _provisional_velocity(grid, u, v, dt, viscosity, lid, force):
    u_next, v_next = u.copy(), v.copy()
    cell_u, cell_v = grid.cell_velocity(u, v)
    v_on_horizontal_faces = (cell_u[:-1] + cell_u[1:]) / 2

    # Tangential velocities at solid walls are prescribed halfway to ghost cells.
    u_south = np.concatenate((-u[:1], u[:-1]), axis=0)
    u_north = np.concatenate((u[1:], 2 * lid - u[-1:]), axis=0)
    v_inside = v[1:-1]
    if grid.periodic_x:
        active_u = slice(None)
        u_west, u_east = np.roll(u, 1, axis=1), np.roll(u, -1, axis=1)
        v_west, v_east = np.roll(v_inside, 1, axis=1), np.roll(v_inside, -1, axis=1)
        u_on_vertical_faces = (np.roll(cell_v, 1, axis=1) + cell_v) / 2
    else:
        active_u = slice(1, -1)
        u_west, u_east = u[:, :-2], u[:, 2:]
        v_west = np.concatenate((-v_inside[:, :1], v_inside[:, :-1]), axis=1)
        v_east = np.concatenate((v_inside[:, 1:], -v_inside[:, -1:]), axis=1)
        u_on_vertical_faces = (cell_v[:, :-1] + cell_v[:, 1:]) / 2

    u_inside = u[:, active_u]
    u_rhs = _momentum_rhs(
        u_inside, u_west, u_east, u_south[:, active_u], u_north[:, active_u],
        u_inside, u_on_vertical_faces, grid, viscosity,
    )
    v_rhs = _momentum_rhs(
        v_inside, v_west, v_east, v[:-2], v[2:],
        v_on_horizontal_faces, v_inside, grid, viscosity,
    )
    u_next[:, active_u] += dt * (u_rhs + force)
    v_next[1:-1] += dt * v_rhs
    return u_next, v_next


def _solve_flow(grid, duration, viscosity, lid, force, cfl):
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("duration must be finite and nonnegative")
    if not math.isfinite(viscosity) or viscosity <= 0:
        raise ValueError("viscosity must be finite and positive")
    if not math.isfinite(lid) or not math.isfinite(force):
        raise ValueError("lid speed and forcing must be finite")
    if not 0 < cfl <= 1:
        raise ValueError("cfl must be in (0, 1]")

    u, v = [np.zeros(shape) for shape in grid.velocity_shapes]
    pressure = np.zeros((grid.ny, grid.nx))
    time = 0.0
    steps = 0
    if duration == 0:
        return FlowResult(grid, u, v, pressure, time, steps)

    projector = PressureProjector(grid)
    # Reflected tangential ghost cells contribute an extra diagonal weight.
    diffusion_rate = 3 * viscosity * (1 / grid.dx**2 + 1 / grid.dy**2)
    while time < duration:
        rate = (
            max(abs(lid), np.max(np.abs(u))) / grid.dx
            + np.max(np.abs(v)) / grid.dy
            + diffusion_rate
        )
        remaining = duration - time
        step = min(remaining, cfl / rate)
        if time + step == time:
            raise FloatingPointError("the stable time step is too small to advance")
        u_star, v_star = _provisional_velocity(grid, u, v, step, viscosity, lid, force)
        u, v, pressure = projector.project(u_star, v_star, step)
        time += step
        steps += 1
    return FlowResult(grid, u, v, pressure, time, steps)


def cavity_flow(nx=32, ny=32, *, duration=2.0, viscosity=0.02, lid_speed=1.0, cfl=0.8):
    """Advance a unit-square cavity from rest with a translating top wall."""
    grid = MACGrid(nx, ny)
    return _solve_flow(grid, duration, viscosity, lid_speed, 0.0, cfl)


def channel_flow(
    nx=16, ny=24, *, duration=12.0, viscosity=0.1, force=0.2,
    length=2.0, height=1.0, cfl=0.8,
):
    """Advance a periodic channel from rest with uniform streamwise acceleration."""
    grid = MACGrid(nx, ny, length, height, periodic_x=True)
    return _solve_flow(grid, duration, viscosity, 0.0, force, cfl)


def poiseuille_profile(y, height, viscosity, force):
    """Evaluate the exact steady no-slip channel velocity at positions y."""
    if not (math.isfinite(height) and height > 0 and math.isfinite(viscosity) and viscosity > 0):
        raise ValueError("height and viscosity must be finite and positive")
    positions = np.asarray(y, dtype=float)
    if not math.isfinite(force) or not np.isfinite(positions).all():
        raise ValueError("positions and force must be finite")
    if np.any((positions < 0) | (positions > height)):
        raise ValueError("positions must lie between the walls")
    return force / (2 * viscosity) * positions * (height - positions)
