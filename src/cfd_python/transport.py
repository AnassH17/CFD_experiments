"""Explicit time stepping for transport on uniform periodic grids."""

import math

import numpy as np


def _field(values, ndim):
    field = np.array(values, dtype=float, copy=True)
    if field.ndim != ndim or any(size < 3 for size in field.shape):
        raise ValueError(f"expected a {ndim}D field with at least three points per axis")
    if not np.isfinite(field).all():
        raise ValueError("initial field must be finite")
    return field


def _positive(value, name):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _nonnegative(value, name):
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


def _advance(field, duration, cfl, rate, tendency):
    _nonnegative(duration, "duration")
    if not 0 < cfl <= 1:
        raise ValueError("cfl must be in (0, 1]")

    time = 0.0
    while time < duration:
        inverse_step = rate(field)
        remaining = duration - time
        step = min(remaining, cfl / inverse_step) if inverse_step else remaining
        if time + step == time:
            raise FloatingPointError("the stable time step is too small to advance")
        field += step * tendency(field)
        time += step
    return field


def _upwind(field, speed, spacing, axis):
    backward = field - np.roll(field, 1, axis=axis)
    forward = np.roll(field, -1, axis=axis) - field
    return (np.maximum(speed, 0) * backward + np.minimum(speed, 0) * forward) / spacing


def advection_1d(initial, dx, duration, speed=1.0, *, cfl=0.8):
    """Solve q_t + speed q_x = 0 with first-order upwind flux."""
    _positive(dx, "dx")
    if not math.isfinite(speed):
        raise ValueError("speed must be finite")
    return _advance(
        _field(initial, 1), duration, cfl,
        lambda q: abs(speed) / dx,
        lambda q: -_upwind(q, speed, dx, 0),
    )


def _second_difference(field, spacing, axis):
    return (
        np.roll(field, 1, axis=axis) - 2 * field + np.roll(field, -1, axis=axis)
    ) / spacing**2


def diffusion_1d(initial, dx, duration, diffusivity=0.05, *, cfl=0.8):
    """Solve q_t = diffusivity q_xx with a centered second difference."""
    _positive(dx, "dx")
    _nonnegative(diffusivity, "diffusivity")
    return _advance(
        _field(initial, 1), duration, cfl,
        lambda q: 2 * diffusivity / dx**2,
        lambda q: diffusivity * _second_difference(q, dx, 0),
    )


def _burgers_flux(field):
    right = np.roll(field, -1)
    signal_speed = np.maximum(np.abs(field), np.abs(right))
    return 0.25 * (field**2 + right**2) - 0.5 * signal_speed * (right - field)


def burgers_1d(initial, dx, duration, viscosity=0.0, *, cfl=0.8):
    """Solve q_t + (q²/2)_x = viscosity q_xx with conservative Rusanov flux."""
    _positive(dx, "dx")
    _nonnegative(viscosity, "viscosity")

    def tendency(q):
        flux = _burgers_flux(q)
        return -(flux - np.roll(flux, 1)) / dx + viscosity * _second_difference(q, dx, 0)

    return _advance(
        _field(initial, 1), duration, cfl,
        lambda q: np.max(np.abs(q)) / dx + 2 * viscosity / dx**2,
        tendency,
    )


def _advection_tendency(field, u, v, dx, dy):
    return -_upwind(field, u, dx, -1) - _upwind(field, v, dy, -2)


def advection_2d(initial, dx, dy, duration, velocity=(1.0, 0.5), *, cfl=0.8):
    """Translate a scalar on a periodic grid with storage order [y, x]."""
    _positive(dx, "dx")
    _positive(dy, "dy")
    u, v = velocity
    if not math.isfinite(u) or not math.isfinite(v):
        raise ValueError("velocity components must be finite")
    return _advance(
        _field(initial, 2), duration, cfl,
        lambda q: abs(u) / dx + abs(v) / dy,
        lambda q: _advection_tendency(q, u, v, dx, dy),
    )


def _laplacian(field, dx, dy):
    return _second_difference(field, dx, -1) + _second_difference(field, dy, -2)


def diffusion_2d(initial, dx, dy, duration, diffusivity=0.05, *, cfl=0.8):
    """Diffuse a periodic scalar with a centered five-point Laplacian."""
    _positive(dx, "dx")
    _positive(dy, "dy")
    _nonnegative(diffusivity, "diffusivity")
    return _advance(
        _field(initial, 2), duration, cfl,
        lambda q: 2 * diffusivity * (1 / dx**2 + 1 / dy**2),
        lambda q: diffusivity * _laplacian(q, dx, dy),
    )


def burgers_2d(u_initial, v_initial, dx, dy, duration, viscosity=0.0, *, cfl=0.8):
    """Solve the coupled 2D Burgers system in advective form on a periodic grid."""
    _positive(dx, "dx")
    _positive(dy, "dy")
    _nonnegative(viscosity, "viscosity")
    u = _field(u_initial, 2)
    v = _field(v_initial, 2)
    if u.shape != v.shape:
        raise ValueError("u and v must share the same grid")
    state = np.stack((u, v))
    diffusion_rate = 2 * viscosity * (1 / dx**2 + 1 / dy**2)

    def rate(velocity):
        u, v = velocity
        return np.max(np.abs(u)) / dx + np.max(np.abs(v)) / dy + diffusion_rate

    def tendency(velocity):
        u, v = velocity
        return (
            _advection_tendency(velocity, u, v, dx, dy)
            + viscosity * _laplacian(velocity, dx, dy)
        )

    u, v = _advance(state, duration, cfl, rate, tendency)
    return u, v
