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
