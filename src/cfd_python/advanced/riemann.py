"""Exact nonvacuum Riemann solutions for ideal-gas Euler shock tubes."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .euler import conserved, sound_speed


@dataclass(frozen=True)
class StarState:
    pressure: float
    velocity: float


def _pressure_wave(pressure, side, gamma):
    density, _, local_p = side
    if pressure > local_p:
        b = (gamma - 1) / (gamma + 1) * local_p
        return (pressure - local_p) * np.sqrt(2 / ((gamma + 1) * density * (pressure + b)))
    acoustic = sound_speed(density, local_p, gamma)
    exponent = (gamma - 1) / (2 * gamma)
    return 2 * acoustic / (gamma - 1) * ((pressure / local_p)**exponent - 1)


def star_state(left, right, gamma=1.4):
    """Match the two pressure waves across the contact discontinuity."""
    for side in (left, right):
        conserved(*side, gamma)

    def mismatch(pressure):
        return (
            _pressure_wave(pressure, left, gamma)
            + _pressure_wave(pressure, right, gamma)
            + right[1] - left[1]
        )

    if mismatch(0) >= 0:
        raise ValueError("the exact sampler requires a nonvacuum Riemann problem")
    scale = max(left[2], right[2])
    upper = 1.0
    while mismatch(scale * upper) < 0:
        upper *= 2
        if not np.isfinite(scale * upper):
            raise FloatingPointError("could not bracket the star pressure")
    pressure = scale * brentq(
        lambda p: mismatch(scale * p), 0, upper, xtol=np.finfo(float).tiny, maxiter=256,
    )
    jump_left = _pressure_wave(pressure, left, gamma)
    jump_right = _pressure_wave(pressure, right, gamma)
    velocity = (left[1] + right[1] + jump_right - jump_left) / 2
    return StarState(float(pressure), float(velocity))


def _sample_side(xi, side, star, direction, gamma):
    rho, velocity, pressure = side
    acoustic = sound_speed(rho, pressure, gamma)
    ratio = star.pressure / pressure
    if ratio > 1:
        shape = (gamma - 1) / (gamma + 1)
        rho_star = rho * (ratio + shape) / (shape * ratio + 1)
        front = velocity + direction * acoustic * np.sqrt(1 + (gamma + 1) * (ratio - 1) / (2 * gamma))
        exterior = direction * (xi - front) > 0
    else:
        rho_star = rho * ratio**(1 / gamma)
        head = velocity + direction * acoustic
        exterior = direction * (xi - head) > 0

    result = np.broadcast_to(np.array([rho_star, star.velocity, star.pressure])[:, None], (3, xi.size)).copy()
    result[:, exterior] = np.asarray(side)[:, None]
    if ratio <= 1:
        tail = star.velocity + direction * sound_speed(rho_star, star.pressure, gamma)
        fan = ~exterior & (direction * (xi - tail) > 0)
        fan_u = 2 * (-direction * acoustic + (gamma - 1) * velocity / 2 + xi[fan]) / (gamma + 1)
        fan_a = direction * (xi[fan] - fan_u)
        result[:, fan] = (
            rho * (fan_a / acoustic)**(2 / (gamma - 1)),
            fan_u,
            pressure * (fan_a / acoustic)**(2 * gamma / (gamma - 1)),
        )
    return result


def sample(left, right, similarity, gamma=1.4):
    """Sample [density, velocity, pressure] at similarity coordinates x/t."""
    xi = np.asarray(similarity, dtype=float)
    if not np.isfinite(xi).all():
        raise ValueError("similarity coordinates must be finite")
    flat = xi.ravel()
    star = star_state(left, right, gamma)
    on_left = flat < star.velocity
    values = np.empty((3, flat.size))
    values[:, on_left] = _sample_side(flat[on_left], left, star, -1, gamma)
    values[:, ~on_left] = _sample_side(flat[~on_left], right, star, 1, gamma)
    return values.reshape((3,) + xi.shape)
