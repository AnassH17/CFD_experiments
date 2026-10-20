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
    pressure = scale * brentq(lambda p: mismatch(scale * p), 0, upper, xtol=1e-14)
    jump_left = _pressure_wave(pressure, left, gamma)
    jump_right = _pressure_wave(pressure, right, gamma)
    velocity = (left[1] + right[1] + jump_right - jump_left) / 2
    return StarState(float(pressure), float(velocity))
