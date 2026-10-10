"""Explicit time integration for semi-discrete conservation laws."""

from dataclasses import dataclass
from math import inf, isclose, isfinite

import numpy as np


@dataclass(frozen=True)
class Integration:
    values: np.ndarray
    time: float
    steps: int


def forward_euler(state, step, tendency):
    return state + step * tendency(state)


def ssp_rk2(state, step, tendency):
    stage = forward_euler(state, step, tendency)
    return 0.5 * (state + forward_euler(stage, step, tendency))


def ssp_rk3(state, step, tendency):
    first = forward_euler(state, step, tendency)
    second = 0.75 * state + 0.25 * forward_euler(first, step, tendency)
    return (state + 2 * forward_euler(second, step, tendency)) / 3


def integrate(initial, duration, cfl, rate, tendency, advance):
    """Choose steps from a problem-supplied stability rate."""
    if not isfinite(duration) or duration < 0:
        raise ValueError("duration must be finite and nonnegative")
    if not 0 < cfl <= 1:
        raise ValueError("cfl must be in (0, 1]")
    state = np.array(initial, copy=True)
    time = 0.0
    steps = 0
    while time < duration:
        inverse_step = rate(state)
        if not isfinite(inverse_step) or inverse_step < 0:
            raise FloatingPointError("the stability rate must be finite and nonnegative")
        limit = cfl / inverse_step if inverse_step else inf
        left = duration - time
        step = left if left <= limit or isclose(left, limit) else limit
        target = duration if step == left else time + step
        if target <= time:
            raise FloatingPointError("stable time step is too small to advance")
        state = advance(state, step, tendency)
        if not np.isfinite(state).all():
            raise FloatingPointError("time step produced a nonfinite state")
        time = target
        steps += 1
    return Integration(state, time, steps)
