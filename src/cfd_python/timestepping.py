"""Shared end-time handling for explicit solvers."""

from math import isclose


def bounded_step(time, duration, stable_step):
    """Return a stable step and its target time, clipping to the requested end."""
    remaining = duration - time
    # Merge a roundoff-sized remainder to avoid a spurious final update.
    if remaining <= stable_step or isclose(remaining, stable_step):
        return remaining, duration

    target = time + stable_step
    if target == time:
        raise FloatingPointError("the stable time step is too small to advance")
    return stable_step, target
