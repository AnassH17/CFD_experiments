"""Deterministic initial conditions and reference solutions for the lessons."""

from dataclasses import dataclass, field

import numpy as np

from . import transport


@dataclass(frozen=True)
class Example:
    x: np.ndarray
    fields: dict[str, np.ndarray]
    y: np.ndarray | None = None
    metrics: dict[str, float | int] = field(default_factory=dict)
    streamlines: bool = False


def _comparison(x, initial, numerical, exact, duration, *, y=None):
    error = numerical - exact
    return Example(
        x,
        {"initial": initial, "numerical": numerical, "exact": exact},
        y,
        {"time": duration, "linf_error": float(np.max(np.abs(error)))},
    )


def _axis(count):
    return np.linspace(0, 1, count, endpoint=False)


def linear_advection_1d(resolution):
    x = _axis(4 * resolution)
    speed, duration = -0.75, 0.3

    def profile(x):
        return 0.8 + 0.5 * np.cos(2 * np.pi * x) + 0.15 * np.sin(6 * np.pi * x)

    initial = profile(x)
    numerical = transport.advection_1d(initial, x[1], duration, speed)
    return _comparison(x, initial, numerical, profile(x - speed * duration), duration)


def _burger_line(resolution, viscosity):
    x = _axis(4 * resolution)
    initial = np.where((x > 0.2) & (x < 0.5), 1.0, 0.0)
    duration = 0.2
    numerical = transport.burgers_1d(initial, x[1], duration, viscosity)
    return Example(
        x,
        {"initial": initial, "numerical": numerical},
        metrics={
            "time": duration,
            "viscosity": viscosity,
            "mean_change": float(numerical.mean() - initial.mean()),
        },
    )


def nonlinear_advection_1d(resolution):
    return _burger_line(resolution, viscosity=0.0)


def viscous_burgers_1d(resolution):
    return _burger_line(resolution, viscosity=0.015)


def linear_diffusion_1d(resolution):
    x = _axis(4 * resolution)
    diffusivity, duration = 0.04, 0.25
    mode = np.sin(4 * np.pi * x)
    initial = 1 + mode
    numerical = transport.diffusion_1d(initial, x[1], duration, diffusivity)
    exact = 1 + np.exp(-diffusivity * (4 * np.pi)**2 * duration) * mode
    return _comparison(x, initial, numerical, exact, duration)
