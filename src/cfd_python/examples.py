"""Deterministic initial conditions and reference solutions for the lessons."""

from dataclasses import dataclass, field

import numpy as np

from . import elliptic, flow, transport


@dataclass(frozen=True)
class Example:
    x: np.ndarray
    fields: dict[str, np.ndarray]
    y: np.ndarray | None = None
    metrics: dict[str, float | int] = field(default_factory=dict)
    streamlines: bool = False
    line_axis: str = "x"
    line_quantity: str = "q"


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


def _rectangular_axes(resolution):
    return _axis(resolution), 1.5 * _axis(resolution)


def linear_advection_2d(resolution):
    x, y = _rectangular_axes(resolution)
    velocity, duration = (0.6, -0.7), 0.2

    def profile(x, y):
        return np.cos(2 * np.pi * x) * np.sin(2 * np.pi * y[:, None] / 1.5)

    initial = profile(x, y)
    numerical = transport.advection_2d(initial, x[1], y[1], duration, velocity)
    exact = profile(x - velocity[0] * duration, y - velocity[1] * duration)
    return _comparison(x, initial, numerical, exact, duration, y=y)


def _burger_plane(resolution, viscosity):
    x, y = _rectangular_axes(resolution)
    xx, yy = np.meshgrid(x, y)
    u = 0.4 + 0.3 * np.sin(2 * np.pi * xx) * np.cos(2 * np.pi * yy / 1.5)
    v = -0.2 + 0.3 * np.cos(2 * np.pi * xx) * np.sin(2 * np.pi * yy / 1.5)
    duration = 0.15
    next_u, next_v = transport.burgers_2d(u, v, x[1], y[1], duration, viscosity)
    return Example(
        x,
        {"initial_u": u, "initial_v": v, "numerical_u": next_u, "numerical_v": next_v},
        y,
        {"time": duration, "viscosity": viscosity, "peak_speed": float(np.hypot(next_u, next_v).max())},
    )


def nonlinear_advection_2d(resolution):
    return _burger_plane(resolution, viscosity=0.0)


def viscous_burgers_2d(resolution):
    return _burger_plane(resolution, viscosity=0.03)


def linear_diffusion_2d(resolution):
    x, y = _rectangular_axes(resolution)
    diffusivity, duration = 0.05, 0.25
    initial = np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y[:, None] / 1.5)
    numerical = transport.diffusion_2d(initial, x[1], y[1], duration, diffusivity)
    exact = np.exp(-diffusivity * ((2 * np.pi)**2 + (2 * np.pi / 1.5)**2) * duration) * initial
    return _comparison(x, initial, numerical, exact, duration, y=y)


def laplace_equation(resolution):
    x = np.linspace(0, 1, resolution + 1)
    y = np.linspace(0, 1.5, resolution + 1)
    exact = 1 + x - y[:, None] + x * y[:, None]
    numerical = elliptic.solve_laplace(exact, x[1], y[1])
    residual = elliptic.laplacian(numerical, x[1], y[1])
    return _elliptic_example(x, y, numerical, exact, residual)


def poisson_equation(resolution):
    x = y = np.linspace(0, 1, resolution + 1)
    exact = np.outer(np.sin(np.pi * y), np.sin(np.pi * x))
    source = -2 * np.pi**2 * exact
    numerical = elliptic.solve_poisson(source, x[1], y[1])
    residual = elliptic.laplacian(numerical, x[1], y[1]) - source[1:-1, 1:-1]
    return _elliptic_example(x, y, numerical, exact, residual)


def _elliptic_example(x, y, numerical, exact, residual):
    return Example(
        x,
        {"numerical": numerical, "exact": exact},
        y,
        {
            "linf_error": float(np.max(np.abs(numerical - exact))),
            "linf_residual": float(np.max(np.abs(residual))),
        },
    )


def _flow_metrics(result):
    divergence = result.grid.divergence(result.u, result.v)
    return {
        "time": result.time,
        "steps": result.steps,
        "linf_divergence": float(np.max(np.abs(divergence))),
    }


def lid_driven_cavity(resolution):
    result = flow.cavity_flow(resolution, resolution)
    x, y = result.grid.centers
    u, v = result.grid.cell_velocity(result.u, result.v)
    return Example(
        x, {"speed": np.hypot(u, v), "pressure": result.pressure, "u": u, "v": v},
        y, _flow_metrics(result), streamlines=True,
    )


def pressure_driven_channel(resolution):
    result = flow.channel_flow(max(8, resolution // 2), resolution)
    _, y = result.grid.centers
    u, _ = result.grid.cell_velocity(result.u, result.v)
    numerical = u.mean(axis=1)
    exact = flow.poiseuille_profile(y, result.grid.ly, viscosity=0.1, force=0.2)
    metrics = _flow_metrics(result)
    metrics["linf_error"] = float(np.max(np.abs(numerical - exact)))
    return Example(
        y, {"numerical": numerical, "exact": exact}, metrics=metrics,
        line_axis="Wall-normal position y", line_quantity="Streamwise velocity u",
    )


LESSONS = {
    "01-advection-1d": ("Linear advection in 1D", linear_advection_1d),
    "02-nonlinear-1d": ("Nonlinear convection in 1D", nonlinear_advection_1d),
    "03-diffusion-1d": ("Diffusion in 1D", linear_diffusion_1d),
    "04-burgers-1d": ("Viscous Burgers in 1D", viscous_burgers_1d),
    "05-advection-2d": ("Linear advection in 2D", linear_advection_2d),
    "06-nonlinear-2d": ("Nonlinear convection in 2D", nonlinear_advection_2d),
    "07-diffusion-2d": ("Diffusion in 2D", linear_diffusion_2d),
    "08-burgers-2d": ("Viscous Burgers in 2D", viscous_burgers_2d),
    "09-laplace": ("Laplace equation", laplace_equation),
    "10-poisson": ("Poisson equation", poisson_equation),
    "11-cavity": ("Lid-driven cavity", lid_driven_cavity),
    "12-channel": ("Pressure-driven channel", pressure_driven_channel),
}
