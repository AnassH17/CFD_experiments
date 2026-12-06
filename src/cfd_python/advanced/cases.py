"""Reproducible benchmarks for the advanced topics."""

from dataclasses import dataclass

import numpy as np

from . import euler, riemann, scalar, shallow, spectral, steady
from .grid import LineGrid, cell_averages, step_averages


@dataclass(frozen=True)
class Case:
    x: np.ndarray
    fields: dict[str, np.ndarray]
    panels: tuple[tuple[str, tuple[str, ...]], ...]
    metrics: dict[str, float | int]
    y: np.ndarray | None = None
    line_axis: str = "x"


def _l1(values, reference):
    return float(np.mean(np.abs(values - reference)))


CASES = {}


def advection_order(n):
    grid = LineGrid(n)
    time = 0.4

    def profile(x):
        return 1 + np.sin(2 * np.pi * x) + 0.2 * np.cos(4 * np.pi * x)

    initial = cell_averages(grid, profile)
    exact = cell_averages(grid, lambda x: profile(x - time))
    first = scalar.advection(grid, initial, time, limiter="constant").values
    limited = scalar.advection(grid, initial, time, limiter="mc").values
    return Case(
        grid.centers, {"upwind": first, "MUSCL": limited, "exact": exact},
        (("Cell average", ("upwind", "MUSCL", "exact")),),
        {
            "time": time,
            "upwind_l1_error": _l1(first, exact),
            "muscl_l1_error": _l1(limited, exact),
            "muscl_mass_change": float(grid.dx * np.sum(limited - initial)),
        },
    )


CASES["advection-order"] = ("Upwind and limited linear advection", advection_order)


def burgers_shock(n):
    grid = LineGrid(n, -1, 1)
    x = grid.centers
    time = 0.25
    initial = step_averages(grid, 0, 1, 0)
    exact = step_averages(grid, time / 2, 1, 0)
    result = scalar.burgers(grid, initial, time, boundary="outflow").values
    return Case(
        x, {"initial": initial, "Godunov": result, "exact": exact},
        (("Conserved field", ("initial", "Godunov", "exact")),),
        {
            "time": time,
            "shock_position": time / 2,
            "l1_error": _l1(result, exact),
            "mass_budget_error": float(grid.dx * np.sum(result - initial) - time / 2),
        },
    )


CASES["burgers-shock"] = ("Godunov flux for a Burgers shock", burgers_shock)


def sod_shock_tube(n):
    grid = LineGrid(n, -0.5, 0.5)
    x = grid.centers
    time = 0.16
    left, right = (1.0, 0.0, 1.0), (0.125, 0.0, 0.1)
    state = step_averages(grid, 0, euler.conserved(*left), euler.conserved(*right))
    exact = riemann.sample(left, right, x / time)
    hll = euler.primitive(euler.solve(grid, state, time, method="hll").values)
    rusanov = euler.primitive(euler.solve(grid, state, time, method="rusanov").values)
    fields = {}
    panels = []
    metrics = {"time": time}
    for key, q_hll, q_rusanov, q_exact in zip(("density", "velocity", "pressure"), hll, rusanov, exact):
        names = (f"HLL {key}", f"Rusanov {key}", f"exact {key}")
        fields.update(zip(names, (q_hll, q_rusanov, q_exact)))
        metrics[f"hll_{key}_l1_error"] = _l1(q_hll, q_exact)
        metrics[f"rusanov_{key}_l1_error"] = _l1(q_rusanov, q_exact)
        panels.append((key.capitalize(), names))
    return Case(x, fields, tuple(panels), metrics)


CASES["sod-shock-tube"] = ("Sod shock tube", sod_shock_tube)


def dry_dam(n):
    grid = LineGrid(n, -1, 1)
    time = 0.25
    initial = shallow.conservative(step_averages(grid, 0, 1, 0), 0)
    result = shallow.solve(grid, initial, time, gravity=1)
    h, u = shallow.primitive(result.values)
    exact_h, exact_u = shallow.dry_dam_reference(grid.centers, time, gravity=1)
    return Case(
        grid.centers,
        {"numerical depth": h, "exact depth": exact_h, "numerical discharge": h * u,
         "exact discharge": exact_h * exact_u},
        (("Depth", ("numerical depth", "exact depth")),
         ("Discharge", ("numerical discharge", "exact discharge"))),
        {
            "time": time,
            "steps": result.steps,
            "depth_l1_error": _l1(h, exact_h),
            "mass_change": float(grid.dx * np.sum(h - initial[0])),
            "minimum_depth": float(h.min()),
        },
    )


CASES["dry-dam"] = ("Dam break onto dry bed", dry_dam)


def lake_at_rest(n):
    grid = LineGrid(n)
    bed = 0.15 + 0.7 * np.exp(-((grid.centers - 0.6) / 0.14)**2)
    height, time = 0.65, 0.4
    initial = shallow.conservative(np.maximum(height - bed, 0), 0)
    result = shallow.solve(grid, initial, time, gravity=1, bed=bed)
    depth, _ = shallow.primitive(result.values)
    return Case(
        grid.centers,
        {"bed": bed, "surface": bed + depth, "reference level": np.full(n, height),
         "discharge": result.values[1]},
        (("Elevation", ("bed", "surface", "reference level")), ("Discharge", ("discharge",))),
        {
            "time": time,
            "depth_linf_error": float(np.max(np.abs(depth - initial[0]))),
            "max_discharge": float(np.max(np.abs(result.values[1]))),
        },
    )


CASES["lake-at-rest"] = ("Lake at rest around a dry island", lake_at_rest)


def taylor_green(n):
    box = spectral.PeriodicBox(n, n)
    x, y = box.coordinates
    viscosity, time = 0.06, 1.0
    exact = spectral.taylor_green(box, time, viscosity)
    initial = spectral.taylor_green(box)
    observed = spectral.solve(box, initial.vorticity, time, viscosity=viscosity)
    return Case(
        x, {"numerical": observed.vorticity, "exact": exact.vorticity},
        (("Vorticity", ("numerical", "exact")),),
        {
            "time": time,
            "steps": observed.steps,
            "vorticity_linf_error": float(np.max(np.abs(observed.vorticity - exact.vorticity))),
            "energy": spectral.invariants(observed)["energy"],
        },
        y,
    )


CASES["taylor-green"] = ("Viscous Taylor–Green vortex", taylor_green)


def periodic_vortices(n):
    box = spectral.PeriodicBox(n, n)
    x, y = box.coordinates
    initial = np.sin(x) * np.sin(y[:, None]) + 0.75 * np.cos(2 * x + y[:, None])
    time = 1.5
    start = spectral.solve(box, initial, 0, viscosity=0)
    end = spectral.solve(box, initial, time, viscosity=0)
    initial_stats, final_stats = spectral.invariants(start), spectral.invariants(end)
    return Case(
        x, {"initial": start.vorticity, "evolved": end.vorticity},
        (("Vorticity", ("initial", "evolved")),),
        {
            "time": time,
            "steps": end.steps,
            "energy_change": final_stats["energy"] - initial_stats["energy"],
            "enstrophy_change": final_stats["enstrophy"] - initial_stats["enstrophy"],
        },
        y,
    )


CASES["periodic-vortices"] = ("Nonlinear inviscid periodic vortices", periodic_vortices)


def boundary_layer(n):
    grid = LineGrid(n)
    x = grid.centers
    speed, diffusivity = 1.0, 0.005
    exact = steady.exact_profile(grid, x, speed=speed, diffusivity=diffusivity)
    fields = {"exact": exact}
    metrics = {}
    for scheme in ("centered", "upwind", "fitted"):
        result = steady.solve(grid, speed=speed, diffusivity=diffusivity, scheme=scheme)
        fields[scheme] = result.values
        metrics[f"{scheme}_linf_error"] = float(np.max(np.abs(result.values - exact)))
        metrics["cell_peclet"] = result.cell_peclet
    return Case(x, fields, (("Scalar", ("centered", "upwind", "fitted", "exact")),), metrics)


CASES["boundary-layer"] = ("Steady advection–diffusion boundary layer", boundary_layer)
