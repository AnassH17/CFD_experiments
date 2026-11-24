"""Reproducible benchmarks for the advanced topics."""

from dataclasses import dataclass

import numpy as np

from . import scalar
from .grid import LineGrid, cell_averages


@dataclass(frozen=True)
class Case:
    x: np.ndarray
    fields: dict[str, np.ndarray]
    panels: tuple[tuple[str, tuple[str, ...]], ...]
    metrics: dict[str, float | int]
    y: np.ndarray | None = None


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
