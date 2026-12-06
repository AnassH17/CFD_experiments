"""Run matched problems with the reference and external solvers."""

from dataclasses import dataclass, field

import numpy as np

from .. import flow
from ..advanced import steady
from ..advanced.cases import Case
from ..advanced.grid import LineGrid
from . import openfoam


@dataclass(frozen=True)
class Comparison:
    plot: Case
    backend: str
    version: str
    fields: dict[str, np.ndarray] = field(default_factory=dict)


def load_fipy():
    try:
        import fipy
    except ImportError as error:
        raise RuntimeError(
            "FiPy could not be imported. Install the comparison extra with "
            "python -m pip install -e '.[comparison]'."
        ) from error
    return fipy


def _max_error(numerical, reference):
    return float(np.max(np.abs(numerical - reference)))


def fipy_boundary_layer(resolution, _folder, fipy):
    """Solve the same one-dimensional Dirichlet problem in both implementations."""
    grid = LineGrid(resolution)
    speed, diffusivity = 1.0, 0.005
    mesh = fipy.Grid1D(nx=grid.cells, dx=grid.dx)
    variable = fipy.CellVariable(mesh=mesh, name="concentration", value=0.0)
    variable.constrain(0.0, mesh.facesLeft)
    variable.constrain(1.0, mesh.facesRight)
    # The physical face flux is speed * q - diffusivity * dq/dx.
    equation = fipy.DiffusionTerm(coeff=diffusivity) + fipy.ExponentialConvectionTerm(coeff=(-speed,))
    equation.solve(var=variable)

    observed = np.asarray(variable.value, dtype=float)
    if observed.shape != (resolution,) or not np.isfinite(observed).all():
        raise RuntimeError("FiPy returned an invalid boundary-layer field.")
    home = steady.solve(grid, speed=speed, diffusivity=diffusivity, scheme="fitted")
    exact = steady.exact_profile(grid, grid.centers, speed=speed, diffusivity=diffusivity)
    curves = {"FiPy": observed, "Python fitted": home.values, "exact": exact}
    metrics = {
        "speed": speed,
        "diffusivity": diffusivity,
        "cell_peclet": home.cell_peclet,
        "fipy_linf_error": _max_error(observed, exact),
        "python_linf_error": _max_error(home.values, exact),
        "between_solvers_linf_difference": _max_error(observed, home.values),
    }
    plot = Case(grid.centers, curves, (("Concentration", tuple(curves)),), metrics)
    return Comparison(plot, "FiPy", str(fipy.__version__))


def _midplane(field, axis):
    # For even grids, average the two cell centers straddling the midplane.
    count = field.shape[axis]
    indices = ((count - 1) // 2, count // 2)
    return np.take(field, indices, axis=axis).mean(axis=axis)


def openfoam_cavity(resolution, folder, commands):
    """Compare transient cavity velocities at identical cell centers and time."""
    simulation = openfoam.solve(folder / "case", resolution, commands)
    home = flow.cavity_flow(
        resolution, resolution, duration=openfoam.DURATION,
        viscosity=openfoam.VISCOSITY, lid_speed=openfoam.LID_SPEED,
    )
    x, y = home.grid.centers
    u, v = home.grid.cell_velocity(home.u, home.v)
    curves = {
        "OpenFOAM u": _midplane(simulation.u, axis=1),
        "Python u": _midplane(u, axis=1),
        "OpenFOAM v": _midplane(simulation.v, axis=0),
        "Python v": _midplane(v, axis=0),
    }
    du, dv = simulation.u - u, simulation.v - v
    metrics = {
        "time": simulation.time,
        "lid_speed": openfoam.LID_SPEED,
        "viscosity": openfoam.VISCOSITY,
        "openfoam_steps": simulation.steps,
        "python_steps": home.steps,
        "reynolds_number": openfoam.LID_SPEED / openfoam.VISCOSITY,
        "velocity_rms_difference": float(np.sqrt(np.mean(du**2 + dv**2))),
        "vertical_centerline_u_linf_difference": _max_error(curves["OpenFOAM u"], curves["Python u"]),
        "horizontal_centerline_v_linf_difference": _max_error(curves["OpenFOAM v"], curves["Python v"]),
    }
    panels = (
        ("u at x = 0.5", ("OpenFOAM u", "Python u")),
        ("v at y = 0.5", ("OpenFOAM v", "Python v")),
    )
    plot = Case(x, curves, panels, metrics, line_axis="Centerline coordinate (x or y)")
    fields = {"y": y, "openfoam_u": simulation.u, "openfoam_v": simulation.v, "python_u": u, "python_v": v}
    return Comparison(plot, "OpenFOAM", simulation.version, fields)


CASES = {
    "fipy-boundary-layer": ("FiPy advection–diffusion boundary layer", load_fipy, fipy_boundary_layer),
    "openfoam-cavity": ("OpenFOAM lid-driven cavity", openfoam.required_commands, openfoam_cavity),
}
