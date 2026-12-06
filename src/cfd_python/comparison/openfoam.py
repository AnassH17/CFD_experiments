"""Execute an icoFoam cavity and recover its cell-centered velocity."""

from dataclasses import dataclass
from importlib.resources import files
from math import ceil, isclose
import os
from pathlib import Path
import re
from shutil import copytree, which
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


COMMANDS = ("blockMesh", "icoFoam", "postProcess")
DURATION = 2.0
VISCOSITY = 0.02
LID_SPEED = 1.0

_VECTOR_LIST = re.compile(
    r"\binternalField\s+nonuniform\s+List<vector>\s+(\d+)\s*\((.*?)\)\s*;",
    re.DOTALL,
)
_UNIFORM_VECTOR = re.compile(r"\binternalField\s+uniform\s*\(([^()]*)\)\s*;")
_VECTOR = re.compile(r"\(([^()]*)\)")


@dataclass(frozen=True)
class Cavity:
    u: np.ndarray
    v: np.ndarray
    version: str
    time: float
    steps: int


def required_commands():
    """Find executables from an activated OpenFOAM environment."""
    paths = {name: which(name) for name in COMMANDS}
    missing = [name for name, path in paths.items() if path is None]
    if missing:
        raise RuntimeError(
            f"Missing OpenFOAM executables: {', '.join(missing)}. "
            "Activate an OpenFOAM installation with icoFoam on PATH."
        )
    return {name: str(Path(path).resolve()) for name, path in paths.items()}


def write_case(folder, resolution):
    """Render the packaged cavity dictionaries into a fresh case directory."""
    steps = ceil(DURATION / min(0.005, 0.2 / resolution))
    settings = {
        "CELLS": resolution,
        "END_TIME": DURATION,
        "DELTA_T": DURATION / steps,
        "STEPS": steps,
        "VISCOSITY": VISCOSITY,
        "LID_SPEED": LID_SPEED,
    }
    template_root = files(__package__).joinpath("openfoam_case")
    folder.mkdir()
    for template_folder in ("0", "constant", "system"):
        (folder / template_folder).mkdir()
        for source in template_root.joinpath(template_folder).iterdir():
            data = source.read_text(encoding="utf-8")
            for key, value in settings.items():
                data = data.replace(f"@{key}@", str(value))
            (folder / template_folder / source.name).write_text(data, encoding="utf-8")
    return steps


def read_vector_field(path, size):
    """Read an OpenFOAM ASCII volVectorField internalField."""
    try:
        text = path.read_text(encoding="ascii")
        text = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.DOTALL)
        uniform = _UNIFORM_VECTOR.search(text)
        if uniform:
            vectors = np.array([uniform[1].split()], dtype=float)
            if vectors.shape == (1, 3) and np.isfinite(vectors).all():
                return np.repeat(vectors, size, axis=0)

        field = _VECTOR_LIST.search(text)
        if field and int(field[1]) == size:
            vectors = np.array([row.split() for row in _VECTOR.findall(field[2])], dtype=float)
            if vectors.shape == (size, 3) and np.isfinite(vectors).all():
                return vectors
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Could not read the OpenFOAM vector field {path}.") from error
    raise RuntimeError(f"Expected {size} finite vectors in the OpenFOAM field {path}.")


def structured_velocity(centers, vectors, resolution):
    """Restore [y, x] order using coordinates instead of file ordering."""
    xy = centers[:, :2]
    grid = np.rint(xy * resolution - 0.5).astype(int)
    ix, iy = grid.T
    expected_xy = (grid + 0.5) / resolution
    if (
        np.any((grid < 0) | (grid >= resolution))
        or not np.allclose(xy, expected_xy, rtol=0, atol=1e-9)
        or np.unique(iy * resolution + ix).size != resolution**2
    ):
        raise RuntimeError("OpenFOAM cell centers do not match the unit-square comparison grid.")
    result = np.empty((resolution, resolution, 2))
    result[iy, ix] = vectors[:, :2]
    return result[:, :, 0], result[:, :, 1]


def _execute(executable, folder, *options):
    log = folder / f"{Path(executable).name}.log"
    with log.open("w", encoding="utf-8") as output:
        try:
            subprocess.run(
                [executable, "-case", str(folder), *options],
                cwd=folder, stdout=output, stderr=subprocess.STDOUT, check=True,
            )
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError(f"{Path(executable).name} failed. See {log.name}.") from error
    return log


def solve(folder, resolution, commands):
    """Run in a temporary directory and retain the generated case and logs."""
    # OpenFOAM distributions can reject whitespace in the case path.
    with TemporaryDirectory(prefix="cfd-openfoam-") as work:
        native_case = Path(work) / "case"
        try:
            return _solve(native_case, resolution, commands)
        except RuntimeError as error:
            raise RuntimeError(f"{error} OpenFOAM case and logs: {folder}") from error
        finally:
            if native_case.exists():
                copytree(native_case, folder)


def _solve(folder, resolution, commands):
    steps = write_case(folder, resolution)
    _execute(commands["blockMesh"], folder)
    solver_log = _execute(commands["icoFoam"], folder)
    _execute(commands["postProcess"], folder, "-func", "writeCellCentres", "-latestTime")

    final = next(
        (
            path for path in folder.iterdir()
            if path.is_dir() and _is_final_time(path.name)
        ),
        None,
    )
    if final is None:
        raise RuntimeError(f"OpenFOAM produced no snapshot at t={DURATION:g}. See {solver_log.name}.")
    centers = read_vector_field(final / "C", resolution**2)
    velocity = read_vector_field(final / "U", resolution**2)
    u, v = structured_velocity(centers, velocity, resolution)
    log = solver_log.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"(?m)^\s*(?:\|\s*)?Version\s*:\s*([^\s|]+)", log)
    version = match[1] if match else os.environ.get("WM_PROJECT_VERSION", "unknown")
    return Cavity(u, v, version, float(final.name), steps)


def _is_final_time(name):
    try:
        return isclose(float(name), DURATION, rel_tol=1e-9)
    except ValueError:
        return False
