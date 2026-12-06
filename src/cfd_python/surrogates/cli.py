"""Run published surrogate weights and save predictions and diagnostics."""

import argparse
import json
from math import isfinite
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from . import ak_vortex, pdebench, poseidon


MODELS = {
    "pdebench-burgers": ("PDEBench Burgers FNO", pdebench.run),
    "ak-vortex": ("AK-Vortex temporal cavity PINN", ak_vortex.run),
    "poseidon-t": ("Poseidon-T periodic flow", poseidon.run),
}


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _positive_float(value):
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def _grid_size(value):
    number = int(value)
    if number < 8:
        raise argparse.ArgumentTypeError("resolution must be at least eight")
    return number


def _fraction(value):
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("must be in [0, 1]")
    return number


def _reynolds(value):
    number = float(value)
    if not 100 <= number <= 1000:
        raise argparse.ArgumentTypeError("AK-Vortex demo Reynolds number must be in [100, 1000]")
    return number


def add_commands(parser):
    commands = parser.add_subparsers(dest="surrogate_model", required=True)
    commands.add_parser("list", help="show pretrained surrogate workflows")
    for name, (title, _) in MODELS.items():
        model = commands.add_parser(name, help=title)
        model.add_argument("--checkpoint", type=Path, required=True)
        model.add_argument("--out", type=Path, default=Path("results/surrogates"))
        model.add_argument("--no-plots", action="store_true")

    fno = commands.choices["pdebench-burgers"]
    fno.add_argument("--data", type=Path, help="optional matched PDEBench Burgers HDF5")
    fno.add_argument("--sample", type=int, default=-1, help="trajectory index in the HDF5 file")
    fno.add_argument("--stride", type=_positive_int, default=1, help="spatial stride in the HDF5 file")
    fno.add_argument("--steps", type=_positive_int, default=5, help="number of forecast frames")
    fno.add_argument("--resolution", type=_grid_size, default=128, help="grid size for the generated case")
    fno.add_argument("--frame-dt", type=_positive_float, default=0.01, help="frame spacing for the generated case")
    fno.add_argument("--viscosity", type=_positive_float, help="physical viscosity for the generated case")

    ak = commands.choices["ak-vortex"]
    ak.add_argument("--resolution", type=_grid_size, default=64)
    ak.add_argument("--reynolds", type=_reynolds, default=100.0)
    ak.add_argument("--time-fraction", type=_fraction, default=0.5)

    scot = commands.choices["poseidon-t"]
    scot.add_argument("--data", type=Path, help="physical fields and time in an NPZ")
    scot.add_argument("--time", type=_fraction, default=0.1, help="lead time for the generated example")
    scot.add_argument("--viscosity", type=_positive_float, default=0.001, help="viscosity for the generated example")


def run_command(args, parser):
    name = args.surrogate_model
    if name == "list":
        for key, (title, _) in MODELS.items():
            print(f"{key:<20} {title}")
        return

    title, solve = MODELS[name]
    if not args.checkpoint.exists():
        parser.error(f"checkpoint path does not exist: {args.checkpoint}")
    try:
        plot, fields, metrics = solve(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.error(f"{name}: {error}")

    parent = args.out / name
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix="run-", dir=parent))
    np.savez_compressed(folder / "fields.npz", **fields)
    if not args.no_plots:
        from ..advanced.figures import save_figure

        save_figure(plot, title, folder / "solution.png")

    report = {"model": name, "checkpoint": str(args.checkpoint), "metrics": metrics}
    (folder / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"{name:<20} {folder}")
