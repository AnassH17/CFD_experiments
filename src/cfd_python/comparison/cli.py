"""CLI for the reproducible external-solver comparisons."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

import numpy as np

from .cases import CASES


def _resolution(value):
    count = int(value)
    if count < 8:
        raise argparse.ArgumentTypeError("resolution must be at least eight")
    return count


def add_commands(parser):
    commands = parser.add_subparsers(dest="comparison_command", required=True)
    commands.add_parser("list", help="show external-solver comparisons")
    run = commands.add_parser("run", help="run one or both external-solver comparisons")
    run.add_argument("case", choices=(*CASES, "all"))
    run.add_argument("--resolution", nargs="+", type=_resolution, default=[32], metavar="N")
    run.add_argument("--out", type=Path, default=Path("results/comparison"))
    run.add_argument("--no-plots", action="store_true", help="write arrays and metrics only")


def _run(name, title, compare, backend, resolution, destination, no_plots):
    parent = destination / name / f"resolution-{resolution}"
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix="run-", dir=parent))
    result = compare(resolution, folder, backend)
    example = result.plot
    np.savez_compressed(folder / "fields.npz", x=example.x, **example.fields, **result.fields)

    if not no_plots:
        from ..advanced.figures import save_figure

        save_figure(example, title, folder / "solution.png")

    report = {
        "case": name,
        "resolution": resolution,
        "backend": result.backend,
        "backend_version": result.version,
        "metrics": example.metrics,
    }
    (folder / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"{name:<22} {resolution:>4}  {folder}")


def run_command(args):
    if args.comparison_command == "list":
        for name, (title, _, _) in CASES.items():
            print(f"{name:<22} {title}")
        return

    failed = False
    names = CASES if args.case == "all" else (args.case,)
    for name in names:
        title, load, compare = CASES[name]
        try:
            backend = load()
        except RuntimeError as error:
            print(f"{name}: {error}", file=sys.stderr)
            failed = True
            continue
        for resolution in args.resolution:
            try:
                _run(name, title, compare, backend, resolution, args.out, args.no_plots)
            except RuntimeError as error:
                print(f"{name} ({resolution}): {error}", file=sys.stderr)
                failed = True
    if failed:
        raise SystemExit(1)
