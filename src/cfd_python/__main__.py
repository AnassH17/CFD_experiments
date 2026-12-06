"""Run numerical lessons and save reproducible results."""

import argparse
import json
from pathlib import Path

import numpy as np

from .advanced.__main__ import add_commands, run_command
from .comparison import cli as comparison_cli
from .examples import LESSONS
from .surrogates import cli as surrogate_cli
from .verification import STUDY_LESSONS, convergence_study


def _resolution(value):
    count = int(value)
    if count < 8:
        raise argparse.ArgumentTypeError("resolution must be at least eight")
    return count


def _save_lesson(name, resolution, destination):
    title, solve = LESSONS[name]
    example = solve(resolution)
    folder = destination / name
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {"x": example.x, **example.fields}
    if example.y is not None:
        arrays["y"] = example.y
    np.savez_compressed(folder / "fields.npz", **arrays)
    report = {
        "lesson": name,
        "title": title,
        "resolution": resolution,
        "metrics": example.metrics,
    }
    _save_json(folder / "metrics.json", report)
    return example, folder


def _save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show the twelve lessons")
    run = commands.add_parser("run", help="run one lesson or the whole sequence")
    run.add_argument("lesson", choices=(*LESSONS, "all"))
    run.add_argument("--resolution", type=_resolution, default=32)
    run.add_argument("--out", type=Path, default=Path("results"))
    run.add_argument("--no-plots", action="store_true", help="write arrays and metrics only")
    study = commands.add_parser("study", help="measure convergence against an exact solution")
    study.add_argument("lesson", choices=STUDY_LESSONS)
    study.add_argument("--resolutions", type=_resolution, nargs="+", default=[16, 32, 64])
    study.add_argument("--out", type=Path, help="optionally save the convergence table as JSON")
    advanced = commands.add_parser("advanced", help="run the advanced CFD benchmarks")
    add_commands(advanced)
    comparison = commands.add_parser("compare", help="run matched cases with FiPy or OpenFOAM")
    comparison_cli.add_commands(comparison)
    surrogate = commands.add_parser("surrogate", help="run published CFD surrogate weights")
    surrogate_cli.add_commands(surrogate)
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "surrogate":
        surrogate_cli.run_command(args, parser)
        return
    if args.command == "compare":
        comparison_cli.run_command(args)
        return
    if args.command == "advanced":
        run_command(args)
        return
    if args.command == "list":
        for name, (title, _) in LESSONS.items():
            print(f"{name:<18} {title}")
        return

    if args.command == "study":
        try:
            rows = convergence_study(args.lesson, args.resolutions)
        except ValueError as error:
            parser.error(str(error))
        print(f"{'Resolution':>10} {'Max error':>13} {'Order':>8}")
        for row in rows:
            order = row["observed_order"]
            order_text = "" if order is None else f"{order:.3f}"
            print(f"{row['resolution']:>10} {row['linf_error']:>13.6e} {order_text:>8}")
        if args.out:
            _save_json(args.out, {"lesson": args.lesson, "results": rows})
        return

    names = LESSONS if args.lesson == "all" else (args.lesson,)
    for name in names:
        example, folder = _save_lesson(name, args.resolution, args.out)
        if not args.no_plots:
            from .plotting import save_figure

            save_figure(example, LESSONS[name][0], folder / "solution.png")
        print(f"{name:<18} {folder}")


if __name__ == "__main__":
    main()
