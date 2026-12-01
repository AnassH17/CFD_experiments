"""Run numerical lessons and save reproducible results."""

import argparse
import json
from pathlib import Path

import numpy as np

from .examples import LESSONS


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
    (folder / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return example, folder


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show the twelve lessons")
    run = commands.add_parser("run", help="run one lesson or the whole sequence")
    run.add_argument("lesson", choices=(*LESSONS, "all"))
    run.add_argument("--resolution", type=_resolution, default=32)
    run.add_argument("--out", type=Path, default=Path("results"))
    run.add_argument("--no-plots", action="store_true", help="write arrays and metrics only")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.command == "list":
        for name, (title, _) in LESSONS.items():
            print(f"{name:<18} {title}")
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
