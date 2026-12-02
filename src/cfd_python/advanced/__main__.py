"""Run finite-volume, compressible, shallow-water, and spectral benchmarks."""

import argparse
import json
from pathlib import Path

import numpy as np

from .cases import CASES


def _resolution(value):
    count = int(value)
    if count < 12:
        raise argparse.ArgumentTypeError("resolution must be at least twelve")
    return count


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show available benchmarks")
    run = commands.add_parser("run", help="run one benchmark or all benchmarks")
    run.add_argument("case", choices=(*CASES, "all"))
    run.add_argument("--resolution", type=_resolution, default=64)
    run.add_argument("--out", type=Path, default=Path("results/advanced"))
    run.add_argument("--no-plots", action="store_true", help="write arrays and metrics only")
    return parser


def _save_case(name, title, case, resolution, destination):
    folder = destination / name
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {"x": case.x, **case.fields}
    if case.y is not None:
        arrays["y"] = case.y
    np.savez_compressed(folder / "fields.npz", **arrays)
    report = {"case": name, "title": title, "resolution": resolution, "metrics": case.metrics}
    (folder / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return folder


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.command == "list":
        for name, (title, _) in CASES.items():
            print(f"{name:<20} {title}")
        return
    names = CASES if args.case == "all" else (args.case,)
    for name in names:
        title, model = CASES[name]
        case = model(args.resolution)
        folder = _save_case(name, title, case, args.resolution, args.out)
        if not args.no_plots:
            from .figures import save_figure

            save_figure(case, title, folder / "solution.png")
        print(f"{name:<20} {folder}")


if __name__ == "__main__":
    main()
