"""Headless figures from finite-volume and spectral benchmark results."""

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np


def save_figure(case, title, path):
    figure = Figure(layout="constrained")
    FigureCanvasAgg(figure)
    if case.y is None:
        _plot_lines(figure, case)
    else:
        _plot_fields(figure, case)
    figure.suptitle(title)
    figure.savefig(path, dpi=145)


def _plot_lines(figure, case):
    rows = len(case.panels)
    figure.set_size_inches(7.5, 2.45 * rows + 0.65)
    axes = figure.subplots(rows, 1, sharex=True, squeeze=False)[:, 0]
    for axis, (quantity, names) in zip(axes, case.panels):
        for name in names:
            style = "--" if name.startswith(("exact", "reference")) else "-"
            axis.plot(case.x, case.fields[name], style, linewidth=1.5, label=name)
        axis.set_ylabel(quantity)
        axis.grid(alpha=0.25)
        if len(names) > 1:
            axis.legend(loc="best")
    axes[-1].set_xlabel(case.line_axis)


def _plot_fields(figure, case):
    quantity, names = case.panels[0]
    figure.set_size_inches(3.6 * len(names) + 1, 3.8)
    axes = figure.subplots(1, len(names), squeeze=False)[0]
    limit = max(np.max(np.abs(case.fields[name])) for name in names)
    for axis, name in zip(axes, names):
        image = axis.pcolormesh(
            case.x, case.y, case.fields[name], shading="nearest",
            cmap="RdBu_r", vmin=-limit, vmax=limit,
        )
        axis.set(title=name.capitalize(), xlabel="x", aspect="equal")
    axes[0].set_ylabel("y")
    figure.colorbar(image, ax=axes, label=quantity)
