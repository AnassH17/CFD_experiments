"""Save figures from lesson data using a non-interactive canvas."""

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np


def save_figure(example, title, path):
    figure = Figure(figsize=(8, 4), layout="constrained")
    FigureCanvasAgg(figure)
    if example.y is None:
        _plot_line(figure, example)
    elif example.streamlines:
        _plot_flow(figure, example)
    else:
        _plot_comparison(figure, example)
    figure.suptitle(title)
    figure.savefig(path, dpi=145)


def _plot_line(figure, example):
    axis = figure.subplots()
    for name, field in example.fields.items():
        style = {"initial": ":", "numerical": "-", "exact": "--"}.get(name, "-")
        axis.plot(example.x, field, style, linewidth=1.6, label=name.capitalize())
    axis.set(xlabel=example.line_axis, ylabel=example.line_quantity)
    axis.grid(alpha=0.25)
    axis.legend()


def _plot_comparison(figure, example):
    fields = example.fields
    columns = len(fields) if len(fields) < 4 else 2
    rows = (len(fields) + columns - 1) // columns
    figure.set_size_inches(3.2 * columns + 1, 2.8 * rows + 0.6)
    axes = figure.subplots(rows, columns, squeeze=False)
    low = min(field.min() for field in fields.values())
    high = max(field.max() for field in fields.values())
    for axis, (name, field) in zip(axes.flat, fields.items()):
        image = _plot_field(axis, example, field, name.replace("_", " ").capitalize(), low, high)
    for axis in list(axes.flat)[len(fields):]:
        axis.set_axis_off()
    figure.colorbar(image, ax=axes, shrink=0.8)


def _plot_field(axis, example, field, title, low, high, cmap="viridis"):
    axis.set(
        title=title, xlabel="x", ylabel="y", aspect="equal",
        xlim=(example.x[0], example.x[-1]), ylim=(example.y[0], example.y[-1]),
    )
    return axis.pcolormesh(
        example.x, example.y, field, shading="nearest", vmin=low, vmax=high, cmap=cmap,
    )


def _plot_flow(figure, example):
    velocity_axis, pressure_axis = figure.subplots(1, 2)
    fields = example.fields
    speed = _plot_field(velocity_axis, example, fields["speed"], "Speed", 0, fields["speed"].max())
    velocity_axis.streamplot(
        example.x, example.y, fields["u"], fields["v"], color="white",
        density=1.15, linewidth=0.6, arrowsize=0.7,
    )
    bound = np.max(np.abs(fields["pressure"]))
    pressure = _plot_field(
        pressure_axis, example, fields["pressure"], "Kinematic pressure", -bound, bound,
        cmap="coolwarm",
    )
    figure.colorbar(speed, ax=velocity_axis, shrink=0.78)
    figure.colorbar(pressure, ax=pressure_axis, shrink=0.78)
