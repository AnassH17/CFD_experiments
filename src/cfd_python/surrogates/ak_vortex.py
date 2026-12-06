"""Evaluate AK-Vortex's time-parametric cavity ONNX export on a grid."""

from time import perf_counter

import numpy as np

from ..advanced.cases import Case


def coordinates(resolution, reynolds, time_fraction):
    """Form the documented [x, y, Reynolds, time] normalized point inputs."""
    axis = (np.arange(resolution) + 0.5) / resolution
    x, y = np.meshgrid(axis, axis)
    points = np.column_stack((
        2 * x.ravel() - 1, 2 * y.ravel() - 1,
        np.full(x.size, (reynolds - 100) / 900),
        np.full(x.size, time_fraction),
    ))
    return axis, points.astype(np.float32)


def predict(session, points):
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1 or len(inputs[0].shape) != 2 or inputs[0].shape[-1] != 4:
        raise ValueError("Expected the AK-Vortex temporal export with one N × 4 point input.")
    values, = session.run([outputs[0].name], {inputs[0].name: points})
    if values.shape != (len(points), 3) or not np.isfinite(values).all():
        raise ValueError("Expected one finite [u, v, p] prediction per AK-Vortex point.")
    return values


def run(args):
    try:
        import onnxruntime
    except ImportError as error:
        raise RuntimeError("Install the surrogate-onnx extra to run AK-Vortex.") from error

    try:
        session = onnxruntime.InferenceSession(str(args.checkpoint), providers=["CPUExecutionProvider"])
    except Exception as error:
        raise ValueError(f"Could not load the AK-Vortex ONNX checkpoint: {error}") from error
    x, points = coordinates(args.resolution, args.reynolds, args.time_fraction)
    start = perf_counter()
    values = predict(session, points)
    elapsed = perf_counter() - start
    u, v, p = values.T.reshape(3, x.size, x.size)
    speed = np.hypot(u, v)
    plot = Case(x, {"speed": speed}, (("Speed (checkpoint units)", ("speed",)),), {}, y=x)
    fields = {"x": x, "y": x, "u": u, "v": v, "pressure": p, "speed": speed}
    return plot, fields, {
        "reynolds": args.reynolds, "time_fraction": args.time_fraction,
        "inference_seconds": elapsed, "peak_speed_checkpoint_units": float(speed.max()),
    }
