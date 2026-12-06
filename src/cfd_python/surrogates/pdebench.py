"""CPU inference for the published scalar 1D PDEBench FNO checkpoints."""

from pathlib import Path
import pickle
import re
from time import perf_counter

import numpy as np

from ..advanced.cases import Case
from ..advanced.grid import LineGrid, cell_averages
from ..transport import burgers_1d


def _load_weights(path):
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("Install the surrogate-fno extra to run PDEBench.") from error
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        weights = checkpoint.get("model_state_dict", checkpoint)
        history_steps = weights["fc0.weight"].shape[1] - 1
        if history_steps < 1 or weights["fc2.weight"].shape[0] != 1:
            raise ValueError("the checkpoint is not a scalar autoregressive FNO")
    except (OSError, RuntimeError, pickle.UnpicklingError, KeyError, ValueError, AttributeError) as error:
        raise ValueError(f"Could not load a scalar PDEBench FNO from {path}: {error}") from error
    return torch, weights, history_steps


def _fourier_block(torch, field, kernel):
    spectrum = torch.fft.rfft(field)
    modes = kernel.size(-1)
    if spectrum.size(-1) < modes:
        raise ValueError(f"Grid is too small for the checkpoint's {modes} Fourier modes.")
    mixed = torch.zeros_like(spectrum)
    mixed[..., :modes] = torch.einsum("bik,iok->bok", spectrum[..., :modes], kernel)
    return torch.fft.irfft(mixed, n=field.shape[-1])


def forecast(torch, weights, x, history, steps):
    """Apply the checkpoint's Fourier blocks to a sliding history window."""
    functional = torch.nn.functional
    dtype = weights["fc0.weight"].dtype
    coordinate = torch.as_tensor(x[:, None], dtype=dtype)
    window = torch.as_tensor(history.T.copy(), dtype=dtype)
    output = []

    with torch.inference_mode():
        for _ in range(steps):
            lifted = functional.linear(
                torch.cat((window, coordinate), dim=1), weights["fc0.weight"], weights["fc0.bias"],
            )
            state = functional.pad(lifted.T.unsqueeze(0), (0, 2))
            for layer in range(4):
                global_part = _fourier_block(torch, state, weights[f"conv{layer}.weights1"])
                local_part = functional.conv1d(state, weights[f"w{layer}.weight"], weights[f"w{layer}.bias"])
                state = global_part + local_part
                if layer < 3:
                    state = functional.gelu(state)
            state = state[0, :, :-2].T
            hidden = functional.gelu(functional.linear(state, weights["fc1.weight"], weights["fc1.bias"]))
            next_frame = functional.linear(hidden, weights["fc2.weight"], weights["fc2.bias"])
            window = torch.cat((window[:, 1:], next_frame), dim=1)
            output.append(next_frame[:, 0].numpy())

    predictions = np.stack(output)
    if not np.isfinite(predictions).all():
        raise ValueError("The FNO produced nonfinite values.")
    return predictions


def _benchmark_trajectory(path, sample, stride, frame_count):
    try:
        import h5py
    except ImportError as error:
        raise RuntimeError("Install the surrogate-fno extra to read a PDEBench HDF5 file.") from error

    with h5py.File(path, "r") as source:
        tensor = source["tensor"]
        if tensor.ndim != 3 or tensor.shape[1] < frame_count:
            raise ValueError("Expected a scalar PDEBench trajectory with enough time frames.")
        if not -tensor.shape[0] <= sample < tensor.shape[0]:
            raise ValueError(f"Sample index must address one of {tensor.shape[0]} trajectories.")
        frames = np.asarray(tensor[sample, :frame_count, ::stride], dtype=np.float32)
        x = np.asarray(source["x-coordinate"][::stride], dtype=np.float32)
        time = np.asarray(source["t-coordinate"][:frame_count], dtype=float)

    if frames.shape != (frame_count, x.size) or not np.isfinite(frames).all():
        raise ValueError("Invalid PDEBench reference fields.")
    if time.shape != (frame_count,) or not np.all(np.diff(time) > 0) or not np.isfinite(x).all():
        raise ValueError("Invalid PDEBench coordinates.")
    return x, time, frames


def _synthetic_trajectory(grid, viscosity, frame_dt, history_steps, steps):
    def initial(x):
        return 0.6 * np.sin(2 * np.pi * x) + 0.25 * np.cos(4 * np.pi * x)

    frames = [cell_averages(grid, initial)]
    for _ in range(history_steps - 1):
        frames.append(burgers_1d(frames[-1], grid.dx, frame_dt, viscosity=viscosity))
    start = perf_counter()
    for _ in range(steps):
        frames.append(burgers_1d(frames[-1], grid.dx, frame_dt, viscosity=viscosity))
    elapsed = perf_counter() - start
    return grid.centers, frame_dt * np.arange(len(frames)), np.stack(frames), elapsed


def _viscosity(path, override):
    if override is not None:
        return override
    match = re.fullmatch(r"1D_Burgers_Sols_Nu([0-9.]+)_FNO\.pt", Path(path).name)
    if match is None:
        raise ValueError("Pass --viscosity for a checkpoint without the PDEBench Burgers filename.")
    return float(match[1]) / np.pi


def run(args):
    torch, weights, history_steps = _load_weights(args.checkpoint)
    metrics = {"history_steps": history_steps, "forecast_steps": args.steps}
    if args.data:
        x, time, frames = _benchmark_trajectory(args.data, args.sample, args.stride, history_steps + args.steps)
        metrics.update(reference="PDEBench HDF5", sample_index=args.sample, spatial_stride=args.stride)
    else:
        viscosity = _viscosity(args.checkpoint, args.viscosity)
        x, time, frames, elapsed = _synthetic_trajectory(
            LineGrid(args.resolution), viscosity, args.frame_dt, history_steps, args.steps,
        )
        metrics.update(reference="Python CFD on a generated Burgers case", viscosity=viscosity,
                       reference_forecast_seconds=elapsed)

    start = perf_counter()
    predictions = forecast(torch, weights, x, frames[:history_steps], args.steps)
    elapsed = perf_counter() - start
    reference = frames[history_steps:]
    error = predictions - reference
    metrics.update(
        forecast_end_time=float(time[-1]), inference_seconds=elapsed,
        rollout_rmse=float(np.sqrt(np.mean(error**2))),
        final_max_error=float(np.max(np.abs(error[-1]))),
    )
    curves = {"pretrained FNO": predictions[-1], "reference": reference[-1]}
    figures = Case(x, curves, (("Conserved field", tuple(curves)),), {})
    fields = {
        "x": x, "time": time, "history": frames[:history_steps],
        "prediction": predictions, "reference": reference,
    }
    return figures, fields, metrics
