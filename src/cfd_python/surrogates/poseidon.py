"""Run Poseidon-T on normalized inputs for periodic incompressible flow."""

from time import perf_counter

import numpy as np

from ..advanced import spectral
from ..advanced.cases import Case


def _load_model(path):
    try:
        import torch
        from scOT.model import ScOT, ScOTConfig
        from scOT.problems.fluids.normalization_constants import CONSTANTS
    except ImportError as error:
        raise RuntimeError("Install the official ScOT package to run Poseidon-T.") from error
    if not (path / "model.safetensors").is_file() or not (path / "config.json").is_file():
        raise ValueError("Poseidon-T needs a directory with model.safetensors and config.json.")
    config = ScOTConfig.from_pretrained(str(path), local_files_only=True)
    model, loading = ScOT.from_pretrained(
        str(path), config=config, local_files_only=True,
        use_safetensors=True, output_loading_info=True,
    )
    missing_parameters = {name for name, _ in model.named_parameters()} & set(loading["missing_keys"])
    if missing_parameters:
        raise ValueError(f"Checkpoint is missing learned Poseidon parameters, including {min(missing_parameters)}.")
    return torch, model.eval(), CONSTANTS


def _load_fields(path):
    with np.load(path, allow_pickle=False) as data:
        initial = np.asarray(data["initial"], dtype=np.float32)
        reference = np.asarray(data["reference"], dtype=np.float32) if "reference" in data else None
        lead_time = float(data["time"].item())
    if initial.ndim != 3 or initial.shape[0] != 4 or initial.shape[1:] != (128, 128):
        raise ValueError("Poseidon-T expects an initial field of shape (4, 128, 128) in [rho, u, v, p] order.")
    if not np.isfinite(initial).all() or not 0 <= lead_time <= 1:
        raise ValueError("Poseidon fields must be finite and lead time must be in [0, 1].")
    if reference is not None and (reference.shape != initial.shape or not np.isfinite(reference).all()):
        raise ValueError("The reference must be finite and match the initial field shape.")
    return initial, reference, lead_time


def _taylor_green_example(lead_time, viscosity):
    box = spectral.PeriodicBox(128, 128, lx=1.0, ly=1.0)
    initial = spectral.taylor_green(box)
    target = spectral.taylor_green(box, lead_time, viscosity)

    def state(flow):
        # The Poseidon periodic-flow loader keeps x before y in its tensors.
        u = flow.u.T / (2 * np.pi)
        v = flow.v.T / (2 * np.pi)
        return np.stack((np.ones_like(u), u, v, np.zeros_like(u))).astype(np.float32)

    return state(initial), state(target), lead_time


def predict(torch, model, constants, initial, lead_time):
    """Apply the upstream normalization and undo it after prediction."""
    mean, std = constants["mean"], constants["std"]
    normalized = (torch.from_numpy(initial) - mean) / std
    time_input = torch.tensor([lead_time], dtype=normalized.dtype)
    with torch.inference_mode():
        output = model(pixel_values=normalized[None], time=time_input, return_dict=True).output[0]
        physical = (output * std + mean).numpy()
    if physical.shape != initial.shape or not np.isfinite(physical).all():
        raise ValueError("Poseidon-T produced an invalid field.")
    return physical


def run(args):
    torch, model, constants = _load_model(args.checkpoint)
    if args.data:
        initial, reference, lead_time = _load_fields(args.data)
        metrics = {"input_case": "supplied periodic flow tensors"}
    else:
        initial, reference, lead_time = _taylor_green_example(args.time, args.viscosity)
        metrics = {"input_case": "generated Taylor–Green transfer check", "viscosity": args.viscosity}

    start = perf_counter()
    prediction = predict(torch, model, constants, initial, lead_time)
    elapsed = perf_counter() - start
    metrics.update(time=lead_time, inference_seconds=elapsed)
    fields = {"initial": initial, "prediction": prediction}
    panels = {"predicted u": prediction[1].T}
    if reference is not None:
        fields["reference"] = reference
        panels["reference u"] = reference[1].T
        metrics["velocity_rmse"] = float(np.sqrt(np.mean((prediction[1:3] - reference[1:3])**2)))

    x = np.arange(initial.shape[-1]) / initial.shape[-1]
    plot = Case(x, panels, (("Horizontal velocity", tuple(panels)),), {}, y=x)
    fields.update(x=x, y=x)
    return plot, fields, metrics
