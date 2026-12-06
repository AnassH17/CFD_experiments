# Pretrained CFD surrogates

`cfd-python surrogate` runs published checkpoints in inference mode.
Supply the original checkpoint as a local file or model directory. Each
successful run writes the predicted arrays to `fields.npz`, records model
and timing details in `metrics.json`, and renders a PNG unless you pass
`--no-plots`.

```bash
cfd-python surrogate list
```

## PDEBench Burgers FNO

Download `1D_Burgers_Sols_Nu1.0_FNO.pt` from the official checkpoint archive.
PyTorch loads the state dictionary with `weights_only=True`. The runner reads
the required history length from the checkpoint and uses an autoregressive
rollout. [Published PDEBench checkpoints](https://doi.org/10.18419/DARUS-2987)

```bash
python -m pip install -e '.[surrogate-fno]'
cfd-python surrogate pdebench-burgers --checkpoint 1D_Burgers_Sols_Nu1.0_FNO.pt
```

The default example generates a smooth periodic initial condition and computes
both the input history and forecast reference using the existing Python
Burgers solver. The checkpoint's filename parameter is divided by π to obtain
the diffusion coefficient. The report includes rollout RMSE, final maximum
error, and separate timings for surrogate and reference forecasts. For a test
on the published dataset, supply the matching HDF5 file using `--data`.
`--sample` selects a trajectory and `--stride` controls spatial subsampling.
The HDF5 path uses the dataset's saved reference and reports inference time.
[PDEBench paper](https://arxiv.org/abs/2210.07182) · [Burgers datasets](https://huggingface.co/datasets/pdebench/Burgers/tree/main)

## AK-Vortex temporal cavity model

Use the author's `pinn_temporal_model.onnx` export from the live cavity demo.
The exported file is the ONNX request made by the demo when it loads the
live model. The adapter runs ONNX Runtime on the CPU and queries the
checkpoint at cell centers for the chosen Reynolds number and frame fraction.
[Published cavity demo](https://ajeet-krish.github.io/AK-Vortex/cavity.html) · [Input normalization](https://ajeet-krish.github.io/AK-Vortex/pinn.html)

```bash
python -m pip install -e '.[surrogate-onnx]'
cfd-python surrogate ak-vortex --checkpoint pinn_temporal_model.onnx \
    --reynolds 100 --time-fraction 0.5
```

The output contains velocity and pressure in checkpoint units. The time
argument is a fraction of the author's reference sequence. To compare it
quantitatively with another solver, match the physical time, lid speed
scaling, and pressure convention first.

## Poseidon-T

Install the upstream ScOT package in a Python environment supported by its
PyTorch dependencies. Python 3.11 with NumPy 1.x is suitable for the upstream
PyTorch 2.0 stack. Download `config.json` and `model.safetensors` into a
local `Poseidon-T` directory. The adapter uses the original ScOT model and
normalization constants. [ScOT installation and model API](https://github.com/camlab-ethz/poseidon#usage) · [Poseidon-T weights](https://huggingface.co/camlab-ethz/Poseidon-T/tree/main)

```bash
python -m pip install 'numpy<2' safetensors
python -m pip install git+https://github.com/camlab-ethz/poseidon.git
python -m pip install -e .
cfd-python surrogate poseidon-t --checkpoint Poseidon-T
```

The default case compares the prediction with a generated periodic
Taylor–Green flow. This is a transfer check on a new initial condition.
For custom input, `--data` takes an NPZ containing `initial` in physical
units with shape `(4, 128, 128)` and axes `[channel, x, y]`. The channels
are density, horizontal velocity, vertical velocity, and pressure.
`time` is a scalar lead time in `[0, 1]`. An optional `reference` with
the same shape adds a velocity error. The input and reference arrays use
the same normalization as the model's incompressible flow loader.

## Verification

```bash
python -m pytest -q tests/surrogates
```

The tests exercise the FNO operator with a locally generated checkpoint and
check the other adapters with simulated runtime interfaces. Published
weights remain in their respective repositories under the authors' terms.
