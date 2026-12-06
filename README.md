# CFD Python Learning Lab

A hands-on introduction to computational fluid dynamics. Work from periodic
transport to the pressure projection used in two-dimensional incompressible flow.
See the [learning guide](docs/learning-guide.md) for experiments and exercises.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
```

## Run the lessons

```bash
cfd-python list
cfd-python run 11-cavity --resolution 32
cfd-python run all --out results
cfd-python study 10-poisson --resolutions 16 32 64
python -m pytest -q
```

You can also run the same subcommands with `python -m cfd_python`. The
default resolution is 32. The 1D lessons use four samples per resolution
unit, and the elliptic lessons use one more node than the number of grid
intervals. Each lesson writes `fields.npz`, `metrics.json`, and
`solution.png` under its own output directory. Add `--no-plots` for an
arrays-and-metrics run. Use separate output folders to compare resolutions.

| Lessons | Topics |
| --- | --- |
| 01–04 | 1D linear and nonlinear convection, diffusion, and viscous Burgers |
| 05–08 | 2D linear and nonlinear convection, diffusion, and viscous Burgers |
| 09–10 | Laplace and Poisson problems with fixed edge values |
| 11–12 | Incompressible lid-driven cavity and pressure-driven channel |

The study command reports maximum error against a known solution and the
observed convergence order. Tests also check periodic conservation, shock
speed, discrete pressure projection, cavity recirculation, and the steady
channel profile. These are small teaching solvers for uniform grids and
low-Reynolds-number flow. See the [reference verification](docs/verification.md)
for measured errors and convergence orders.

## Advanced experiments

```bash
cfd-python advanced list
cfd-python advanced run sod-shock-tube --resolution 240
cfd-python advanced run all --out results/advanced
```

The eight benchmarks cover finite-volume fluxes and slope limiting,
compressible Euler shock tubes, shallow water with wet and dry cells,
periodic spectral vortices, and steady advection–diffusion. They use their
own case names and keep the original lesson sequence available.
[Advanced learning guide](docs/advanced/guide.md) · [Benchmark verification](docs/advanced/verification.md)

## External solver comparisons

```bash
cfd-python compare list
cfd-python compare run fipy-boundary-layer --resolution 32 64
cfd-python compare run openfoam-cavity --resolution 24 48
```

The comparison runner pairs FiPy's advection–diffusion solve and OpenFOAM's
lid-driven cavity with the corresponding Python lessons. It exports plots,
fields, and error or agreement metrics for each grid. The
[solver comparison guide](docs/solver-comparisons.md) covers installation
and how to interpret the reports.

## Pretrained surrogates

```bash
cfd-python surrogate list
```

Run a published PDEBench Burgers FNO, AK-Vortex cavity PINN, or Poseidon-T
checkpoint locally and export the predictions and timing. The
[pretrained surrogate guide](docs/pretrained-surrogates.md) links the
published weights and describes the inputs and reference cases.

The lesson sequence follows the topic progression of Barba and Forsyth's
[CFD Python curriculum](https://doi.org/10.21105/jose.00021). This repository
contains its own solvers, examples, and tests. The Git dates were assigned
when assembling the learning history.
