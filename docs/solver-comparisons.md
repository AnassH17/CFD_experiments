# Automated CFD solver comparisons

These exercises run the same physical problem with a dedicated external
solver and the repository's Python implementation. The runner sets up each
case, runs the solver, and exports the fields and comparison metrics.

## FiPy advection–diffusion

From the repository root, install the optional comparison dependency and run
the steady boundary-layer case on two grids.

```bash
python -m pip install -e '.[comparison,test]'
cfd-python compare run fipy-boundary-layer --resolution 32 64
```

The domain is the unit interval with a concentration of zero on the left
and one on the right. The speed is 1 and diffusivity is 0.005. FiPy builds
the grid and assembles the diffusion and exponential convection terms.
The comparison uses the fitted scheme in the Python lesson and the
analytical exponential profile, evaluated at the same cell centers.
[NIST FiPy convection–diffusion example](https://pages.nist.gov/fipy/en/stable/generated/examples.convection.exponential1D.mesh1D.html)

Inspect the maximum absolute errors against the analytical profile and the
difference between the two computed fields. The analytical comparison gives
an accuracy check even if both numerical curves overlap.

## OpenFOAM lid-driven cavity

Activate an OpenFOAM installation with `blockMesh`, `icoFoam`, and
`postProcess` available on your shell's `PATH`. The runner targets the
`icoFoam` workflow. [OpenFOAM installation guide](https://www.openfoam.com/download/openfoam-installation-on-linux)

```bash
cfd-python compare run openfoam-cavity --resolution 24 48
```

The two solvers start from rest in the same unit-square cavity. The top
wall moves at speed 1, kinematic viscosity is 0.02, and the final time is
2. The Reynolds number is 50. Python renders the packaged case
dictionaries. OpenFOAM meshes and solves the case and writes the native
velocity and cell centers. The wrapper matches those centers to the
Python grid and computes velocity RMS and centerline differences.
[OpenFOAM cavity tutorial](https://www.openfoam.com/documentation/tutorial-guide/2-incompressible-flow/2.1-lid-driven-cavity-flow)

Compare the horizontal velocity along the vertical centerline and the
vertical velocity along the horizontal centerline. These metrics measure
agreement between two discretizations at the same time. Both simulations
use a transient endpoint.

## Output and checks

```bash
cfd-python compare list
cfd-python compare run all --resolution 32 64 --out results/comparison
python -m pytest -q -rs tests/comparison
```

Each resolution gets a fresh run directory containing `fields.npz`,
`metrics.json`, and `solution.png`. Use `--no-plots` for arrays and metrics
only. The OpenFOAM run also retains its dictionaries, native fields, and
solver logs under `case/`. With `run all`, a missing backend produces a
diagnostic and the runner still attempts the other backend.

The test suite checks the command pipeline and output using fixtures. The
backend integration tests run when the corresponding external solver is
available and report a skip when its dependency is missing.
