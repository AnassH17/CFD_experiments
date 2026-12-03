# Advanced CFD experiments

Run these benchmarks from the project directory after installing the package.

```bash
python -m cfd_python.advanced list
python -m cfd_python.advanced run all --out results/advanced
```

Each benchmark exports its coordinates and named fields to `fields.npz`,
diagnostics to `metrics.json`, and a plot to `solution.png`. Use a separate
output directory when comparing resolutions. The resolution is the number of
cells for line problems and the number of samples per axis for periodic flow.

## Conservative transport and slope limiting

Finite volumes evolve cell averages. The net change in each cell is the
incoming face flux minus the outgoing one. Summing the updates cancels the
interior face fluxes. The MUSCL scheme reconstructs a limited linear profile
on either side of each interface and advances in time with SSPRK2. The
first-order scheme uses constant cell values and forward Euler.
[LeVeque’s finite-volume course materials](https://www.clawpack.org/fvmhp_materials/)

1. Run `advection-order` at resolutions 64, 128, and 256. Evaluate
   `log2(error_coarse / error_fine)` for upwind and MUSCL separately.
2. Run `burgers-shock`. The jump from 1 to 0 moves at speed 0.5. Recover
   the front position at time 0.25 and check the reported mass balance.
3. In the Python API, compare the `mc` and `minmod` limiters. Inspect
   how each reconstructs a smooth peak and a discontinuity.
