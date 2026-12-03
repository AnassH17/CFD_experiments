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

## Compressible flow and shock tubes

The Euler equations conserve density, momentum, and total energy. Together
with the ideal-gas law, these determine the pressure and acoustic wave speed.
The HLL flux bounds the wave fan by left- and right-going speeds. The Rusanov
flux uses a single dissipation speed. The exact reference matches pressure
and velocity across the contact discontinuity and samples the nonlinear waves.
[Clawpack’s Riemann problem materials](https://www.clawpack.org/riemann_book/html/Index.html)

1. Run `sod-shock-tube` at resolution 240. Identify the rarefaction, contact,
   and shock in the density panel. Use the velocity and pressure panels to
   distinguish the contact from the shock.
2. Compare HLL and Rusanov density errors at the same resolution. Refine the
   grid and check how much of the remaining error lies around the contact.
   The numerical arrays are cell states, and the reference is sampled at
   cell centers.
3. Use `cfd_python.advanced.euler.solve` with `boundary="wall"`. Measure the
   integrated mass and total energy before and after the wall interactions.
   Momentum can change through the wall pressure forces.
