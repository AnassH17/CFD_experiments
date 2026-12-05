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

## Shallow water with variable topography

The state consists of water depth and discharge. Hydrostatic reconstruction
takes the higher bed elevation at an interface and reconstructs the depths
above it. Pressure corrections on each side balance the discrete bed force.
The mass flux is shared across the interface. In a lake at rest, the water
surface is level where the bed is submerged, and the discharge stays zero.
[Audusse and colleagues on hydrostatic reconstruction](https://doi.org/10.1137/S1064827503431090)

1. Run `lake-at-rest`. Inspect the bed crest, the level surface on the wet
   sides, and the maximum absolute discharge. Raise the crest in a Python
   experiment and repeat the balance check.
2. Run `dry-dam` at two resolutions. Compare the simulated depth and discharge
   to the Ritter solution and inspect the minimum depth and mass change. Use
   depth rather than velocity to locate the wet front.
3. Examine the solutions before waves reach the walls. The reference profile
   describes the initial dam break on a flat bed before reflection.

## Periodic vortices and spectral diagnostics

Fourier differentiation multiplies each mode by its wave number and the
imaginary unit. On the periodic box, the streamfunction satisfies
$-\nabla^2\psi=\omega$ and gives $(u,v)=(\psi_y,-\psi_x)$. The solver
truncates the high-frequency modes before evaluating nonlinear products
and projects each product back onto the retained modes. It removes the
constant vorticity mode and recovers a zero-mean velocity.

1. Run `taylor-green` and measure the maximum vorticity error. For a single
   mode with wave numbers $k_x,k_y$, amplitude decays as
   $\exp[-\nu(k_x^2+k_y^2)t]$.
2. Run `periodic-vortices` and compare the two vorticity maps. The field
   changes even though kinetic energy and enstrophy stay nearly constant.
3. Call `spectral.energy_spectrum(box, u, v)` for the two states. Verify
   that the summed shell energies equal one half of the mean square speed.

## Steady advection–diffusion layers

The face flux combines advection and diffusion. In steady flow it is
constant, so the cell equations form a tridiagonal system. The cell Péclet
number $|u|\Delta x/D$ compares advective and diffusive transport at the
grid scale. Centered fluxes can oscillate when it exceeds two. Upwind
fluxes stay bounded here and smear the layer. The fitted flux instead uses
the local steady exponential solution between sample points.

1. Run `boundary-layer` at resolutions 64 and 128. Inspect how the centered
   result changes as the cell Péclet number drops through two.
2. Repeat with negative velocity using `cfd_python.advanced.steady.solve`.
   Confirm that the layer moves to the opposite end of the domain.
3. Compare solution errors even when the face flux is constant to roundoff.
   The discrete conservation check and the error against the exact layer
   measure different properties of the scheme.
