# Learning guide

All transport examples use a uniform periodic grid. A point leaving the right
edge enters on the left. Omit the duplicated endpoint when making a periodic
grid with `numpy.linspace(..., endpoint=False)`.

## 01 · Linear advection in 1D

For $q_t + c q_x = 0$, the exact solution is the initial profile translated
by $ct$. The upwind stencil looks to the left when $c > 0$ and to the right when
$c < 0$. The Courant number $|c|\Delta t/\Delta x$ limits how far information
travels in one step.

**Try it.** Reverse the velocity. With CFL 1 and a duration of exactly one cell
crossing, compare the result to `numpy.roll`. Halve the step and look for the
extra numerical smearing.

## 02 · Nonlinear convection in 1D

In inviscid Burgers flow, the flux is $q^2/2$. Disturbances travel at different
speeds because the local wave speed is $q$. A jump from $1$ to $0$ travels at
$1/2$ by the Rankine–Hugoniot condition. The Rusanov flux uses one value at each
interface, so the flux leaving a cell enters its neighbor.

**Try it.** Start with a top hat. Track its two edges separately to see a
rarefaction on one side and a shock on the other.

## 03 · Diffusion in 1D

For $q_t = \nu q_{xx}$, a Fourier mode of wavenumber $k$ decays by
$\exp(-\nu k^2t)$. The centered second derivative gives a stability limit
$\nu\Delta t/\Delta x^2 \le 1/2$ with forward Euler.

**Try it.** Compare one and two periods on the same interval. Measure how
much more rapidly the higher-frequency mode decays.

## 04 · Viscous Burgers in 1D

For $q_t + (q^2/2)_x = \nu q_{xx}$, convection steepens a front while physical
viscosity smooths it. The time step includes both the advective and diffusive
rates.

**Try it.** Double the grid resolution at fixed viscosity. Compare that change
with doubling the viscosity at fixed resolution.

## 05 · Linear advection in 2D

For $q_t + u q_x + v q_y = 0$ at constant velocity, the reference profile is
translated by $(ut, vt)$. Array indexing is `q[y, x]`. The sum
$\Delta t(|u|/\Delta x + |v|/\Delta y)$ controls stability.

**Try it.** Use a negative vertical speed and compare the numerical contours
to the exact translation on a rectangular grid.

## 06 · Nonlinear convection in 2D

For smooth coupled Burgers flow, the components $u$ and $v$ both set the
local advecting velocity. The code applies upwind derivatives to
$(u\partial_x + v\partial_y)$ in each component equation. The advective
form here teaches smooth coupled transport. Use the conservative 1D example
to study shock speeds.

**Try it.** Make $u$ constant and let $v$ depend on $x$ only. The $v$ field
should follow an ordinary one-dimensional translation.

## 07 · Diffusion in 2D

The five-point Laplacian adds the centered second differences in both
directions. The explicit bound is
$2\nu\Delta t(1/\Delta x^2 + 1/\Delta y^2) \le 1$.

**Try it.** Fix the physical domain and double only the number of $y$ samples.
Predict how the time step changes and compare field errors.

## 08 · Viscous Burgers in 2D

Viscosity adds the five-point Laplacian to each velocity equation.
Compare the viscous and inviscid solutions from the same periodic initial
condition before steep gradients become under-resolved.

**Try it.** Increase the viscosity and measure the peak-to-peak change in
each component. Repeat on a finer grid to see the effect of upwind smearing.
