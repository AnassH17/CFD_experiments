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
