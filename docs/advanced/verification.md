# Advanced benchmark verification

The installed command completed all eight advanced benchmarks at resolution
64 and all twelve original lessons at their default resolution. The combined
pytest suite passed 156 tests using Python 3.13.

| Benchmark | Measured result |
| --- | --- |
| Advection refinement | Mean absolute error was 0.04954 for first-order upwind and 0.004589 for MUSCL |
| Burgers shock | Exact front at 0.125 and absolute mass-budget error of $4.16\times10^{-17}$ |
| Sod shock tube | Mean absolute density error was 0.02205 for HLL and 0.02593 for Rusanov |
| Dry dam break | Mean absolute depth error was 0.01158 and absolute mass change was $3.12\times10^{-17}$ |
| Lake at rest | Maximum absolute discharge was $2.36\times10^{-16}$ |
| Taylor–Green vortex | Maximum absolute vorticity error was $1.76\times10^{-12}$ |
| Periodic vortices | Absolute kinetic energy change was $1.24\times10^{-9}$ and absolute enstrophy change was $7.78\times10^{-9}$ |
| Steady boundary layer | Cell Péclet number was 3.125. Maximum errors were 0.7721 for centered, 0.1806 for upwind, and $5.42\times10^{-20}$ for fitted fluxes |

Errors are against the reference solution for each benchmark. The fitted
scheme uses the analytical exponential shape for the constant-coefficient
problem. Its roundoff-level error is specific to that case.

```bash
cfd-python advanced run all --out results/advanced
cfd-python run all --out results/default
python -m pytest -q
```
